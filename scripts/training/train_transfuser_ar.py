"""Train the AllMerge TransFuser-AR waypoint baseline."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_pipeline.dataset_factory import build_expert_dataset
from highway_env.planner.diffusion.config.experiment import load_mode_yaml, resolve_repo_file
from highway_env.planner.transfuser_ar.checkpoint import ARCHITECTURE, atomic_torch_save, load_checkpoint
from highway_env.planner.transfuser_ar.model import FEATURE_KEYS, TransFuserARPlanner


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _make_loader(root, split, training_cfg, limit_samples, shuffle, seed, expected_platoon_size):
    dataset = build_expert_dataset(
        root,
        split=split,
        max_samples=(int(limit_samples) if limit_samples else None),
        include_platoon_reference=False,
        trajectory_source=training_cfg.get("trajectory_source", "trucksim_closed_loop"),
        data_source=training_cfg.get("data_source", "trucksim"),
    )
    if getattr(dataset, "data_source", "trucksim") != "trucksim":
        raise ValueError("TransFuser-AR V1 currently requires the AllMerge TruckSim RawExpertDataset")
    if expected_platoon_size is not None and int(dataset.platoon_size) != int(expected_platoon_size):
        raise ValueError(
            f"{split} dataset platoon_size={dataset.platoon_size}, "
            f"expected {expected_platoon_size} from the experiment config"
        )

    workers = int(training_cfg.get("num_workers", 0))
    generator = torch.Generator()
    generator.manual_seed(int(seed) + (0 if shuffle else 100003))
    return DataLoader(
        dataset,
        batch_size=int(training_cfg.get("batch_size", 64)),
        shuffle=bool(shuffle),
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        worker_init_fn=_worker_init_fn,
        generator=generator,
        drop_last=False,
    )


def _run_epoch(model, loader, optimizer, device, max_batches=None, grad_clip=1.0):
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "ade_m": 0.0, "fde_m": 0.0}
    samples = 0

    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= int(max_batches):
            break
        features, targets = batch[:2]
        target_xy = targets["trajectory"].to(device, non_blocking=True, dtype=torch.float32)
        if target_xy.ndim != 3 or tuple(target_xy.shape[1:]) != (8, 2):
            raise ValueError(
                f"targets['trajectory'] must be [B,8,2], got {tuple(target_xy.shape)}"
            )

        with torch.set_grad_enabled(training):
            prediction = model(features)
            if prediction.shape != target_xy.shape:
                raise ValueError(
                    f"Prediction shape {tuple(prediction.shape)} != target {tuple(target_xy.shape)}"
                )
            loss = F.l1_loss(prediction, target_xy)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite TransFuser-AR waypoint loss")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                optimizer.step()

        displacement = torch.linalg.vector_norm(prediction.detach() - target_xy, dim=-1)
        count = int(target_xy.shape[0])
        totals["loss"] += float(loss.detach()) * count
        totals["ade_m"] += float(displacement.mean(dim=1).sum())
        totals["fde_m"] += float(displacement[:, -1].sum())
        samples += count

    if samples == 0:
        raise RuntimeError("No TransFuser-AR samples were processed; check split and --limit-samples")
    return {key: value / samples for key, value in totals.items()}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_initial_backbone(model, output_dir: Path, seed: int) -> str:
    path = output_dir / "scene_backbone_init.pt"
    current_state = {
        key: value.detach().cpu().clone()
        for key, value in model.scene_encoder.state_dict().items()
    }
    if path.exists():
        try:
            existing = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            existing = torch.load(path, map_location="cpu")
        if existing.get("scene_config") != model.scene_config_dict() or int(existing.get("seed", -1)) != int(seed):
            raise ValueError(f"Existing {path} belongs to a different scene config or seed")
        old_state = existing.get("scene_encoder_state", {})
        if old_state.keys() != current_state.keys() or any(
            not torch.equal(old_state[key], current_state[key]) for key in current_state
        ):
            raise ValueError(f"Existing {path} does not match the deterministic initial scene encoder")
        return _sha256(path)
    payload = {
        "architecture": ARCHITECTURE,
        "purpose": "initial StructuredSceneEncoder weights before TransFuser-AR training",
        "seed": int(seed),
        "scene_config": model.scene_config_dict(),
        "scene_encoder_state": current_state,
    }
    atomic_torch_save(payload, path)
    return _sha256(path)


def _write_history(path: Path, history) -> None:
    if not history:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def train(args, cfg=None) -> Path:
    cfg = load_mode_yaml(args.config) if cfg is None else cfg
    if cfg.get("output_space") != "control":
        raise ValueError("TransFuser-AR uses the shared AllMerge control-mode scene configuration")

    training_cfg = dict(cfg["training"])
    data_source = training_cfg.get("data_source", "trucksim")
    if data_source != "trucksim":
        raise ValueError("TransFuser-AR V1 currently supports data_source: trucksim only")

    seed = int(args.seed if args.seed is not None else training_cfg.get("seed", 0))
    seed_everything(seed)
    device_name = args.device or training_cfg.get("device", "auto")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    dataset_root = resolve_repo_file(args.dataset_root or training_cfg["dataset_root"])
    train_split = args.train_split or training_cfg.get("train_split", "train")
    val_split = args.val_split or training_cfg.get("val_split", "val")
    trajectory_source = training_cfg.get("trajectory_source", "trucksim_closed_loop")
    resume_path = resolve_repo_file(args.resume) if args.resume else None
    if args.output_dir:
        output_dir = resolve_repo_file(args.output_dir)
    elif resume_path is not None:
        output_dir = resume_path.parent
    else:
        output_dir = resolve_repo_file(training_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    existing_checkpoints = [path for path in (output_dir / "last.pt", output_dir / "best.pt") if path.exists()]
    if resume_path is None and existing_checkpoints:
        raise FileExistsError(
            f"Output directory already contains checkpoints: {output_dir}. "
            "Choose a clean directory or pass --resume."
        )

    ar_values = dict(cfg.get("transfuser_ar", {}) or {})
    model = TransFuserARPlanner(
        model_config=cfg.get("model", {}),
        ar_config=ar_values,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg.get("lr", 1e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 1e-4)),
    )

    history = []
    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0

    if resume_path is None:
        backbone_init_sha256 = None
    else:
        saved = load_checkpoint(resume_path, device="cpu")
        if saved.get("scene_config") != model.scene_config_dict():
            raise ValueError("Resume checkpoint scene_config differs from current config")
        if saved.get("ar_config") != model.ar_config_dict():
            raise ValueError("Resume checkpoint ar_config differs from current config")
        expected_data_contract = {
            "data_source": data_source,
            "trajectory_source": trajectory_source,
            "dataset_root": str(dataset_root),
            "train_split": train_split,
            "val_split": val_split,
            "seed": seed,
        }
        if saved.get("data_contract") != expected_data_contract:
            raise ValueError("Resume checkpoint dataset/source/split/seed contract differs")
        model.load_state_dict(saved["model_state"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
        history = list(saved["history"])
        start_epoch = int(saved["epoch"]) + 1
        best_val_loss = float(saved["best_val_loss"])
        best_epoch = int(saved["best_epoch"])
        backbone_init_sha256 = str(saved["scene_backbone_init_sha256"])
        init_path = resume_path.parent / "scene_backbone_init.pt"
        if not init_path.is_file() or _sha256(init_path) != backbone_init_sha256:
            raise ValueError("scene_backbone_init.pt is missing or differs from the resumed run")
        target_init_path = output_dir / "scene_backbone_init.pt"
        if target_init_path.resolve() != init_path.resolve():
            if target_init_path.exists() and _sha256(target_init_path) != backbone_init_sha256:
                raise ValueError("Output directory contains a different scene_backbone_init.pt")
            if not target_init_path.exists():
                shutil.copy2(init_path, target_init_path)

    expected_platoon_size = int(cfg.get("platoon", {}).get("size", 3))
    train_loader = _make_loader(
        dataset_root, train_split, training_cfg, args.limit_samples, True, seed, expected_platoon_size
    )
    val_loader = _make_loader(
        dataset_root, val_split, training_cfg, args.limit_samples, False, seed, expected_platoon_size
    )

    if resume_path is None:
        backbone_init_sha256 = _save_initial_backbone(model, output_dir, seed)

    max_epochs = int(args.max_epochs if args.max_epochs is not None else training_cfg.get("max_epochs", 60))
    if start_epoch > max_epochs:
        raise ValueError(f"Checkpoint already completed epoch {start_epoch - 1}, max_epochs={max_epochs}")
    max_steps = int(args.max_steps) if args.max_steps else None
    patience = int(training_cfg.get("patience", 15))
    grad_clip = float(training_cfg.get("grad_clip", 1.0))

    run_snapshot = {
        "config_path": str(resolve_repo_file(args.config)),
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "train_split": train_split,
        "val_split": val_split,
        "trajectory_source": trajectory_source,
        "seed": seed,
        "device": str(device),
        "max_epochs": max_epochs,
        "model_config": model.scene_config_dict(),
        "ar_config": model.ar_config_dict(),
        "scene_backbone_init_sha256": backbone_init_sha256,
    }
    (output_dir / "training_run.json").write_text(
        json.dumps(run_snapshot, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for epoch in range(start_epoch, max_epochs + 1):
        train_metrics = _run_epoch(
            model, train_loader, optimizer, device, max_batches=max_steps, grad_clip=grad_clip
        )
        val_metrics = _run_epoch(
            model, val_loader, None, device, max_batches=max_steps, grad_clip=grad_clip
        )
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_ade_m": train_metrics["ade_m"],
            "train_fde_m": train_metrics["fde_m"],
            "val_loss": val_metrics["loss"],
            "val_ade_m": val_metrics["ade_m"],
            "val_fde_m": val_metrics["fde_m"],
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        improved = val_metrics["loss"] < best_val_loss
        if improved:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch

        checkpoint = {
            "architecture": ARCHITECTURE,
            "scene_config": model.scene_config_dict(),
            "ar_config": model.ar_config_dict(),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "history": history,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "seed": seed,
            "data_source": data_source,
            "trajectory_source": trajectory_source,
            "dataset_root": str(dataset_root),
            "train_split": train_split,
            "val_split": val_split,
            "data_contract": {
                "data_source": data_source,
                "trajectory_source": trajectory_source,
                "dataset_root": str(dataset_root),
                "train_split": train_split,
                "val_split": val_split,
                "seed": seed,
            },
            "scene_backbone_init_sha256": backbone_init_sha256,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        }
        atomic_torch_save(checkpoint, output_dir / "last.pt")
        if improved:
            atomic_torch_save(checkpoint, output_dir / "best.pt")
        shutil.copy2(output_dir / "best.pt", output_dir / f"best_through_epoch_{epoch:04d}.pt")
        _write_history(output_dir / "loss.csv", history)
        print(
            f"[TransFuser-AR] epoch={epoch}/{max_epochs} "
            f"train_loss={train_metrics['loss']:.5f} val_loss={val_metrics['loss']:.5f} "
            f"val_ADE={val_metrics['ade_m']:.3f}m val_FDE={val_metrics['fde_m']:.3f}m "
            f"best_epoch={best_epoch}",
            flush=True,
        )

        if patience > 0 and epoch - best_epoch >= patience:
            print(f"[TransFuser-AR] early stopping at epoch {epoch}; best epoch={best_epoch}")
            break

    print(f"[TransFuser-AR DONE] best checkpoint: {output_dir / 'best.pt'}")
    return output_dir / "best.pt"


def _auto_resume(args):
    from scripts.training.auto_resume import auto_resume

    cfg = load_mode_yaml(args.config)
    tr = cfg['training']
    initial = resolve_repo_file(args.resume) if args.resume else None
    output = resolve_repo_file(args.output_dir or (initial.parent if initial else tr['output_dir']))
    if initial is None and output.exists() and any(output.glob('*.pt')):
        raise ValueError('--auto-resume from scratch requires an output directory without checkpoints')
    output.mkdir(parents=True, exist_ok=True)
    fixed_args = vars(args).copy()
    fixed_args.update(auto_resume=False, _auto_worker=None,
                      config=str(resolve_repo_file(args.config)),
                      dataset_root=str(resolve_repo_file(args.dataset_root or tr['dataset_root'])),
                      output_dir=str(output))
    device = args.device or tr.get('device', 'auto')
    fixed_args['device'] = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    target = int(args.max_epochs if args.max_epochs is not None else tr.get('max_epochs', 60))
    snapshot = output / 'auto_resume_run.json'
    snapshot.write_text(json.dumps({'config': cfg, 'args': fixed_args}, indent=2), encoding='utf-8')
    return auto_resume(output, target, str(initial) if initial else None,
                       [sys.executable, '-u', str(Path(__file__).resolve()),
                        '--_auto-worker', str(snapshot)])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train AllMerge TransFuser-AR baseline")
    parser.add_argument("--config", default="configs/train/transfuser_ar.yaml")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--train-split", default=None)
    parser.add_argument("--val-split", default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Maximum batches per epoch; useful for smoke runs")
    parser.add_argument("--limit-samples", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--auto-resume", action="store_true", help="Restart failed training from last.pt")
    parser.add_argument("--_auto-worker", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args(argv)
    if args._auto_worker:
        run = json.loads(Path(args._auto_worker).read_text(encoding='utf-8'))
        worker_args = argparse.Namespace(**run['args'])
        worker_args.resume = args.resume
        train(worker_args, cfg=run['config'])
        return 0
    if args.auto_resume:
        return _auto_resume(args)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
