from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Mapping

import numpy as np
import torch
import yaml
from learning.config import load_yaml_config
from torch.utils.data import Subset

from highway_env.planner.diffusion.common.execution import K2_CONTEXT
from highway_env.planner.diffusion.config.experiment import resolve_repo_file

from .data import build_complete_frame_subset, make_loader, read_subset_metadata, select_figure_samples
from .figure_selection import sample_figure_candidates, select_safety_improvement_scenes
from .paper_metrics import (
    compute_anchor_metrics,
    compute_planning_metrics,
    trajectory_safety,
    safety_record,
    geometry_valid_mask,
)
from .reporting import PAPER_METRIC_KEYS, summarize, write_csv, write_json, write_latex_table
from .visualization import draw_anchor_ablation, draw_diffusion_planning


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonable(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _meta_int(meta: Mapping, key: str, default=-1) -> int:
    value = meta.get(key, default)
    if isinstance(value, torch.Tensor):
        value = value.item()
    if isinstance(value, np.generic):
        value = value.item()
    return int(value)


def _resolve_num_modes(diffusion_config: str | Path) -> tuple[int, Path]:
    """Resolve the single anchor-count source: control.model.num_modes."""
    path = resolve_repo_file(diffusion_config)
    if not path.is_file():
        raise FileNotFoundError(f"Diffusion configuration not found: {path}")
    raw = load_yaml_config(path)
    if not isinstance(raw, dict):
        raise ValueError(f"Diffusion configuration must be a YAML mapping: {path}")
    control = raw.get("control") or {}
    model = control.get("model") or {}
    if not isinstance(model, dict):
        raise ValueError("control.model must be a YAML mapping")
    try:
        num_modes = int(model.get("num_modes", 10))
    except (TypeError, ValueError) as exc:
        raise ValueError("control.model.num_modes must be a positive integer") from exc
    if num_modes <= 0:
        raise ValueError(f"control.model.num_modes must be positive, got {num_modes}")
    return num_modes, path


def _features_to_device(features: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in features.items()
    }


def _context_to_device(targets: dict, device: torch.device) -> dict:
    missing = [key for key in K2_CONTEXT if key not in targets]
    if missing:
        raise KeyError(f"TRACE raw-K2 safety evaluation requires synchronized K2 context fields: {missing}")
    return {key: targets[key].to(device, non_blocking=True) for key in K2_CONTEXT}


def _strategy(model) -> str:
    return str((getattr(model, "anchors_config", None) or {}).get("strategy", "dynamic")).lower()


def _load_models(checkpoints: Mapping[str, Path], device: torch.device,
                 expected_num_modes: int | None = None, trajectory_source='polynomial',
                 allow_trajectory_source_mismatch: bool = False):
    """Load requested methods and validate shared architecture, K, and K2 weights."""
    from highway_env.planner.diffusion.training.control import load_control_checkpoint

    expected = {"A0": ("fixed", "a0"), "A1": ("a1",), "A2": ("adaptive", "a2"), "A3": ("a3",)}
    models, checkpoint_info = {}, {}
    reference_signature = None
    reference_k2_hash = None
    for method, checkpoint in checkpoints.items():
        path = resolve_repo_file(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"{method} diffusion checkpoint not found: {path}")
        try:
            model, payload = load_control_checkpoint(path, device="cpu")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load {method} diffusion checkpoint {path}. "
                f"Check its anchors_config.scorer_checkpoint provenance. "
                f"Original error: {exc}"
            ) from exc
        source_mismatch = payload['trajectory_source'] != trajectory_source
        if source_mismatch:
            message = (f"{method} checkpoint trajectory_source={payload['trajectory_source']!r} "
                       f"differs from evaluation trajectory_source={trajectory_source!r}")
            if not allow_trajectory_source_mismatch:
                raise ValueError(message + '; use --allow-trajectory-source-mismatch for exploratory evaluation')
            print(f'[TRAJECTORY SOURCE WARNING] {message}; proceeding with evaluation reference.', flush=True)
        scene_config = getattr(model, "scene_config", None)
        checkpoint_num_modes = getattr(scene_config, "num_modes", None)
        if checkpoint_num_modes is None:
            model_config = payload.get("model_config") or {}
            checkpoint_num_modes = model_config.get("num_modes")
        if expected_num_modes is not None:
            if checkpoint_num_modes is None:
                raise ValueError(
                    f"{method} checkpoint does not expose model_config.num_modes; "
                    "cannot verify compatibility with control.model.num_modes"
                )
            if int(checkpoint_num_modes) != int(expected_num_modes):
                raise ValueError(
                    f"{method} checkpoint has num_modes={checkpoint_num_modes}, "
                    f"but diffusion config requires num_modes={expected_num_modes}. "
                    "Retrain this planner checkpoint with the configured anchor count."
                )
        strategy = _strategy(model)
        if strategy not in expected[method]:
            raise ValueError(
                f"{method} checkpoint uses strategy={strategy!r}; expected one of {expected[method]!r}"
            )
        if getattr(model.vehicle_model, "kind", None) != "koopman_k2":
            raise ValueError(f"{method} checkpoint must use the TRACE Koopman K2 execution model")
        if any(key.startswith("denoiser.mode_embedding.") for key in payload["model_state"]):
            raise RuntimeError(f"{method} checkpoint still contains deprecated semantic mode_embedding")

        signature = {
            "model_config": payload.get("model_config"),
            "control_config": payload.get("control_config"),
            "execution_config": payload.get("execution_config"),
            "loss_config": payload.get("loss_config"),
            "koopman_metadata": payload.get("koopman_metadata"),
        }
        signature_text = json.dumps(signature, sort_keys=True, default=_jsonable)
        if reference_signature is None:
            reference_signature = signature_text
        elif signature_text != reference_signature:
            raise ValueError("Selected diffusion checkpoints are not configuration-compatible")

        k2_state = {
            key: value for key, value in payload["model_state"].items()
            if key.startswith("vehicle_model.koopman.")
        }
        if not k2_state:
            raise ValueError(f"{method} checkpoint does not contain frozen K2 weights")
        digest = hashlib.sha256()
        for key in sorted(k2_state):
            digest.update(key.encode("utf-8"))
            digest.update(k2_state[key].detach().cpu().contiguous().numpy().tobytes())
        k2_hash = digest.hexdigest()
        if reference_k2_hash is None:
            reference_k2_hash = k2_hash
        elif k2_hash != reference_k2_hash:
            raise ValueError("Selected A0/A1/A2/A3 checkpoints use different frozen K2 weights")

        model.to(device).eval()
        models[method] = model
        checkpoint_info[method] = {
            "path": str(path),
            "sha256": _sha256(path),
            "strategy": strategy,
            "epoch": payload.get("epoch"),
            "trajectory_source": payload["trajectory_source"],
            "evaluation_trajectory_source": trajectory_source,
            "trajectory_source_mismatch": source_mismatch,
            "trajectory_source_mismatch_allowed": allow_trajectory_source_mismatch,
            "k2_state_sha256": k2_hash,
            "anchors_config": payload.get("anchors_config", {}),
            "num_modes": int(checkpoint_num_modes) if checkpoint_num_modes is not None else None,
        }
        # Inference needs the loaded model and provenance, not optimizer state
        # or a second copy of all weights for every requested method.
        del payload, k2_state
    return models, checkpoint_info


def _teacher_config_from_a2(model):
    scorer_path = (getattr(model, "anchors_config", None) or {}).get("scorer_checkpoint")
    if not scorer_path:
        raise ValueError("A2 diffusion checkpoint does not specify anchors.scorer_checkpoint")
    path = resolve_repo_file(scorer_path)
    if not path.is_file():
        raise FileNotFoundError(f"A2 safety scorer checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    teacher = payload.get("teacher_config")
    if not isinstance(teacher, dict) or not teacher:
        raise ValueError("A2 scorer checkpoint has no teacher_config")
    return teacher, path


def _extract_features_numpy(features: Mapping, index: int) -> dict:
    names = (
        "ego_state", "agent_states", "agent_valid_mask",
        "map_polylines", "map_valid_mask", "target_point",
        "road_lane_geometry", "road_lane_point_mask", "road_lane_mask", "road_lane_meta",
    )
    missing = [key for key in names if key not in features]
    if missing:
        raise KeyError(f"Figure generation requires feature fields: {missing}")
    return {
        key: features[key][index].detach().cpu().numpy().copy()
        for key in names
    }


def _filter_a1_and_sample_frames(subset, *, expected_anchor_count: int,
                                 num_frames: int, seed: int, prepare_anchors,
                                 device="cpu", batch_size: int = 128, num_workers: int = 0):
    """Keep synchronized frames whose every ego has K valid *online* A1 anchors.

    A1 is regenerated in batches from raw road geometry. No prebuilt A1 tensor is
    expected in the raw dataset. Progress is reported during the scan.
    """
    groups = defaultdict(list)
    loader = make_loader(subset, batch_size=batch_size, num_workers=num_workers)
    local_cursor = 0
    total = len(subset)
    for batch_index, (features_cpu, _targets, metadata) in enumerate(loader, start=1):
        features = _features_to_device(features_cpu, device)
        with torch.inference_mode():
            prepared = prepare_anchors(features)
        if "coarse_trajectories" not in prepared:
            raise KeyError("Online A1 builder did not return coarse_trajectories")
        xy = prepared["coarse_trajectories"]
        if tuple(xy.shape[1:]) != (expected_anchor_count, 8, 2):
            raise ValueError(
                f"A1 online output must be [B,{expected_anchor_count},8,2], got {tuple(xy.shape)}"
            )
        finite = torch.isfinite(xy).all(dim=(-1, -2))
        path_length = torch.linalg.vector_norm(xy[:, :, 1:] - xy[:, :, :-1], dim=-1).sum(dim=-1)
        valid_count = (finite & (path_length > 0.5)).sum(dim=1)
        for offset, meta in enumerate(metadata):
            key = (_meta_int(meta, "episode_index"), _meta_int(meta, "frame_index"))
            groups[key].append((local_cursor + offset,
                                bool(valid_count[offset].item() == expected_anchor_count)))
        local_cursor += len(metadata)
        if batch_index == 1 or batch_index % 20 == 0 or local_cursor >= total:
            print(f"[A1 FILTER] batch={batch_index} samples={local_cursor}/{total}", flush=True)

    complete_keys = sorted(key for key, entries in groups.items() if all(ok for _, ok in entries))
    skipped_keys = sorted(key for key, entries in groups.items() if not all(ok for _, ok in entries))
    if not complete_keys:
        raise RuntimeError(
            f"No synchronized frames contain {expected_anchor_count} geometrically valid online A1 anchors for every ego."
        )
    if num_frames > 0 and num_frames < len(complete_keys):
        rng = random.Random(int(seed))
        selected_keys = sorted(rng.sample(complete_keys, int(num_frames)))
    else:
        selected_keys = complete_keys
    selected_local = [index for key in selected_keys for index, _ in groups[key]]
    original_indices = [subset.indices[index] for index in selected_local]
    filtered = Subset(subset.dataset, original_indices)
    return filtered, {
        "a1_full_anchor_frames_available": len(groups),
        "a1_full_anchor_frames_retained_before_sampling": len(complete_keys),
        "a1_full_anchor_frames_skipped": len(skipped_keys),
        "a1_selected_frames": len(selected_keys),
        "a1_common_subset_samples": len(filtered),
        "a1_skipped_frame_examples": skipped_keys[:20],
        "a1_mode_valid_mask_ignored_for_anchor_quality": True,
        "a1_generation": "online A1AnchorManager/A1AnchorBuilder from raw road geometry",
        "a1_geometry_rule": f"finite XY and travelled path length > 0.5 m; exactly {expected_anchor_count} anchors",
    }


def _select_raw_sample_subset(dataset, *, num_samples: int, seed: int, split: str):
    """Select controlled-ego samples directly; anchor quality does not need synchronized groups."""
    count = len(dataset)
    if count <= 0:
        raise RuntimeError("Selected raw expert split is empty")
    if num_samples <= 0 or num_samples >= count:
        indices = np.arange(count, dtype=np.int64)
    else:
        rng = np.random.default_rng(int(seed))
        indices = np.sort(rng.choice(count, size=int(num_samples), replace=False).astype(np.int64))
    subset = Subset(dataset, indices.tolist())
    return subset, {
        "split": str(split),
        "episode_split": getattr(dataset, "split_manifest", {}),
        "input_format": "current_anchor_independent_raw_expert_dataset",
        "dataset_samples_in_split": count,
        "selected_samples_before_a1_filter": int(len(indices)),
        "selected_samples": int(len(indices)),
        "sample_seed": int(seed),
        "sampling": "uniform without replacement over controlled ego samples",
    }


def _filter_a1_valid_samples(subset, *, expected_anchor_count: int, prepare_anchors,
                             device="cpu", batch_size: int = 128, num_workers: int = 0):
    """For anchor-only evaluation, retain individually valid samples without frame grouping."""
    loader = make_loader(subset, batch_size=batch_size, num_workers=num_workers)
    kept_local = []
    cursor = 0
    total = len(subset)
    for batch_index, (features_cpu, _targets, _metadata) in enumerate(loader, start=1):
        features = _features_to_device(features_cpu, device)
        with torch.inference_mode():
            prepared = prepare_anchors(features)
        xy = prepared["coarse_trajectories"]
        if tuple(xy.shape[1:]) != (expected_anchor_count, 8, 2):
            raise ValueError(f"A1 online output shape mismatch: {tuple(xy.shape)}")
        finite = torch.isfinite(xy).all(dim=(-1, -2))
        path_length = torch.linalg.vector_norm(xy[:, :, 1:] - xy[:, :, :-1], dim=-1).sum(dim=-1)
        good = (finite & (path_length > 0.5)).sum(dim=1) == expected_anchor_count
        kept_local.extend((cursor + i) for i, ok in enumerate(good.detach().cpu().tolist()) if ok)
        cursor += int(xy.shape[0])
        if batch_index == 1 or batch_index % 20 == 0 or cursor >= total:
            print(f"[A1 ONLINE FILTER] batch={batch_index} samples={cursor}/{total} valid={len(kept_local)}", flush=True)
    if not kept_local:
        raise RuntimeError("No raw samples have K geometrically valid online A1 anchors")
    original_indices = [subset.indices[i] for i in kept_local]
    return Subset(subset.dataset, original_indices), {
        "a1_filter_input_samples": total,
        "a1_valid_samples": len(kept_local),
        "a1_invalid_samples": total - len(kept_local),
        "a1_geometry_rule": f"finite XY and travelled path length > 0.5 m; exactly {expected_anchor_count} anchors",
    }


def _evaluate_method(method, model, loader, device, teacher, expected_count, figure_metas, stage, seeds):
    """One anchor rollout per batch, shared by metrics and both figures."""
    anchor_rows, planning_rows, anchor_figures, planning_figures = [], [], {}, {}
    generators = [torch.Generator(device=device).manual_seed(int(seed)) for seed in seeds]
    figure_keys = set(figure_metas)
    started = time.perf_counter()
    with torch.no_grad():
        for batch_index, (features_cpu, targets, metadata) in enumerate(loader, 1):
            features = _features_to_device(features_cpu, device)
            context = _context_to_device(targets, device)
            expert = targets['trajectory'].to(device)
            prepared = model._prepare_anchors(features, context)
            controls = prepared['coarse_controls']
            anchor_pred = model._all_predictions(controls, prepared, context)
            anchor_xy = anchor_pred['poses'][:, :, 5::5, :2]
            valid = geometry_valid_mask(_strategy(model), prepared, targets, prepared['coarse_trajectories'])
            anchor_safety = trajectory_safety(model, features, targets, anchor_pred, valid, teacher)
            anchor_metrics = compute_anchor_metrics(
                xy=anchor_xy, controls=controls, expert_xy=expert, valid=valid,
                safety=anchor_safety['hard'], expected_anchor_count=expected_count)
            anchor_metrics['anchor_safe_score'] = (anchor_safety['scores'] * valid).sum(1) / valid.sum(1)
            identities = []
            for index, meta in enumerate(metadata):
                key = tuple(_meta_int(meta, name) for name in ('episode_index', 'frame_index', 'ego_index'))
                identity = dict(method=method, episode_index=key[0], frame_index=key[1],
                                ego_index=key[2], dataset_seed=_meta_int(meta, 'seed'))
                identities.append(identity)
                if stage != 'feasibility':
                    anchor_rows.append({**identity,
                        **{name: float(value[index].cpu()) for name, value in anchor_metrics.items()
                           if not name.startswith('per_anchor')},
                        **safety_record(anchor_safety, valid, index)})
                if key in figure_keys:
                    hard = anchor_safety['hard']
                    anchor_figures[key] = dict(
                        features=_extract_features_numpy(features, index), expert_xy=expert[index].cpu().numpy(),
                        anchors_xy=anchor_xy[index].cpu().numpy(), valid=valid[index].cpu().numpy(),
                        hard_safe=hard['hard_safe'][index].cpu().numpy(),
                        safety=dict(valid_count=int(valid[index].sum().cpu()),
                            safe_count=int((hard['hard_safe'][index] & valid[index]).sum().cpu()),
                            unsafe_count=int((valid[index] & ~hard['hard_safe'][index]).sum().cpu()),
                            collision_unsafe_count=int(hard['collision_unsafe'][index].sum().cpu()),
                            road_unsafe_count=int(hard['road_unsafe'][index].sum().cpu())))
            if stage == 'anchors':
                print(f'[ANCHOR METRICS] method={method} batch={batch_index}/{len(loader)}', flush=True)
                continue
            for seed_index, (seed, generator) in enumerate(zip(seeds, generators)):
                generated_controls = model._sample_controls(prepared, generator=generator)
                prediction = model._all_predictions(generated_controls, prepared, context)
                selection = model._select_candidate_mode(generated_controls, prediction, prepared, context)
                generated_xy = prediction['poses'][:, :, 5::5, :2]
                safety = trajectory_safety(model, features, targets, prediction, valid, teacher)
                metrics = compute_planning_metrics(anchor_xy, generated_xy, expert, valid, safety, selection['candidate_scores'])
                for index, identity in enumerate(identities):
                    planning_rows.append({**identity, 'seed': int(seed),
                        **{name: value[index].cpu().tolist() for name, value in metrics.items()},
                        **safety_record(safety, valid, index)})
                    key = tuple(identity[name] for name in ('episode_index', 'frame_index', 'ego_index'))
                    if seed_index == 0 and key in figure_keys:
                        selected = int(selection['selected_mode'][index].cpu())
                        efficiency = model.loss_config['candidate_scoring'].get('efficiency', {})
                        planning_figures[key] = {**anchor_figures[key],
                            'diffusion_candidates': generated_xy[index].cpu().numpy(),
                            'diffusion_valid': valid[index].cpu().numpy(),
                            'selected_raw_xy': generated_xy[index, selected].cpu().numpy(),
                            'selected_mode': selected,
                            'candidate_safe': selection['candidate_safe_mask'][index].cpu().numpy(),
                            'fuel': selection['candidate_fuel_total'][index].cpu().numpy(),
                            'progress': selection['candidate_progress_m'][index].cpu().numpy(),
                            'efficiency_weights': (float(efficiency.get('fuel_weight', 1.0)),
                                                   float(efficiency.get('progress_weight', 1.0)))}
            elapsed = time.perf_counter() - started
            print(f'[ABLATION METRICS] method={method} batch={batch_index}/{len(loader)} '
                  f'elapsed={elapsed:.1f}s eta={elapsed / batch_index * (len(loader)-batch_index):.1f}s', flush=True)
    return anchor_rows, planning_rows, anchor_figures, planning_figures


def _parse_seeds(text: str) -> list[int]:
    values = [int(value.strip()) for value in str(text).split(",") if value.strip()]
    if not values:
        raise ValueError("At least one diffusion inference seed is required")
    return values


def run(args=None):
    parser = argparse.ArgumentParser(
        description="TRACE A0/A1/A2/A3 Adaptive Anchor Ablation (anchors / planning / all)"
    )
    parser.add_argument("--config", default="configs/evaluation/anchor_ablation.yaml")
    parser.add_argument(
        "--diffusion-config", default=None,
        help="Shared diffusion YAML; control.model.num_modes is the sole anchor-count source.",
    )
    parser.add_argument("--allow-trajectory-source-mismatch", action="store_true",
                        help="Allow exploratory evaluation against a different expert trajectory source; records the mismatch")
    parser.add_argument("--checkpoint-a0")
    parser.add_argument("--checkpoint-a1")
    parser.add_argument("--checkpoint-a2")
    parser.add_argument("--checkpoint-a3")
    parser.add_argument("--stage", choices=("anchors", "feasibility", "all"), default=None,
                        help="feasibility computes the six planning metrics")
    parser.add_argument("--methods", nargs="+", choices=("A0", "A1", "A2", "A3"), default=None)
    parser.add_argument("--a0-bank", default=None)
    parser.add_argument("--a2-scorer", default=None)
    parser.add_argument("--a3-scorer", default=None)
    parser.add_argument("--a3-scorer-config", default="configs/train/a3_scorer.yaml")
    parser.add_argument("--scorer-config", default="configs/train/a2_scorer.yaml")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--split", choices=("train", "val", "test"), default=None)
    parser.add_argument("--num-frames", type=int, default=None,
                        help="Planning stage: number of complete synchronized frames; 0 means all")
    parser.add_argument("--num-samples", type=int, default=None,
                        help="Anchor stage: number of raw controlled-ego samples; 0 means all")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None,
                        help="Data loading processes; default 0 avoids extra PyTorch/CUDA imports on Windows")
    parser.add_argument("--seeds", default=None, help="Comma-separated diffusion inference seeds")
    parser.add_argument("--sample-seed", type=int, default=None)
    parser.add_argument("--figure-scenes", type=int, default=None, help="Number of distinct frames in the anchor figure (default: 3)")
    parser.add_argument("--figure-candidate-samples", type=int, default=None,
                        help="Observed ego scenes considered for A2-versus-A1 safety advantage figures")
    parser.add_argument("--figure-seed", type=int, default=None, help="Result-independent figure sampling seed")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--jtp-config", default=None,
                        help="Accepted for command compatibility; metrics use checkpoint training safety parameters")
    parser.add_argument("--feasibility-config", default=None,
                        help="Deprecated alias for --jtp-config")
    parser.add_argument("--skip-feasibility", action="store_true",
                        help="Compatibility alias for --stage anchors")
    parsed = parser.parse_args(args)

    if parsed.jtp_config and parsed.feasibility_config:
        parser.error("Specify only one of --jtp-config and --feasibility-config")
    if parsed.feasibility_config:
        parsed.jtp_config = parsed.feasibility_config

    config_path = resolve_repo_file(parsed.config)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("Anchor Ablation config must be a YAML mapping")
    trajectory_source = cfg.get("trajectory_source", "polynomial")

    diffusion_config = (
        parsed.diffusion_config
        or cfg.get("diffusion_config", "configs/train/diffusion.yaml")
    )
    num_modes, diffusion_config_path = _resolve_num_modes(diffusion_config)
    legacy_num_anchors = cfg.get("num_anchors")
    if legacy_num_anchors is not None and int(legacy_num_anchors) != num_modes:
        print(
            f"[CONFIG] Ignoring stale evaluation num_anchors={legacy_num_anchors}; "
            f"using control.model.num_modes={num_modes}.",
            flush=True,
        )
    # Keep the existing staged evaluator interface while enforcing one K source.
    cfg["num_anchors"] = num_modes

    stage = parsed.stage or cfg.get("stage", "all")
    if parsed.skip_feasibility:
        if parsed.stage not in (None, "anchors"):
            parser.error("--skip-feasibility conflicts with --stage; use --stage anchors")
        stage = "anchors"
    if stage not in ("anchors", "feasibility", "all"):
        parser.error("stage must be anchors, feasibility, or all")

    methods = parsed.methods or cfg.get("methods", ["A0", "A1", "A2"])
    if not methods or len(set(methods)) != len(methods):
        parser.error("--methods must contain one or more unique methods")
    if any(method not in ("A0", "A1", "A2", "A3") for method in methods):
        parser.error("methods must be selected from A0/A1/A2/A3")

    checkpoint_paths = {}
    for method in methods:
        value = getattr(parsed, f"checkpoint_{method.lower()}")
        if not value:
            parser.error(f"--checkpoint-{method.lower()} is required for stage={stage}")
        checkpoint_paths[method] = Path(value)

    dataset_root = resolve_repo_file(parsed.dataset_root or cfg["dataset_root"])
    split = parsed.split or cfg.get("split", "test")
    num_frames = int(parsed.num_frames if parsed.num_frames is not None else cfg.get("num_frames", 0))
    # Preserve the old --num-frames smoke usage for anchor-only stage, but use
    # explicit --num-samples in new commands.
    anchor_num_samples = int(
        parsed.num_samples if parsed.num_samples is not None
        else (parsed.num_frames if parsed.num_frames is not None else cfg.get("num_samples", 5000))
    )
    batch_size = int(parsed.batch_size if parsed.batch_size is not None else cfg.get("batch_size", 16))
    workers = int(parsed.num_workers if parsed.num_workers is not None else cfg.get("num_workers", 0))
    seeds = _parse_seeds(parsed.seeds if parsed.seeds is not None else cfg.get("seeds", "0,1,2"))
    sample_seed = int(parsed.sample_seed if parsed.sample_seed is not None else cfg.get("sample_seed", 2026))
    figure_count = int(parsed.figure_scenes if parsed.figure_scenes is not None else cfg.get('figure_scenes', 3))
    figure_seed = int(parsed.figure_seed if parsed.figure_seed is not None else cfg.get('figure_seed', 2027))
    figure_candidates = int(parsed.figure_candidate_samples if parsed.figure_candidate_samples is not None
                            else cfg.get('figure_candidate_samples', 100))
    if figure_count < 1:
        parser.error('--figure-scenes must be positive')
    if figure_candidates < figure_count:
        parser.error('--figure-candidate-samples must be at least --figure-scenes')
    device_name = parsed.device or cfg.get("device", "auto")
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto" else device_name
    )

    base_output = resolve_repo_file(parsed.output_dir or cfg.get(
        "output_dir", "G:/all_merge/outputs/anchor_ablation/evaluation"
    ))
    output_dir = base_output if parsed.output_dir else base_output / stage / "_".join(methods)

    if 'a1_dataset_root' in cfg:
        raise ValueError('a1_dataset_root is removed; A1 is generated online from dataset_root')
    checkpoint_info, source_info = {}, {}
    scorer_path = None
    models, checkpoint_info = _load_models(
        checkpoint_paths, device, expected_num_modes=num_modes, trajectory_source=trajectory_source,
        allow_trajectory_source_mismatch=parsed.allow_trajectory_source_mismatch
    )
    if parsed.a2_scorer and "A2" in models:
        from highway_env.planner.anchor_scoring.manager import AdaptiveAnchorManager
        model = models["A2"]
        model.anchors_config = dict(model.anchors_config, scorer_checkpoint=parsed.a2_scorer)
        model.anchor_manager = AdaptiveAnchorManager(
            model.anchors_config, device=device, num_selected=num_modes)
        checkpoint_info["A2"]["scorer_override"] = str(resolve_repo_file(parsed.a2_scorer))
        checkpoint_info["A2"]["diffusion_retrained"] = False
    if 'A3' in models and parsed.a3_scorer:
        raise ValueError('A3 planning must use the scorer recorded in its diffusion checkpoint')
    scored = [method for method in ('A2', 'A3') if method in models]
    if scored:
        teacher_cfg, scorer_path = _teacher_config_from_a2(models[scored[0]])
        for method in scored[1:]:
            if _teacher_config_from_a2(models[method])[0] != teacher_cfg:
                raise ValueError('A2/A3 safety teacher configurations differ')
    else:
        scorer_cfg_path = resolve_repo_file(parsed.scorer_config)
        from highway_env.planner.anchor_scoring.config import load_scorer_config
        scorer_cfg = load_scorer_config(scorer_cfg_path)
        teacher_cfg = scorer_cfg["teacher"]
    for method, model in models.items():
        source_info[method] = {
            "strategy": _strategy(model),
            "anchors_config": getattr(model, "anchors_config", {}),
        }
        if method == "A0" and getattr(model, "anchor_manager", None) is not None:
            source_info[method]["fixed_anchor_metadata"] = getattr(
                model.anchor_manager, "metadata", {}
            )

    def safety_signature(model):
        return (model.loss_config['safety'], model.loss_config['ltr'], model.ctrl_cfg.dt,
                tuple(model._weight(key) for key in
                      ('background_collision', 'intertruck_collision', 'ttc', 'road_boundary', 'ltr')))
    if any(safety_signature(model) != safety_signature(models[methods[0]]) for model in models.values()):
        raise ValueError('All methods must share training safety parameters and weights')

    if {'A2', 'A3'} <= set(models):
        a2, a3 = (models[m].anchor_manager
                  for m in ('A2', 'A3'))
        def policy(manager):
            return (manager.builder.resolved_config, manager.num_selected, manager.top_r,
                    float(manager.config.get('trajectory_weight', 1.0)),
                    float(manager.config.get('control_weight', 1.0)), manager.scorer.config)
        if policy(a2) != policy(a3):
            raise ValueError('A2/A3 must share candidate generation, scorer architecture and selection parameters')

    if stage == "anchors":
        from data_pipeline.raw_expert_dataset import RawExpertDataset
        raw_dataset = RawExpertDataset(dataset_root, split=split, max_samples=cfg.get("max_samples"), trajectory_source=trajectory_source, include_platoon_reference=True)
        subset, data_manifest = _select_raw_sample_subset(
            raw_dataset, num_samples=anchor_num_samples, seed=sample_seed, split=split
        )
        print(
            f"[ANCHOR DATA] raw controlled-ego samples={len(raw_dataset)} "
            f"selected={len(subset)} split={split}", flush=True
        )
        if "A1" in methods:
            subset, a1_filter_manifest = _filter_a1_valid_samples(
                subset, expected_anchor_count=num_modes,
                prepare_anchors=models["A1"]._prepare_anchors,
                device=device, batch_size=batch_size, num_workers=workers,
            )
            data_manifest.update(a1_filter_manifest)
        data_manifest["anchor_generation"] = "online A0/A1/A2/A3 generation from current raw scene features"
    else:
        subset, data_manifest = build_complete_frame_subset(
            dataset_root, split, num_frames=0 if 'A1' in methods else num_frames,
            seed=sample_seed, max_samples=cfg.get('max_samples'), trajectory_source=trajectory_source)
        if 'A1' in methods:
            subset, a1_manifest = _filter_a1_and_sample_frames(
                subset, expected_anchor_count=num_modes, num_frames=num_frames, seed=sample_seed,
                prepare_anchors=models['A1']._prepare_anchors, device=device,
                batch_size=batch_size, num_workers=workers)
            data_manifest.update(a1_manifest)
        data_manifest['anchor_generation'] = 'raw scenes; shared control candidate sampling; synchronized frame filter'

    loader = make_loader(subset, batch_size=batch_size, num_workers=workers)
    all_metadata = read_subset_metadata(subset)
    rank_figure_safety = 'A3' not in methods and 'A1' in methods and 'A2' in methods
    figure_selection = {'strategy': 'random distinct frames', 'candidate_samples': 0}
    if rank_figure_safety and stage != 'feasibility':
        figure_metas = sample_figure_candidates(
            all_metadata, count=figure_candidates, seed=figure_seed)
    else:
        figure_metas = select_figure_samples(
            all_metadata, count=figure_count, seed=figure_seed)
    figure_selection['candidate_samples'] = len(figure_metas)
    if len(figure_metas) < figure_count:
        print(f'[ABLATION FIGURE] Only {len(figure_metas)} distinct frames available; plotting all.', flush=True)

    anchor_rows, planning_rows = [], []
    anchor_figures, planning_figures = {}, {}
    for method in methods:
        arows, prows, afigures, pfigures = _evaluate_method(
            method, models[method], loader, device, teacher_cfg, num_modes, figure_metas, stage, seeds)
        anchor_rows.extend(arows)
        planning_rows.extend(prows)
        anchor_figures[method] = afigures
        planning_figures[method] = pfigures
    summary = summarize(anchor_rows, planning_rows, methods=methods)
    output_dir.mkdir(parents=True, exist_ok=True)

    if stage != "feasibility":
        if rank_figure_safety:
            figure_metas, ranking = select_safety_improvement_scenes(
                anchor_figures, count=figure_count,
                planning_payloads=planning_figures if stage == 'all' else None)
            figure_selection.update({
                'strategy': ('A2 safe selected planning trajectory and three safe modes; joint Top-3 score/diversity advantage; '
                             'descending minimum Top-3 score gap, diversity gap, best-mode score gap; '
                             'anchor safety improvement; scene IDs; unique frames'
                             if stage == 'all' else 'descending A1-minus-A2 unsafe anchor count; unique frames'),
                'planning_score_protocol': 'pooled valid candidates per scene; A2 fuel/progress weights; safe Top-3',
                'candidate_samples_requested': figure_candidates,
                'candidate_seed': figure_seed,
                'quantitative_sample_selection_changed': False,
                'positive_gap_candidates': sum(row['unsafe_anchor_reduction'] > 0 for row in ranking),
                'ranking': ranking,
            })
            write_json(output_dir / 'anchor_figure_selection.json', figure_selection)
            for row in ranking:
                if row['selected']:
                    print(f"[ANCHOR FIGURE] episode={row['episode_index']} frame={row['frame_index']} "
                          f"ego={row['ego_index']} unsafe A1={row['A1']['unsafe_count']} "
                          f"A2={row['A2']['unsafe_count']} reduction={row['unsafe_anchor_reduction']}", flush=True)
            if len(figure_metas) < figure_count:
                print(f'[ANCHOR FIGURE] Only {len(figure_metas)} distinct frames available.', flush=True)
        write_csv(output_dir / "anchor_quality_per_sample.csv", anchor_rows)
        draw_anchor_ablation(
            output_dir / "anchor_ablation.pdf",
            [{method: anchor_figures[method][key] for method in methods} for key in figure_metas],
            scene_labels=[f"Scene {i+1}: episode {key[0]}, frame {key[1]}, ego {key[2]}"
                          for i, key in enumerate(figure_metas)],
        )
    if stage != "anchors":
        write_csv(output_dir / "planning_per_sample.csv", planning_rows)
        draw_diffusion_planning(
            output_dir / "anchor_planning_ablation.pdf",
            [{method: planning_figures[method][key] for method in methods} for key in figure_metas],
            scene_labels=[f"Scene {i+1}: episode {key[0]}, frame {key[1]}, ego {key[2]}"
                          for i, key in enumerate(figure_metas)],
        )

    write_csv(output_dir / "anchor_ablation_summary.csv", summary)
    write_latex_table(output_dir / "anchor_ablation_table.tex", summary)

    completed_metrics = list(PAPER_METRIC_KEYS[:5] if stage == 'anchors' else
                             PAPER_METRIC_KEYS[5:] if stage == 'feasibility' else PAPER_METRIC_KEYS)
    reference_model = models[methods[0]]
    manifest = {
        'study': 'TRACE Adaptive Anchor Ablation',
        'trajectory_source': trajectory_source,
        'stage': stage, 'selected_methods': methods,
        'evaluation_protocol': 'Frozen-K2 anchor and generated execution trajectories; no JTP; no Expert row',
        'paper_metrics': list(PAPER_METRIC_KEYS), 'completed_metrics': completed_metrics,
        'definitions': {
            'anchor': 'coarse_controls executed by the shared frozen K2 using observed context',
            'sampling': '8 future XY points at 0.5 s for ADE, hard safety, diversity, W1 and figures; full poses for training safety losses',
            'safe_ratio': 'anchor_safety_cost hard collision/road labels, identical teacher for both sets',
            'safe_score': 'mean of per-mode exp(-weighted training safety loss) over valid modes',
            'w1': 'mean ADE under optimal one-to-one anchor/generated matching, metres, lower is better',
            'top3': 'three valid modes ranked by actual selector score; mean per-mode Safe Score',
            'control_diversity': 'pairwise controls normalized by [2.5, 0.08]',
        },
        'soft_safety_config': reference_model.loss_config['safety'],
        'soft_safety_weights': {key: reference_model._weight(key) for key in
            ('background_collision', 'intertruck_collision', 'ttc', 'road_boundary', 'ltr')},
        'ltr_config': reference_model.loss_config['ltr'],
        'platoon_reference': 'dataset expert reference poses, same as training',
        "dataset": {"root": str(dataset_root), **data_manifest},
        "split": split,
        "num_modes": num_modes,
        "diffusion_config": str(diffusion_config_path),
        "inference_seeds": seeds if stage != "anchors" else [],
        "scorer_checkpoint": str(scorer_path) if scorer_path else None,
        "scorer_sha256": _sha256(Path(scorer_path)) if scorer_path else None,
        "checkpoints": checkpoint_info,
        "anchor_sources": source_info,
        "a2_safety_teacher_config": teacher_cfg,
        "planning_figure_samples": [dict(episode_index=key[0], frame_index=key[1], ego_index=key[2])
                                    for key in figure_metas] if stage != 'anchors' else [],
        "planning_figure_seed": figure_seed,
        "planning_figure_inference_seed": seeds[0] if stage != 'anchors' else None,
        "anchor_figure_samples": [dict(episode_index=key[0], frame_index=key[1], ego_index=key[2])
                                  for key in figure_metas] if stage != 'feasibility' else [],
        "anchor_figure_seed": figure_seed,
        "anchor_figure_selection": figure_selection,
        "iterative_projection_enabled": False,
        "jtp_projector_invoked": False,
        "summary": summary,
        "device": str(device),
        "batch_size": batch_size,
        "sample_seed": sample_seed,
    }
    write_json(output_dir / "evaluation_manifest.json", manifest)
    write_json(output_dir / "evaluation_summary.json", {"summary": summary, "manifest": manifest})
    print(f"[ANCHOR ABLATION DONE] stage={stage} output={output_dir}", flush=True)
    for row in summary:
        print(f"[{row['method']}] {row}", flush=True)
    return {"summary": summary, "output_dir": str(output_dir), "manifest": manifest}


def main():
    run()


if __name__ == "__main__":
    main()
