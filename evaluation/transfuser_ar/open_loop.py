"""Open-loop evaluation for a trained AllMerge TransFuser-AR checkpoint."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_pipeline.dataset_factory import build_expert_dataset
from highway_env.planner.transfuser_ar.runtime import TransFuserARRuntime


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate TransFuser-AR on AllMerge expert trajectories")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--trajectory-source", default="trucksim_closed_loop")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit-samples", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    dataset_root = args.dataset_root or payload.get("dataset_root")
    if not dataset_root:
        raise ValueError("Provide --dataset-root or use a checkpoint containing dataset_root")
    dataset = build_expert_dataset(
        dataset_root,
        split=args.split,
        max_samples=(args.limit_samples if args.limit_samples else None),
        include_platoon_reference=False,
        trajectory_source=args.trajectory_source,
        data_source="trucksim",
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    runtime = TransFuserARRuntime(checkpoint, device=args.device)

    totals = {"sparse_ade_m": 0.0, "sparse_fde_m": 0.0,
              "dense_ade_m": 0.0, "dense_fde_m": 0.0}
    latency_sum_ms = 0.0
    batch_count = 0
    rows = []
    count = 0
    with torch.inference_mode():
        for batch in loader:
            features, targets, metadata = batch
            result = runtime.infer(features)
            sparse_pred = result["trajectory"]
            dense_pred = result["trajectory_dense"]
            sparse_gt = targets["trajectory"].to(runtime.device, dtype=torch.float32)
            dense_gt = targets["trajectory_dense"].to(runtime.device, dtype=torch.float32)
            sparse_error = torch.linalg.vector_norm(sparse_pred - sparse_gt, dim=-1)
            dense_error = torch.linalg.vector_norm(dense_pred - dense_gt, dim=-1)
            batch_size = int(sparse_gt.shape[0])
            totals["sparse_ade_m"] += float(sparse_error.mean(dim=1).sum())
            totals["sparse_fde_m"] += float(sparse_error[:, -1].sum())
            totals["dense_ade_m"] += float(dense_error.mean(dim=1).sum())
            totals["dense_fde_m"] += float(dense_error[:, -1].sum())
            latency_sum_ms += float(result["latency_ms"])
            batch_count += 1
            count += batch_size
            for i in range(batch_size):
                def _meta_value(key, index):
                    value = metadata.get(key)
                    if value is None:
                        return ""
                    if torch.is_tensor(value):
                        return int(value[index])
                    if isinstance(value, (list, tuple)):
                        return value[index]
                    return value
                rows.append({
                    "episode_index": _meta_value("episode_index", i),
                    "frame_index": _meta_value("frame_index", i),
                    "ego_index": _meta_value("ego_index", i),
                    "sparse_ade_m": float(sparse_error[i].mean()),
                    "sparse_fde_m": float(sparse_error[i, -1]),
                    "dense_ade_m": float(dense_error[i].mean()),
                    "dense_fde_m": float(dense_error[i, -1]),
                })

    if count == 0:
        raise RuntimeError("No evaluation samples were processed")
    metrics = {key: value / count for key, value in totals.items()}
    metrics["batch_latency_ms"] = latency_sum_ms / max(batch_count, 1)
    metrics.update({"samples": count, "batches": batch_count, "split": args.split,
                    "trajectory_source": args.trajectory_source,
                    "checkpoint": str(checkpoint)})
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else checkpoint.parent / "open_loop_eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if rows:
        with (output_dir / "per_sample.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"[OPEN LOOP DONE] {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
