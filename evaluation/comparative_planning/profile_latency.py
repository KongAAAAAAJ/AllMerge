"""Paired single-ego and full-batch latency diagnostics on saved expert frames."""
import argparse
import json
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .inference_worker import _create_runtime
from .open_loop import predict, samples
from .reporting import write_csv
from .runner import load_evaluation_config, resolve_path


def profile(runtime, method, frames, size, seed, rounds=1, warmup=3, output=None):
    from highway_env.planner.diffusion.inference import platoon
    model = runtime.model
    def sync():
        if runtime.device.type == 'cuda':
            torch.cuda.synchronize(runtime.device)

    def call(frame):
        identity, features, origins, dims, env, targets = frame[:6]
        return predict(runtime, method, {k:v[:size] for k,v in features.items()},
                       origins[:size], dims, env, targets[:size], seed, return_timing=True)

    for _ in range(warmup):
        call(frames[0])
    baseline = [call(frame) for _ in range(rounds) for frame in frames]
    if output:
        write_csv(output/'calls.csv', [dict(**frames[i%len(frames)][0],repeat=i//len(frames),
                  total=t,**timing) for i,(_,t,timing) in enumerate(baseline)])
        np.save(output/'poses.npy',np.stack([r[0] for r in baseline[:len(frames)]]))
    rows = []
    with ExitStack() as stack:
        def instrument(obj, name, label):
            original = getattr(obj, name)
            def measured(*args, **kwargs):
                sync()
                start = time.perf_counter()
                before = sum(parts.values())
                result = original(*args, **kwargs)
                sync()
                # Exclusive time: remove any nested measured stages.
                parts[label] += (time.perf_counter()-start)*1000 - (sum(parts.values())-before)
                return result
            stack.enter_context(patch.object(obj, name, measured))

        instrument(model.scene_encoder, 'forward', 'encoder')
        if method.startswith('trace_'):
            for name, label in [('_prepare_anchors','anchors'), ('_sample_controls','sampling_other'),
                                ('_all_predictions','rollout'), ('_select_candidate_mode','selection'),
                                ('selected_prediction','extract')]:
                instrument(model, name, label)
            instrument(model.denoiser, 'forward', 'denoising')
            delegate = runtime._control_delegate
            instrument(delegate.jtp_projector, 'project', 'projection')
            instrument(delegate, '_apply_jtp_result', 'apply_projection')
            instrument(platoon, '_risk', 'risk')
            instrument(platoon, 'compute_fuel_objective', 'final_fuel')
            instrument(delegate, '_add_dense_derivatives', 'derivatives')
        else:
            instrument(model.decoder, 'forward', 'decoder')
        for frame, (expected, elapsed, timing) in zip(frames, baseline):
            parts = Counter()
            poses, total, _ = call(frame)
            np.testing.assert_allclose(poses, expected, atol=1e-4, rtol=1e-5)
            rows.append(dict(**frame[0], batch=size, total=elapsed, **timing,
                             profiled_total=total, other=total-sum(parts.values()), **parts))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--per-scene', type=int, default=6)
    parser.add_argument('--methods', nargs='+', default=['trace_k2_fuel','transfuser_ar'])
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--reference-a1', action='store_true',
                        help='Use the original per-vehicle A1 implementation for comparison')
    args = parser.parse_args()
    if min(args.rounds, args.per_scene) < 1 or args.warmup < 0:
        parser.error('Require positive rounds and per-scene count, and nonnegative warmup')
    _, cfg = load_evaluation_config('evaluation/comparative_planning/config.yaml')
    oc = cfg['open_loop']
    root = resolve_path(oc['dataset_root'])
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    frames = []
    for scene in cfg['scenarios']:
        pool = list(samples(root, manifest, [scene], [cfg['primary_physical_case']],
                            oc['frame_stride'], oc['samples_per_episode']))
        frames.extend(pool[i] for i in np.linspace(0,len(pool)-1,min(len(pool),args.per_scene),dtype=int))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    metadata = dict(warmup=args.warmup, rounds=args.rounds, frames=len(frames),
                    case=cfg['primary_physical_case'], scenarios=cfg['scenarios'],
                    reference_a1=args.reference_a1, methods=args.methods,
                    torch=torch.__version__, gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
    (args.output_dir/'benchmark.json').write_text(json.dumps(metadata,indent=2))
    summaries = {}
    for method in args.methods:
        spec = cfg['methods'][method]
        runtime = _create_runtime(method,resolve_path(spec['config']),resolve_path(spec['checkpoint']),
                                  resolve_path(cfg['jtp_config']),True)
        if args.reference_a1 and method.startswith('trace_'):
            manager = runtime.model.anchor_manager
            original = manager.select
            def reference(features, select=original):
                features.pop('_a1_host', None)
                return select(features)
            manager.select = reference
        print(method, runtime.device, len(frames), flush=True)
        for size in (1,3):
            key = f'{method}_b{size}'
            folder = args.output_dir/key
            folder.mkdir()
            rows = profile(runtime, method, frames, size, oc['inference_seed'],args.rounds,args.warmup,folder)
            write_csv(args.output_dir/f'{key}.csv', rows)
            stats = {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in frames[0][0]}
            stats['p95'] = float(np.percentile([r['total'] for r in rows],95))
            if args.rounds > 1:
                import csv
                with (folder/'calls.csv').open(encoding='utf-8-sig') as stream:
                    calls = list(csv.DictReader(stream))
                for label in ('total','jtp_latency_ms','planning_latency_without_jtp_ms'):
                    stats[label] = float(np.mean([float(r[label]) for r in calls]))
                stats['p95'] = float(np.percentile([float(r['total']) for r in calls],95))
            summaries[key] = stats
            print(key, {k:round(v,3) for k,v in stats.items()}, flush=True)
            (args.output_dir/'summary.json').write_text(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
