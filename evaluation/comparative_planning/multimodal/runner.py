"""Run independent TRACE planning or analyze a self-contained saved archive."""
import argparse
import csv
import json
import os
import time

import numpy as np

from ..open_loop import samples, DATA_PROTOCOL, DT, H
from ..reporting import write_csv
from ..runner import ROOT, _method_specs, load_evaluation_config, resolve_path, sha256_file

PROTOCOL = 'trace_multimodal_v1'


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                               default=lambda x: x.item() if isinstance(x, np.generic) else str(x)),
                    encoding='utf-8')


def selected_samples(root, dataset, settings, smoke):
    counts = {}
    fallback = {}
    for sample in samples(root, dataset, settings['scenarios'], settings['physical_cases'],
                          settings['frame_stride'], settings['samples_per_episode'], include_ltr=True):
        row, _, _, _, env, targets, *_ = sample
        group = row['physical_case'], row['scenario']
        if smoke:
            if counts.get(group, 0) >= 5:
                continue
            if all(v.lane_index == t for v, t in zip(env.controlled_vehicles, targets)):
                spare = fallback.setdefault(group, [])
                if len(spare) < 5:
                    spare.append(sample)
                continue
        counts[group] = counts.get(group, 0) + 1
        yield sample
    for group, spare in fallback.items():
        for sample in spare[:5-counts.get(group, 0)]:
            counts[group] = counts.get(group, 0) + 1
            yield sample
    expected = {(c, s) for c in settings['physical_cases'] for s in settings['scenarios']}
    if expected != set(counts):
        raise ValueError(f'Missing requested strata: {expected - set(counts)}')


def predict_archive(cfg, settings, out, smoke):
    from .collector import collect
    from ..inference_worker import _create_runtime
    from highway_env.planner.diffusion.common.background_prediction import PREDICTION_PROTOCOL

    method = settings['method']
    if method != 'trace_k2_fuel':
        raise ValueError('Multimodal V1 requires TRACE K2-Fuel')
    root = resolve_path(cfg['open_loop']['dataset_root'])
    seed = int(cfg['open_loop']['inference_seed'])
    dataset = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if (dataset['protocol'] != DATA_PROTOCOL or dataset['split'] != 'test'
            or dataset['seed_overlap_count'] != 0 or dataset['platoon_size'] != 3):
        raise ValueError('Expected independent three-truck expert test set')
    spec = _method_specs(cfg, {}, [method])[method]
    jtp = resolve_path(cfg['jtp_config'])
    runtime = _create_runtime(method, spec['config'], spec['checkpoint'], jtp, True)
    model = runtime.model
    smooth = model.control_smoothness
    if (model.scene_config.num_modes != 10 or model.anchor_manager.runtime_kind != 'a1'
            or smooth.acceleration_rate_weight != .1 or smooth.steering_rate_weight != .1):
        raise ValueError('Expected Smoothness V1 with ten A1 control anchors')
    index, records = [], []
    start = time.monotonic()
    for sample in selected_samples(root, dataset, settings, smoke):
        records.append(collect(runtime, sample, seed, verify=smoke))
        index.append(dict(sample[0], archive_index=len(index), inference_seed=seed))
        if len(index) % (5 if smoke else 50) == 0:
            print(f'[TRACE] {len(index)} frames in {time.monotonic()-start:.1f}s', flush=True)
    dest = out / 'predictions'
    dest.mkdir(parents=True)
    write_csv(dest / 'sample_index.csv', index)
    archive = dest / 'candidate_predictions.npz'
    np.savez_compressed(archive, **{k: np.stack([r[k] for r in records]) for k in records[0]})
    manifest = dict(protocol=PROTOCOL, smoke=smoke, settings=settings, frames=len(index),
                    method=method, checkpoint=str(spec['checkpoint']), config=str(spec['config']),
                    **spec['metadata'], control_smoothness=vars(model.control_smoothness),
                    dataset=str(root), dataset_manifest_sha256=sha256_file(root / 'manifest.json'),
                    index_sha256=sha256_file(dest / 'sample_index.csv'), archive_sha256=sha256_file(archive),
                    inference_seed=seed, inference_steps=runtime._control_delegate.inference_steps or model.ctrl_cfg.inference_steps,
                    jtp_enabled=True, jtp_config_sha256=sha256_file(jtp),
                    control_bounds=runtime._control_delegate.jtp_projector.cfg['control'],
                    background_prediction=PREDICTION_PROTOCOL, time_s=np.round(np.arange(H+1)*DT, 1).tolist(),
                    online_selection='Independent reset, front to rear. Safe pool first, otherwise minimum violation count then severity within tolerance. Maximize efficiency in pool.',
                    actual_scoring=model.loss_config['candidate_scoring'],
                    safety_config=model.loss_config['safety'],
                    mode_index='zero-based in files, one-based in figure',
                    initial_state='Observed history and measured LTR at zero. Decoded K2 zero nodes stored separately.',
                    coordinates='world poses (m, m, rad), body vx (m/s), 40 controls (m/s^2, rad)',
                    evaluation='40 future nodes, SAT gap <= 0 or center outside road union fails offline safety. Conditional on communicated partner intentions for candidates, actual final platoon for selected.')
    save_json(out / 'manifest.json', manifest)
    print(f'[TRACE] Saved {len(index)} frames to {archive}', flush=True)


def analyze(out, settings):
    from .metrics import evaluate
    from .selection import select
    from .visualization import render
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    dest = out / 'predictions'
    archive = dest / 'candidate_predictions.npz'
    if (manifest['protocol'] != PROTOCOL or manifest['archive_sha256'] != sha256_file(archive)
            or manifest['index_sha256'] != sha256_file(dest / 'sample_index.csv')):
        raise ValueError('Archive protocol or identity mismatch')
    with (dest / 'sample_index.csv').open(encoding='utf-8-sig') as file:
        index = list(csv.DictReader(file))
    with np.load(archive, allow_pickle=False) as z:
        data = dict(z)
    if len(index) != manifest['frames'] or any(len(a) != len(index) for a in data.values()):
        raise ValueError('Archive length mismatch')
    rows, summary = evaluate(out, data, index, manifest, settings)
    chosen = select(out, rows, summary, manifest, settings)
    render(out, chosen, data, manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-config', default='evaluation/comparative_planning/config.yaml')
    parser.add_argument('--output-dir')
    version = parser.add_mutually_exclusive_group()
    version.add_argument('--v2', action='store_true', help='Offline task feasibility and diversity')
    version.add_argument('--v3', action='store_true', help='Historical ranked Top-K hits from V2 metrics')
    version.add_argument('--v4', action='store_true', help='Coverage by number of feasible candidates from V2 metrics')
    version.add_argument('--v5', action='store_true', help='Balanced scenario galleries from V2 metrics and V1 poses')
    version.add_argument('--v6', action='store_true', help='Cross-load galleries with independent alternative cases')
    parser.add_argument('--case-list', help='V5/V6 JSON overrides for the main figure')
    parser.add_argument('--source-dir')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--replot', action='store_true')
    mode.add_argument('--final-only', action='store_true', help='Export the V6 paper figure and portable scene data')
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    _, cfg = load_evaluation_config(args.eval_config)
    if args.case_list and not (args.v5 or args.v6):
        parser.error('--case-list requires --v5 or --v6')
    if args.final_only:
        if not args.v6 or args.source_dir:
            parser.error('--final-only requires --v6 and uses the existing V6 --output-dir')
        from .final_export import run
        run(cfg['multimodal_v6'], args)
        return 0
    if args.v6:
        if args.smoke:
            parser.error('V6 requires complete test archives')
        from .v6 import run
        run(cfg, args)
        return 0
    if args.v2 or args.v3 or args.v4 or args.v5:
        if args.smoke:
            parser.error('Use --source-dir with saved smoke results and a separate --output-dir')
        if args.v5:
            from .v5 import run
            run(cfg['multimodal_v5'], args)
        elif args.v4:
            from .v4 import run
            run(cfg['multimodal_v4'], args)
        elif args.v3:
            from .v3 import run
            run(cfg['multimodal_v3'], args)
        else:
            from .v2 import run
            run(cfg['multimodal_v2'], args)
        return 0
    if args.source_dir:
        parser.error('--source-dir requires --v2, --v3, --v4, --v5 or --v6')
    settings = cfg['multimodal']
    default = settings['output_dir'] + ('_smoke' if args.smoke else '')
    out = resolve_path(args.output_dir or default)
    if not args.replot:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f'Use --replot or a fresh output directory: {out}')
        predict_archive(cfg, settings, out, args.smoke)
    analyze(out, settings)
    print(f'[MULTIMODAL DONE] {out}')
    return 0
