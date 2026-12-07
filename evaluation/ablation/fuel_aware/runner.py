"""Unified open-loop evaluation for K2, K2 + VT-CPFM and K2-Fuel."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_pipeline.raw_expert_dataset import RawExpertDataset
from highway_env.planner.diffusion.common.execution import K2_CONTEXT
from highway_env.planner.diffusion.config.experiment import load_mode_yaml, resolve_repo_file
from highway_env.planner.diffusion.training.control import load_control_checkpoint

from .metrics import evaluate_sample_metrics
from .reporting import (TABLE_METRICS, draw_fuel_figure, draw_payload_figure,
                        latex_payload_table)
from .sampling import parse_payloads, select_figure_samples, select_payload_samples
from .statistics import (_write_csv, parse_multi_checkpoint_specs, parse_seeds,
                         summarize_multiseed, summarize_per_sample_repeats)
from .validation import (DISPLAY_NAMES, REQUIRED_LABELS, FUEL_SOURCES, check_ablation_objectives,
                         check_checkpoint_compatibility, checkpoint_hash,
                         fuel_parameters_from_yaml, k2_signature,
                         k2_structure_signature, resolve_device,
                         shared_loss_signature)


def _infer_one(model, dataset, *, seed, train_seed, method, device,
               batch_size, num_workers, params, threshold):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device.type == 'cuda')
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    rows, figures = [], {}
    global_index = 0
    with torch.inference_mode():
        for features_cpu, targets_cpu, _ in loader:
            missing = [key for key in K2_CONTEXT if key not in targets_cpu]
            if missing:
                raise KeyError(f'Expert shard missing K2 context: {missing}')
            if 'trajectory_dense' not in targets_cpu:
                raise KeyError('Expert shard missing 40-step trajectory_dense')
            features = {key: value.to(device, non_blocking=True)
                        for key, value in features_cpu.items()}
            context = {key: targets_cpu[key].to(device, non_blocking=True)
                       for key in K2_CONTEXT}
            truth = targets_cpu['trajectory_dense'].to(device)
            prediction = model.infer_multimodal(features, generator=generator, context=context)
            metrics = evaluate_sample_metrics(
                prediction, {'trajectory_dense': truth}, features, context,
                fuel_params=params, dt=model.ctrl_cfg.dt,
                progress_threshold_m=threshold,
            )
            for index in range(len(truth)):
                shard_id, shard_sample_index = dataset._index[global_index]
                scalar = lambda key: float(metrics[key][index].detach().cpu().item())
                native_fuel = scalar('native_fuel_kg') if 'native_fuel_kg' in metrics else None
                native_rate = scalar('native_fuel_rate_mean_kgps') if 'native_fuel_rate_mean_kgps' in metrics else None
                rows.append(dict(
                    method=method,
                    method_name=DISPLAY_NAMES[method],
                    fuel_source=model.loss_config['fuel']['source'],
                    train_seed=train_seed,
                    inference_seed=int(seed),
                    sample_index=global_index,
                    original_sample_index=dataset.source_indices[global_index],
                    shard_name=dataset.shard_paths[shard_id].name,
                    shard_sample_index=shard_sample_index,
                    selected_mode=int(metrics['selected_mode'][index].item()),
                    fuel_l=scalar('fuel_l'),
                    distance_m=scalar('distance_m'),
                    fuel_l_per_100km=scalar('fuel_l_per_100km'),
                    native_fuel_kg=native_fuel,
                    native_fuel_rate_mean_kgps=native_rate,
                    progress_m=scalar('progress_m'),
                    pvr=scalar('pvr'),
                    ade_m=scalar('ade_m'),
                    fde_m=scalar('fde_m'),
                    goal_terminal_error_m=scalar('goal_terminal_error_m'),
                    speed_mae_proxy_kmh=scalar('speed_mae_proxy_kmh'),
                    rms_longitudinal_jerk_m_s3=scalar('rms_longitudinal_jerk_m_s3'),
                    initial_speed_kmh=float(context['koopman_state_hist_si'][index, -1, 0].item()) * 3.6,
                    payload_kg=float(context['koopman_payload_kg'][index].item()),
                    road_mu=float(context['koopman_road_mu'][index].item()),
                ))
                xy = prediction['pose'][index, :, :2].detach().cpu().numpy().copy()
                gt_future = truth[index].detach().cpu().numpy()
                gt_xy = np.concatenate((np.zeros_like(gt_future[:1]), gt_future), axis=0)
                figures[global_index] = dict(
                    speeds_kmh=metrics['speeds_kmh'][index].detach().cpu().numpy().copy(),
                    cumulative_fuel_l=metrics['cumulative_fuel_l'][index].detach().cpu().numpy().copy(),
                    xy=xy,
                    gt_xy=gt_xy,
                )
                global_index += 1
    return rows, figures


def _grouped_summary(records, groups, payloads):
    index_to_payload = {int(index): float(payload)
                        for payload, indices in groups.items() for index in indices}
    nested = {payload: defaultdict(lambda: defaultdict(dict)) for payload in payloads}
    for method, trainings in records.items():
        for train_seed, inference_runs in trainings.items():
            for inference_seed, rows in inference_runs.items():
                grouped_rows = {payload: [] for payload in payloads}
                for row in rows:
                    grouped_rows[index_to_payload[row['sample_index']]].append(row)
                for payload in payloads:
                    if not grouped_rows[payload]:
                        raise RuntimeError(f'Empty payload group {payload} for {method}@{train_seed}/{inference_seed}')
                    nested[payload][method][train_seed][inference_seed] = grouped_rows[payload]
    summary_rows, seed_rows = [], []
    for payload in payloads:
        summary, details = summarize_multiseed(nested[payload])
        summary_rows.extend({'payload_kg': payload, **values}
                            for values in summary.values())
        seed_rows.extend({'payload_kg': payload, **row} for row in details)
    return summary_rows, seed_rows


def eval_payload_ablation(checkpoints, *, yaml_config, dataset_root,
    split='val', num_samples=99, batch_size=2, num_workers=0, device='auto',
    inference_seeds=(0, 1, 2, 3, 4), output_dir,
    progress_threshold_m=60., payloads=(0., 3500., 7000.),
    payload_tolerance_kg=1., sample_seed=2026):
    payloads = parse_payloads(payloads)
    inference_seeds = parse_seeds(inference_seeds)
    checkpoint_map = checkpoints if all(isinstance(key, tuple) for key in checkpoints) else {
        (method, 'single'): path for method, path in checkpoints.items()
    }
    selected_methods = {method for method, _ in checkpoint_map}
    if not selected_methods or not selected_methods <= set(REQUIRED_LABELS):
        raise ValueError('Select one or more of: ' + ', '.join(REQUIRED_LABELS))
    methods = [method for method in REQUIRED_LABELS if method in selected_methods]
    train_ids = sorted({seed for _, seed in checkpoint_map})
    for train_seed in train_ids:
        missing = [method for method in methods if (method, train_seed) not in checkpoint_map]
        if missing:
            raise ValueError(f'Missing paired checkpoints for train seed {train_seed}: {missing}')
    if num_samples < 0 or 0 < num_samples < 3 or batch_size < 1 or num_workers < 0:
        raise ValueError('Invalid evaluation size or batch setting')

    params = fuel_parameters_from_yaml(yaml_config)
    selected_device = resolve_device(device)
    root = resolve_repo_file(dataset_root)
    source = RawExpertDataset(root, split=split)
    if not len(source):
        raise ValueError('Raw fuel evaluation split is empty')
    print(f'[RAW DATASET] samples={len(source)} root={root}', flush=True)
    dataset, groups, available = select_payload_samples(
        source, payloads, max_samples=num_samples,
        sample_seed=sample_seed, tolerance_kg=payload_tolerance_kg,
    )

    checkpoint_info, reference = {}, None
    for train_seed in train_ids:
        for method in methods:
            checkpoint = resolve_repo_file(checkpoint_map[(method, train_seed)])
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            model, payload = load_control_checkpoint(checkpoint, device='cpu')
            check_ablation_objectives(method, model, params)
            progress_minimum = float(model.loss_config['progress']['minimum_progress_m'])
            if not math.isclose(progress_minimum, progress_threshold_m, abs_tol=1e-7):
                raise ValueError(f'{method}@{train_seed} progress threshold differs from evaluation')
            metadata = dict(
                model_config=payload['model_config'],
                control_config=payload['control_config'],
                anchors_config=payload['anchors_config'],
                shared_loss_signature=shared_loss_signature(model.loss_config),
                k2_signature=k2_signature(model),
                k2_structure_signature=k2_structure_signature(model),
                execution_kind=model.vehicle_model.kind,
                fuel_enabled=model.vehicle_model.koopman.fuel_enabled,
                mode_selection=model.loss_config.get('mode_selection'),
            )
            if reference is None:
                reference = metadata
            check_checkpoint_compatibility(reference, metadata, f'{method}@{train_seed}')
            checkpoint_info[f'{method}@{train_seed}'] = dict(
                checkpoint=str(checkpoint),
                sha256=checkpoint_hash(checkpoint),
                epoch=payload.get('epoch'),
                fuel_source=model.loss_config['fuel']['source'],
                fuel_enabled=model.vehicle_model.koopman.fuel_enabled,
                training_loss_config=model.loss_config,
                k2_signature=metadata['k2_signature'],
            )
            del model

    output = resolve_repo_file(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = defaultdict(lambda: defaultdict(dict))
    all_rows = []
    sample_traces = {index: {method: [] for method in methods} for index in range(len(dataset))}
    for train_seed in train_ids:
        for method in methods:
            checkpoint = resolve_repo_file(checkpoint_map[(method, train_seed)])
            model, _ = load_control_checkpoint(checkpoint, device='cpu')
            model.to(selected_device).eval()
            for inference_seed in inference_seeds:
                print(f'[FUEL ABLATION] {method}@{train_seed} seed={inference_seed} n={len(dataset)}',
                      flush=True)
                rows, traces = _infer_one(
                    model, dataset, seed=inference_seed, train_seed=train_seed,
                    method=method, device=selected_device, batch_size=batch_size,
                    num_workers=num_workers, params=params,
                    threshold=progress_threshold_m,
                )
                if len(rows) != len(dataset):
                    raise RuntimeError('Dataset item count mismatch')
                records[method][train_seed][inference_seed] = rows
                all_rows.extend(rows)
                for index, trace in traces.items():
                    sample_traces[index][method].append(trace)
            del model
            if selected_device.type == 'cuda':
                torch.cuda.empty_cache()

    expected = [(row['shard_name'], row['shard_sample_index'])
                for row in records[methods[0]][train_ids[0]][inference_seeds[0]]]
    for method in methods:
        for train_seed in train_ids:
            for inference_seed in inference_seeds:
                actual = [(row['shard_name'], row['shard_sample_index'])
                          for row in records[method][train_seed][inference_seed]]
                if actual != expected:
                    raise RuntimeError(f'Mismatched samples in {method}@{train_seed}/seed{inference_seed}')

    overall_summary, by_seed = summarize_multiseed(records)
    payload_summary, by_seed_payload = _grouped_summary(records, groups, payloads)
    _write_csv(output / 'metrics_per_sample.csv', all_rows)
    _write_csv(output / 'metrics_per_sample_summary.csv', summarize_per_sample_repeats(all_rows))
    _write_csv(output / 'metrics_summary.csv', list(overall_summary.values()))
    _write_csv(output / 'metrics_by_seed.csv', by_seed)
    _write_csv(output / 'metrics_summary_by_payload.csv', payload_summary)
    _write_csv(output / 'metrics_by_seed_payload.csv', by_seed_payload)
    (output / 'fuel_ablation_table.tex').write_text(
        latex_payload_table(payload_summary, payloads), encoding='utf-8')

    selected, selection_details = select_figure_samples(groups, payloads, all_rows, sample_traces)
    traces_by_payload = {payload: sample_traces[index] for payload, index in selected.items()}
    figure_examples = {}
    for payload, index in selected.items():
        shard_id, shard_sample_index = dataset._index[index]
        example = next(row for row in all_rows if row['sample_index'] == index)
        figure_examples[str(payload)] = dict(
            local_sample_index=index,
            original_sample_index=dataset.source_indices[index],
            shard=dataset.shard_paths[shard_id].name,
            shard_sample_index=shard_sample_index,
            actual_payload_kg=example['payload_kg'],
            road_mu=example['road_mu'],
            initial_speed_kmh=example['initial_speed_kmh'],
            **selection_details[payload],
        )
    draw_payload_figure(output / 'fuel_ablation.pdf', traces_by_payload,
                        payloads, reference['control_config']['dt'])
    draw_fuel_figure(output / 'fuel_consumption.pdf', traces_by_payload,
                     payloads, reference['control_config']['dt'])

    manifest = dict(
        study='TRACE fuel-aware open-loop ablation',
        evaluation_type='open_loop',
        success_metric=False,
        methods=methods,
        method_names={method: DISPLAY_NAMES[method] for method in methods},
        fuel_objectives={method: FUEL_SOURCES[method] for method in methods},
        paper_comparison=methods,
        paper_metrics=TABLE_METRICS,
        auxiliary_metrics=('pvr_pct', 'goal_terminal_error_m',
                           'speed_mae_proxy_kmh', 'rms_longitudinal_jerk_m_s3'),
        payloads_kg=payloads,
        payload_tolerance_kg=payload_tolerance_kg,
        full_split_counts_by_payload={str(key): value for key, value in available.items()},
        selected_counts_by_payload={str(key): len(value) for key, value in groups.items()},
        figure_selection='Per payload, retain the trajectory-quality half and select the sample with the largest combined fuel-spread and speed-gap ranks',
        figure_examples=figure_examples,
        sample_seed=sample_seed,
        training_seed_ids=train_ids,
        inference_seeds=inference_seeds,
        std_basis='Time-aligned inference/training repetitions, mean +/- 1 SD; spatial SD projected onto mean path normal',
        sample_ids=[{'original_index': original_index,
                     'shard': dataset.shard_paths[dataset._index[index][0]].name,
                     'shard_sample_index': dataset._index[index][1]}
                    for index, original_index in enumerate(dataset.source_indices)],
        split=split,
        eval_samples=len(dataset),
        dataset_root=str(root),
        dataset_format='trace_expert_raw_k2_v3',
        fuel_parameters=vars(params),
        frozen_k2_signature_k2=reference['k2_signature'],
        configuration=str(resolve_repo_file(yaml_config)),
        checkpoint_info=checkpoint_info,
        common_fuel_evaluation='VT-CPFM applied to predicted K2 longitudinal speeds for selected methods',
        native_fuel_diagnostic='K2-Fuel native cumulative fuel readout in kg, recorded only for K2-Fuel',
        fuel_definition='100000 * sum(VT-CPFM fuel [L]) / sum(K2 executed XY distance [m]) for each run',
        fuel_note='Common VT-CPFM values are model-based estimates, not TruckSim measured fuel. K2-Fuel native predictions are separately recorded in kg.',
    )
    (output / 'evaluation_manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print('[FUEL ABLATION DONE]', output, flush=True)
    for row in payload_summary:
        print(f"[{row['payload_kg']:g} kg] {row['method']} " +
              ' '.join(f'{key}={row[key]:.3f}' for key in TABLE_METRICS), flush=True)
    return dict(summary_by_payload=payload_summary, summary=overall_summary,
                manifest=manifest, output_dir=output)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='TRACE K2 / K2 + VT-CPFM / K2-Fuel payload-stratified evaluator')
    parser.add_argument('--checkpoint', action='append', required=True,
        help='Select 1-3 methods: K2=path, K2_VT_CPFM=path, K2_FUEL=path; use @train_seed for repeated training runs')
    parser.add_argument('--config', default='configs/train/fuel_ablation/base.yaml')
    parser.add_argument('--dataset-root', default=None)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    parser.add_argument('--num-samples', type=int, default=99,
        help='Total stratified sample count; 0 evaluates all matching samples')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--payloads', default='0,3500,7000')
    parser.add_argument('--payload-tolerance-kg', type=float, default=1.0)
    parser.add_argument('--sample-seed', type=int, default=2026)
    parser.add_argument('--progress-threshold-m', type=float, default=60.)
    parser.add_argument('--output-dir', default='outputs/fuel_ablation/evaluation')
    args = parser.parse_args(argv)
    checkpoints = parse_multi_checkpoint_specs(args.checkpoint)
    cfg = load_mode_yaml(args.config)
    dataset_root = args.dataset_root or cfg['training']['dataset_root']
    eval_payload_ablation(
        checkpoints, yaml_config=args.config, dataset_root=dataset_root,
        split=args.split, num_samples=args.num_samples, batch_size=args.batch_size,
        num_workers=args.num_workers, device=args.device,
        inference_seeds=parse_seeds(args.seeds), output_dir=args.output_dir,
        progress_threshold_m=args.progress_threshold_m,
        payloads=parse_payloads(args.payloads),
        payload_tolerance_kg=args.payload_tolerance_kg,
        sample_seed=args.sample_seed,
    )
    return 0
