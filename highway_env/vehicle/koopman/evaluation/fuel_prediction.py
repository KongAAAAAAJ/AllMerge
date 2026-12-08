"""Held-out TruckSim evaluation for K2-Fuel and K2 + VT-CPFM."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from highway_env.planner.diffusion.common.fuel import FuelParameters, vt_cpfm_from_states
from highway_env.vehicle.koopman.data.dataset import KoopmanWindowDataset
from highway_env.vehicle.koopman.data.shared_split import load as load_shared, resolve
from highway_env.vehicle.koopman.training.base_train import choose_device
from highway_env.vehicle.koopman.training.neural_train import load_neural

MODEL_NAMES = ('K2 + VT-CPFM', 'K2-Fuel (Ours)')


def load_vt_cpfm_parameters(path: str | Path, project_root: str | Path) -> FuelParameters:
    path = resolve(project_root, path)
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    parameters = config['control']['losses']['fuel']['parameters']
    return FuelParameters(**parameters)


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def liters_to_kg(values_l, density_kg_per_l: float):
    """Convert VT-CPFM or direct-readout liters to fuel mass."""
    return values_l * float(density_kg_per_l)


def window_metrics(pred_rate_kgps: np.ndarray, target_rate_kgps: np.ndarray,
                   pred_total_kg: np.ndarray, target_mass_kg: np.ndarray,
                   pred_rpm: np.ndarray | None = None,
                   target_rpm: np.ndarray | None = None,
                   pred_torque_nm: np.ndarray | None = None,
                   target_torque_nm: np.ndarray | None = None) -> list[dict]:
    """Calculate metrics independently for each prediction window."""
    pred_rate_kgps = np.asarray(pred_rate_kgps, dtype=np.float64)
    target_rate_kgps = np.asarray(target_rate_kgps, dtype=np.float64)
    pred_total_kg = np.asarray(pred_total_kg, dtype=np.float64).reshape(-1)
    target_mass_kg = np.asarray(target_mass_kg, dtype=np.float64)
    target_total_kg = target_mass_kg.sum(axis=1)
    rows = []
    for i in range(len(pred_rate_kgps)):
        row = {
            'fuel_rate_mae_kgps': float(np.mean(np.abs(pred_rate_kgps[i] - target_rate_kgps[i]))),
            'fuel_rate_rmse_kgps': _rmse(pred_rate_kgps[i] - target_rate_kgps[i]),
            'accumulated_fuel_relative_error_percent': float(
                abs(pred_total_kg[i] - target_total_kg[i]) / target_total_kg[i] * 100.0),
            'predicted_fuel_kg': float(pred_total_kg[i]),
            'target_fuel_kg': float(target_total_kg[i]),
        }
        if pred_rpm is not None:
            row['engine_speed_rmse_rpm'] = _rmse(pred_rpm[i] - target_rpm[i])
            row['engine_torque_rmse_nm'] = _rmse(pred_torque_nm[i] - target_torque_nm[i])
        else:
            row['engine_speed_rmse_rpm'] = None
            row['engine_torque_rmse_nm'] = None
        rows.append(row)
    return rows


def summarize_windows(rows: list[dict]) -> dict:
    """Aggregate window metrics without mixing rate and horizon-integral units."""
    if not rows:
        raise ValueError('No prediction windows were evaluated')
    summary = {
        'num_windows': len(rows),
        'fuel_rate_mae_kgps': float(np.mean([r['fuel_rate_mae_kgps'] for r in rows])),
        'fuel_rate_rmse_kgps': float(np.sqrt(np.mean(
            np.square([r['fuel_rate_rmse_kgps'] for r in rows], dtype=np.float64)))),
        'accumulated_fuel_relative_error_percent': float(np.mean(
            [r['accumulated_fuel_relative_error_percent'] for r in rows])),
    }
    rpm = [r['engine_speed_rmse_rpm'] for r in rows if r['engine_speed_rmse_rpm'] is not None]
    torque = [r['engine_torque_rmse_nm'] for r in rows if r['engine_torque_rmse_nm'] is not None]
    summary['engine_speed_rmse_rpm'] = (
        float(np.sqrt(np.mean(np.square(rpm, dtype=np.float64)))) if rpm else None)
    summary['engine_torque_rmse_nm'] = (
        float(np.sqrt(np.mean(np.square(torque, dtype=np.float64)))) if torque else None)
    return summary


def _predict(model, batch, device, dt):
    return model.predict_all(
        batch['state_hist'].to(device),
        batch['control_hist'].to(device),
        batch['future_controls'].to(device),
        dt=dt,
        conditions=batch['conditions'].to(device),
    )


def _checkpoint_path(project_root, value):
    return resolve(project_root, Path(value))


def _load_pair(k2_checkpoint, k2_fuel_checkpoint, split_sha256, device):
    print(f'[FUEL EVAL] Loading K2: {k2_checkpoint}', flush=True)
    k2, k2_info = load_neural(k2_checkpoint, device)
    print(f'[FUEL EVAL] Loading K2-Fuel: {k2_fuel_checkpoint}', flush=True)
    k2_fuel, fuel_info = load_neural(k2_fuel_checkpoint, device)
    if k2_info['model_type'] != 'K2' or fuel_info['model_type'] != 'K2':
        raise ValueError('Both evaluation checkpoints must be K2 models')
    if bool(getattr(k2, 'fuel_enabled', False)):
        raise ValueError('K2 + VT-CPFM baseline must use the ordinary K2 checkpoint')
    if not bool(getattr(k2_fuel, 'fuel_enabled', False)):
        raise ValueError('K2-Fuel checkpoint has no fuel readout')
    settings = fuel_info['model_settings']
    if settings['fuel_prediction'] != 'direct':
        raise ValueError('K2-Fuel checkpoint must use direct fuel prediction')
    if fuel_info['split_sha256'] != split_sha256:
        raise ValueError('K2-Fuel checkpoint does not use the current frozen v1_fuel split')
    if k2.state_dim != k2_fuel.state_dim:
        raise ValueError('K2 and K2-Fuel state dimensions differ')
    return k2, k2_fuel, k2_info, fuel_info


def _evaluate_episode(k2, k2_fuel, episode, cfg, fuel_params, density, device, batch_size):
    data = cfg['data']
    dt = float(data.get('dt_s', 0.1))
    horizon = int(data.get('horizon_steps', 40))
    dataset = KoopmanWindowDataset(
        [episode], history_steps=int(data.get('history_steps', 5)),
        horizon_steps=horizon, warmup_s=float(data.get('warmup_s', 1.0)),
        window_stride=int(data.get('eval_stride', 5)), dt=dt, include_fuel=True)
    if not len(dataset):
        raise ValueError(f'{episode.id} has no complete held-out prediction window')

    method_rows = {name: [] for name in MODEL_NAMES}
    window_rows = []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    started = perf_counter()
    print(f'[FUEL EVAL] {episode.path.stem}: windows={len(dataset)} '
          f'batches={len(loader)} horizon={horizon}', flush=True)
    for batch_index, batch in enumerate(loader):
        with torch.inference_mode():
            pred_k2 = _predict(k2, batch, device, dt)
            pred_fuel = _predict(k2_fuel, batch, device, dt)
            payload = batch['conditions'][:, 0].to(device)
            vt = vt_cpfm_from_states(pred_k2['states'][..., 0], payload, fuel_params, dt=dt)

        target_rate = batch['target_fuel_rate_kgps'].numpy()
        target_mass = batch['target_fuel_mass_kg'].numpy()
        target_rpm = batch['target_engine_rpm'][:, 1:].numpy()
        target_torque = batch['target_engine_torque_nm'].numpy()
        baseline_rows = window_metrics(
            liters_to_kg(vt['fuel_rate'], density).cpu().numpy(), target_rate,
            liters_to_kg(vt['fuel_total'], density).cpu().numpy(), target_mass)
        direct_rate = liters_to_kg(pred_fuel['fuel_rate_lps'], density)
        direct_total = liters_to_kg(pred_fuel['cumulative_fuel_l'][:, -1], density)
        direct_rows = window_metrics(
            direct_rate.cpu().numpy(), target_rate,
            direct_total.cpu().numpy(), target_mass,
            pred_fuel['engine_rpm'][:, 1:].cpu().numpy(), target_rpm,
            pred_fuel['engine_torque_nm'].cpu().numpy(), target_torque)
        method_rows[MODEL_NAMES[0]].extend(baseline_rows)
        method_rows[MODEL_NAMES[1]].extend(direct_rows)

        batch_start = batch_index * batch_size
        for offset, (row_base, row_direct) in enumerate(zip(baseline_rows, direct_rows)):
            _, sample_start = dataset.keys[batch_start + offset]
            start_time = float(episode.time_s[sample_start])
            for model_name, row in ((MODEL_NAMES[0], row_base), (MODEL_NAMES[1], row_direct)):
                window_rows.append({
                    'model': model_name,
                    'sequence': episode.path.stem,
                    'window_start_index': int(sample_start),
                    'window_start_time_s': start_time,
                    **row,
                })
        if batch_index == 0 or (batch_index + 1) % 10 == 0 or batch_index + 1 == len(loader):
            print(f'[FUEL EVAL BATCH] {episode.path.stem} '
                  f'{batch_index + 1}/{len(loader)} elapsed={perf_counter() - started:.1f}s',
                  flush=True)

    per_method = {name: summarize_windows(rows) for name, rows in method_rows.items()}
    for name, summary in per_method.items():
        summary['sequence'] = episode.path.stem
    return per_method, window_rows


def _write_csv(path: Path, rows: list[dict], fields: tuple[str, ...] | None = None):
    if fields is None:
        fields = tuple(rows[0].keys())
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _aggregate_sequences(sequence_rows: list[dict]) -> dict:
    if not sequence_rows:
        raise ValueError('No held-out sequences were evaluated')
    # Sequences are the independent evaluation units; each sequence contributes equally.
    result = {'num_sequences': len(sequence_rows),
              'num_windows': sum(int(row['num_windows']) for row in sequence_rows)}
    for key in ('fuel_rate_mae_kgps', 'accumulated_fuel_relative_error_percent'):
        result[key] = float(np.mean([row[key] for row in sequence_rows]))
    for key in ('fuel_rate_rmse_kgps', 'engine_speed_rmse_rpm', 'engine_torque_rmse_nm'):
        values = [row[key] for row in sequence_rows if row[key] is not None]
        result[key] = float(np.sqrt(np.mean(np.square(values, dtype=np.float64)))) if values else None
    return result


def _write_paper_table(output_dir: Path, summaries: dict):
    rows = []
    for name in MODEL_NAMES:
        summary = summaries[name]
        rows.append({
            'Model': name,
            'Fuel Rate MAE (kg/s)': summary['fuel_rate_mae_kgps'],
            'Fuel Rate RMSE (kg/s)': summary['fuel_rate_rmse_kgps'],
            'Accumulated Fuel Relative Error (%)': summary['accumulated_fuel_relative_error_percent'],
            'Engine Speed RMSE (rpm)': summary['engine_speed_rmse_rpm'],
            'Engine Torque RMSE (N m)': summary['engine_torque_rmse_nm'],
        })
    _write_csv(output_dir / 'koopman_fuel_validation.csv', rows)
    def cell(value):
        return '--' if value is None else f'{value:.6f}'
    tex = r'''\begin{table*}[!t]
\centering
\caption{Fuel Prediction Accuracy of K2-Fuel and VT-CPFM}
\label{tab:koopman_fuel_validation}
\footnotesize
\renewcommand{\arraystretch}{1.25}
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lccccc}
\hline
\textbf{Model} &
\shortstack{\textbf{Fuel Rate MAE}\\$\mathrm{(kg/s)}\downarrow$} &
\shortstack{\textbf{Fuel Rate RMSE}\\$\mathrm{(kg/s)}\downarrow$} &
\shortstack{\textbf{Accumulated Fuel}\\\textbf{Relative Error (\%)}$\downarrow$} &
\shortstack{\textbf{Engine Speed RMSE}\\$\mathrm{(rpm)}\downarrow$} &
\shortstack{\textbf{Engine Torque RMSE}\\$\mathrm{(N\,m)}\downarrow$} \\
\hline
'''
    for row in rows:
        tex += (f"{row['Model']} & " + ' & '.join(cell(row[key]) for key in (
            'Fuel Rate MAE (kg/s)', 'Fuel Rate RMSE (kg/s)',
            'Accumulated Fuel Relative Error (%)', 'Engine Speed RMSE (rpm)',
            'Engine Torque RMSE (N m)')) + r' \\' + '\n')
    tex += r'''\hline
\end{tabular}
\end{table*}
'''
    (output_dir / 'koopman_fuel_validation.tex').write_text(tex, encoding='utf-8')


def evaluate_fuel_prediction(cfg: dict, project_root: str | Path, *,
                             k2_checkpoint: str | Path,
                             k2_fuel_checkpoint: str | Path,
                             vt_cpfm_config: str | Path = 'configs/train/diffusion.yaml',
                             split: str = 'test', data_root: str | Path | None = None,
                             output_dir: str | Path | None = None,
                             device: str = 'auto', batch_size: int = 128) -> dict:
    project_root = Path(project_root).resolve()
    started = perf_counter()
    print(f'[FUEL EVAL] Loading frozen split: {cfg["split"]["path"]}', flush=True)
    print(f'[FUEL EVAL] Scanning/loading ALL accepted dataset episodes: '
          f'{[data_root] if data_root else cfg["data"]["roots"]}', flush=True)
    selected, split_manifest = load_shared(cfg, project_root, data_root)
    print(f'[FUEL EVAL] Data ready in {perf_counter() - started:.1f}s; '
          f'train/val/test={len(selected["train"])}/{len(selected["val"])}/{len(selected["test"])}',
          flush=True)
    episodes = selected[split]
    if not episodes:
        raise ValueError(f'No episodes in frozen {split} split')
    device = choose_device(device)
    print(f'[FUEL EVAL] Using device={device}', flush=True)
    k2_checkpoint = _checkpoint_path(project_root, k2_checkpoint)
    k2_fuel_checkpoint = _checkpoint_path(project_root, k2_fuel_checkpoint)
    k2, k2_fuel, k2_info, fuel_info = _load_pair(
        k2_checkpoint, k2_fuel_checkpoint, split_manifest['sha256'], device)
    density = float(fuel_info['model_settings']['fuel_density_kg_per_l'])
    if not np.isclose(density, float(cfg['model']['fuel']['fuel_density_kg_per_l'])):
        raise ValueError('Evaluation fuel density differs from the K2-Fuel training density')
    fuel_params = load_vt_cpfm_parameters(vt_cpfm_config, project_root)

    sequence_results = {name: [] for name in MODEL_NAMES}
    all_window_rows = []
    for index, episode in enumerate(episodes, start=1):
        per_method, window_rows = _evaluate_episode(
            k2, k2_fuel, episode, cfg, fuel_params, density, device, batch_size)
        for name in MODEL_NAMES:
            sequence_results[name].append(per_method[name])
        all_window_rows.extend(window_rows)
        print(f'[FUEL EVAL] {index}/{len(episodes)} {episode.path.stem}', flush=True)

    summaries = {name: _aggregate_sequences(rows) for name, rows in sequence_results.items()}
    out = (resolve(project_root, output_dir) if output_dir is not None else
           resolve(project_root, Path(cfg['outputs']['evaluation']) / 'fuel_prediction' / split))
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / 'per_sequence_metrics.csv', [
        {'model': name, **row} for name in MODEL_NAMES for row in sequence_results[name]])
    _write_csv(out / 'per_window_metrics.csv', all_window_rows)
    _write_paper_table(out, summaries)
    result = {
        'split': split,
        'split_sha256': split_manifest['sha256'],
        'num_sequences': len(episodes),
        'dt_s': float(cfg['data'].get('dt_s', 0.1)),
        'horizon_steps': int(cfg['data'].get('horizon_steps', 40)),
        'horizon_s': float(cfg['data'].get('dt_s', 0.1)) * int(cfg['data'].get('horizon_steps', 40)),
        'fuel_density_kg_per_l': density,
        'k2_checkpoint': str(k2_checkpoint),
        'k2_fuel_checkpoint': str(k2_fuel_checkpoint),
        'vt_cpfm_parameters': fuel_params.__dict__,
        'metrics': summaries,
        'training_data': {
            'K2 + VT-CPFM': {
                'role': 'original expert dataset',
                'roots': k2_info.get('train_config', {}).get('data', {}).get('roots'),
            },
            'K2-Fuel (Ours)': {
                'role': 'v1_fuel',
                'roots': fuel_info.get('train_config', {}).get('data', {}).get('roots'),
            },
        },
        'evaluation_data': 'held-out v1_fuel sequences',
        'auxiliary_metric_note': 'Engine-speed and engine-torque errors are N/A for K2 + VT-CPFM because this baseline does not predict these auxiliary quantities.',
    }
    (out / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[FUEL EVAL DONE] split={split} sequences={len(episodes)} output={out}', flush=True)
    for name in MODEL_NAMES:
        s = summaries[name]
        print(f"[{name}] MAE={s['fuel_rate_mae_kgps']:.6f} kg/s "
              f"RMSE={s['fuel_rate_rmse_kgps']:.6f} kg/s "
              f"AccumRel={s['accumulated_fuel_relative_error_percent']:.3f}%", flush=True)
    return result
