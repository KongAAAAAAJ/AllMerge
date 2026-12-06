"""Paper tables and figures for the three TRACE fuel execution chains."""
from __future__ import annotations

import numpy as np

from .validation import DISPLAY_NAMES, REQUIRED_LABELS

TABLE_METRICS = ('fuel_l_per_100km', 'fuel_l_per_4s', 'progress_m', 'ade_m', 'fde_m')
PALETTE = {
    'K2': '#2563eb',
    'K2_VT_CPFM': '#0d9488',
    'K2_FUEL': '#ea580c',
}


def _fmt_payload(payload):
    return f'{payload:g} kg'


def latex_payload_table(rows, payloads):
    lookup = {(float(row['payload_kg']), row['method']): row for row in rows}
    lines = [
        r'\begin{table*}[!t]', r'\centering',
        r'\caption{Comparison of K2-Fuel and Independent VT-CPFM Fuel Optimization}',
        r'\label{tab:fuel_ablation}', r'\scriptsize',
        r'\renewcommand{\arraystretch}{1.15}',
        r'\setlength{\tabcolsep}{6pt}',
        r'\begin{tabular}{@{}llccccc@{}}', r'\hline',
        r'\textbf{Payload} & \textbf{Method} & '
        r'\shortstack{\textbf{Fuel}\\\textbf{(L/100 km)} $\downarrow$} & '
        r'\shortstack{\textbf{Total Fuel}\\\textbf{(L)} $\downarrow$} & '
        r'\shortstack{\textbf{Progress}\\\textbf{(m)} $\uparrow$} & '
        r'\shortstack{\textbf{ADE}\\\textbf{(m)} $\downarrow$} & '
        r'\shortstack{\textbf{FDE}\\\textbf{(m)} $\downarrow$} \\',
        r'\hline',
    ]
    for payload in payloads:
        for index, method in enumerate(REQUIRED_LABELS):
            if (payload, method) not in lookup:
                raise ValueError(f'Cannot create paper table: missing {method} at {payload} kg')
            row = lookup[(payload, method)]
            name = DISPLAY_NAMES[method]
            cells = [_fmt_payload(payload) if index == 0 else '', name]
            for key in TABLE_METRICS:
                value = f"{row[key]:.2f}" if key != 'fuel_l_per_4s' else f"{row[key]:.4f}"
                cells.append(r'\textbf{' + value + '}' if method == 'K2_FUEL' else value)
            if method == 'K2_FUEL':
                cells[1] = r'\textbf{' + name + '}'
            lines.append(' & '.join(cells) + r' \\')
        lines.append(r'\hline')
    lines.extend([r'\end{tabular}', r'\end{table*}', ''])
    return '\n'.join(lines)


def _normal_sd_band(xy):
    """Normal projection of repeat variation around the time-aligned mean path."""
    paths = np.asarray(xy, dtype=np.float64)
    if paths.ndim != 3 or paths.shape[1:] != (41, 2) or len(paths) < 1:
        raise ValueError('XY paths must be [repeat,41,2]')
    mean = paths.mean(axis=0)
    tangent = np.gradient(mean, axis=0)
    size = np.linalg.norm(tangent, axis=1, keepdims=True)
    unit = tangent / np.maximum(size, 1e-8)
    unit[size[:, 0] < 1e-8] = [1., 0.]
    normal = np.stack((-unit[:, 1], unit[:, 0]), axis=1)
    signed = np.einsum('ntc,tc->nt', paths - mean[None, :, :], normal)
    sd = signed.std(axis=0, ddof=1) if len(paths) > 1 else np.zeros(len(mean))
    return mean, mean + sd[:, None] * normal, mean - sd[:, None] * normal


def draw_payload_figure(path, curves, payloads, dt):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(11.2, 10.0), constrained_layout=True)
    time = np.arange(41, dtype=np.float64) * dt
    for row, payload in enumerate(payloads):
        ax_speed, ax_xy = axes[row]
        if payload not in curves or set(curves[payload]) != set(REQUIRED_LABELS):
            raise ValueError(f'Missing three-method figure traces for payload {payload}')
        truth_sets = []
        for method in REQUIRED_LABELS:
            repeats = curves[payload][method]
            speed = np.asarray([item['speeds_kmh'] for item in repeats], dtype=np.float64)
            xy = np.asarray([item['xy'] for item in repeats], dtype=np.float64)
            mean = speed.mean(axis=0)
            std = speed.std(axis=0, ddof=1) if len(speed) > 1 else np.zeros_like(mean)
            color = PALETTE[method]
            label = DISPLAY_NAMES[method]
            ax_speed.plot(time, mean, color=color, lw=1.8, label=label)
            ax_speed.fill_between(time, mean - std, mean + std,
                                  color=color, alpha=.15, linewidth=0)
            mid, high, low = _normal_sd_band(xy)
            ax_xy.plot(mid[:, 0], mid[:, 1], color=color, lw=1.8, label=label)
            ax_xy.fill(np.r_[high[:, 0], low[::-1, 0]],
                       np.r_[high[:, 1], low[::-1, 1]],
                       color=color, alpha=.13, linewidth=0)
            truth_sets.extend(item['gt_xy'] for item in repeats)
        expert = np.asarray(truth_sets[0])
        if any(not np.allclose(expert, item, atol=1e-5) for item in truth_sets[1:]):
            raise ValueError('Ground-truth path differs across methods/seeds for one scenario')
        ax_xy.plot(expert[:, 0], expert[:, 1], ls='--', lw=1.4,
                   color='#777777', label='Expert')
        ax_speed.set_title(f'({chr(ord("a") + 2 * row)}) {_fmt_payload(payload)}: speed', fontsize=10)
        ax_xy.set_title(f'({chr(ord("b") + 2 * row)}) {_fmt_payload(payload)}: X-Y path', fontsize=10)
        ax_speed.set(xlabel='Time (s)', ylabel='Longitudinal speed (km/h)')
        ax_xy.set(xlabel='X (m)', ylabel='Y (m)')
        ax_speed.set_xlim(0, 40 * dt)
        ax_xy.set_aspect('auto')
        ymin, ymax = ax_xy.get_ylim()
        if ymax - ymin < 2.0:
            center = .5 * (ymin + ymax)
            ax_xy.set_ylim(center - 1.0, center + 1.0)
        ax_speed.grid(alpha=.17)
        ax_xy.grid(alpha=.17)
        if row == 0:
            ax_speed.legend(frameon=False, fontsize=8, loc='best')
            ax_xy.legend(frameon=False, fontsize=8, loc='best')
    fig.savefig(path, bbox_inches='tight')
    fig.savefig(path.with_suffix('.png'), dpi=220, bbox_inches='tight')
    plt.close(fig)


def draw_fuel_figure(path, curves, payloads, dt):
    """Plot common VT-CPFM cumulative fuel for all three methods."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(8.5, 8.0), constrained_layout=True)
    time = np.arange(41, dtype=np.float64) * dt
    for index, payload in enumerate(payloads):
        axis = axes[index]
        for method in REQUIRED_LABELS:
            repeats = curves[payload][method]
            values = np.asarray([item['cumulative_fuel_l'] for item in repeats], dtype=np.float64)
            mean = values.mean(axis=0)
            std = values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros_like(mean)
            color = PALETTE[method]
            axis.plot(time, mean, color=color, lw=1.8, label=DISPLAY_NAMES[method])
            axis.fill_between(time, mean - std, mean + std,
                              color=color, alpha=.14, linewidth=0)
        axis.set_title(_fmt_payload(payload), fontsize=10)
        axis.set(xlabel='Time (s)', ylabel='Cumulative fuel (L)')
        axis.set_xlim(0, 40 * dt)
        axis.grid(alpha=.17)
        if index == 0:
            axis.legend(frameon=False, fontsize=8, loc='best')
    fig.savefig(path, bbox_inches='tight')
    fig.savefig(path.with_suffix('.png'), dpi=220, bbox_inches='tight')
    plt.close(fig)
