"""Replot JTP stability figures from saved NPZ files; no model dependencies."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# ---------------- Editable style settings ----------------
# Fonts are points. FONT_SCALE affects text only, never line widths.
FONT_FAMILY = 'Times New Roman'
FONT_SCALE = 1.5
FONT_SIZES = dict(base=12, title=15, axis_label=14, tick=12, legend=14, load_label=14)

# Line widths are points; edit each category independently.
LINE_WIDTHS = dict(baseline=2.9, jtp=3.0, baseline_limit=2.0,
                   jtp_limit=2.0, grid=1.6, spine=1.6)
COLORS = dict(baseline='#2563eb', jtp='#ea580c',
              baseline_limit='#333333', jtp_limit='#777777')
LINE_STYLES = dict(baseline='--', jtp='-', baseline_limit=':', jtp_limit='-.')
SHADE_ALPHA = dict(baseline=0.10, jtp=0.12)
GRID_ALPHA = 0.2

FIGURE_SIZE = (24, 12)  # Width, height in inches.
# Fractions of figure width/height; reserve the bottom for the shared legend.
LAYOUT_RECT = (0.0, 0.06, 1.0, 1.0)  # left, bottom, right, top
# None uses tight_layout spacing. Numbers use Matplotlib wspace/hspace units.
SUBPLOT_WSPACE = None
SUBPLOT_HSPACE = None
TITLE_PAD = 8.0  # Points.
AXIS_LABEL_PAD = 4.0  # Points.
LEGEND_POSITION = (0.5, 0.02)  # Figure fractions; increase y to move upward.
LEGEND_LOCATION = 'lower center'
LEGEND_COLUMNS = 4
LEGEND_BORDER_PAD = 0.5
# Load badges use axes-relative positions, matching the manual anchor labels.
SHOW_LOAD_LABEL = True
LOAD_LABEL_POSITION = (0.025, 0.94)
LOAD_LABEL_COLORS = dict(low='#EAD8C4', medium='#CCDDE8', high='#D4E5D5')
LOAD_LABEL_ALPHA = 0.55
LOAD_LABEL_EDGE_COLOR = '#555555'
LOAD_LABEL_LINEWIDTH = 1.3
LOAD_LABEL_PAD = 0.30

# Per-column axis limits: None = automatic, or e.g. (0, 4) / (0, 0.3).
X_LIMITS = dict(yaw=None, beta=None, roll=None, ltr=None)
Y_LIMITS = dict(yaw=None, beta=None, roll=None, ltr=None)

PANEL_LIMITS = {
    (1, 1): dict(xlim=None, ylim=None),  # (a)
    (1, 2): dict(xlim=None, ylim=None),  # (b)
    (1, 3): dict(xlim=None, ylim=(-0.01, 0.075)),  # (c)
    (1, 4): dict(xlim=None, ylim=(-0.1, 0.8)),  # (d)
    (2, 1): dict(xlim=None, ylim=None),  # (e)
    (2, 2): dict(xlim=None, ylim=None),  # (f)
    (2, 3): dict(xlim=None, ylim=(-0.01, 0.09)),  # (g)
    (2, 4): dict(xlim=None, ylim=(-0.1, 0.95)),  # (h)
    (3, 1): dict(xlim=None, ylim=None),  # (i)
    (3, 2): dict(xlim=None, ylim=None),  # (j)
    (3, 3): dict(xlim=None, ylim=(-0.01, 0.075)),  # (k)
    (3, 4): dict(xlim=None, ylim=(-0.1, 0.95)),  # (l)
}
PNG_DPI = 180
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GROUPS = ('low', 'medium', 'high')
GROUP_LABELS = dict(low='Low load', medium='Medium load', high='High load')
METRICS = ('yaw', 'beta', 'roll', 'ltr')
LABELS = dict(yaw=('Yaw rate', '|r| (rad/s)'),
              beta=('Sideslip angle', '|β| (rad)'),
              roll=('Roll angle', '|φ| (rad)'),
              ltr=('Lateral load transfer ratio', '|LTR|'))
REQUIRED_FIELDS = (
    'case_kind', 'case_metric', 'payload_group', 'exemplar_index', 'dt_s',
    'nominal_states', 'projected_states', 'nominal_ltr', 'projected_ltr',
    'nominal_stability_bounds', 'projected_stability_bounds',
    'selection_grade', 'episode_index', 'frame_index', 'ego_index', 'payload_kg',
)


def resolve_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def _validate_case(case, group, metric):
    for key, expected in (('case_kind', 'stability'), ('case_metric', metric), ('payload_group', group)):
        if case[key].ndim != 0 or str(case[key].item()) != expected:
            raise ValueError(f'{key}: expected {expected!r}, got {case[key]!r}')
    for key in ('exemplar_index', 'dt_s', 'selection_grade', 'episode_index', 'frame_index', 'ego_index', 'payload_kg'):
        if case[key].ndim != 0:
            raise ValueError(f'{key}: expected scalar')
    index = case['exemplar_index'].item()
    if not isinstance(index, int):
        raise ValueError('exemplar_index: expected integer')
    nominal = case['nominal_states']
    if nominal.ndim != 3 or nominal.shape[1] < 2 or nominal.shape[2] < 4:
        raise ValueError('nominal_states: expected [vehicles, time>=2, state>=4]')
    if not 0 <= index < nominal.shape[0]:
        raise ValueError(f'exemplar_index: {index} outside vehicle range')
    if case['projected_states'].shape != nominal.shape:
        raise ValueError('projected_states: shape differs from nominal_states')
    for key in ('nominal_ltr', 'projected_ltr'):
        if case[key].shape != nominal.shape[:2]:
            raise ValueError(f'{key}: expected shape {nominal.shape[:2]}')
    bounds_shape = (nominal.shape[0], nominal.shape[1]-1, 4)
    for key in ('nominal_stability_bounds', 'projected_stability_bounds'):
        if case[key].shape != bounds_shape:
            raise ValueError(f'{key}: expected shape {bounds_shape}')
    dt = float(case['dt_s'])
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('dt_s: expected positive finite timestep')


def load_cases(input_dir):
    """Load only the 12 required archives, preserving their chosen exemplars."""
    cases = {}
    for group in GROUPS:
        for metric in METRICS:
            path = Path(input_dir) / f'projection_ablation_stability_{group}_{metric}_data.npz'
            if not path.is_file():
                raise FileNotFoundError(f'Missing stability figure data: {path}')
            try:
                with np.load(path, allow_pickle=False) as archive:
                    missing = sorted(set(REQUIRED_FIELDS) - set(archive.files))
                    if missing:
                        raise ValueError(f'missing fields: {", ".join(missing)}')
                    case = {key: archive[key].copy() for key in REQUIRED_FIELDS}
                _validate_case(case, group, metric)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                raise ValueError(f'{path}: {exc}') from exc
            cases[group, metric] = case
    return cases


def extract_series(case, metric):
    """Same absolute stability quantities and future-step alignment as evaluation."""
    index = int(case['exemplar_index'])
    series = []
    for prefix in ('nominal', 'projected'):
        state = case[f'{prefix}_states'][index]
        if metric == 'yaw':
            values = np.abs(state[1:, 2])
        elif metric == 'beta':
            values = np.abs(np.arctan2(state[1:, 1], state[1:, 0]))
        elif metric == 'roll':
            values = np.abs(state[1:, 3])
        elif metric == 'ltr':
            values = np.abs(case[f'{prefix}_ltr'][index, 1:])
        else:
            raise ValueError(f'Unknown metric: {metric}')
        series.append(values)
    column = METRICS.index(metric)
    limits = [case[f'{prefix}_stability_bounds'][index, :, column]
              for prefix in ('nominal', 'projected')]
    times = np.arange(1, len(series[0])+1) * float(case['dt_s'])
    return times, *series, *limits


def _load_label(ax, case, group):
    if SHOW_LOAD_LABEL:
        from matplotlib.colors import to_rgba
        ax.text(*LOAD_LABEL_POSITION,
                f'{GROUP_LABELS[group]} ({float(case["payload_kg"]):g} kg)',
                transform=ax.transAxes, ha='left', va='top',
                fontsize=FONT_SIZES['load_label'] * FONT_SCALE, zorder=10,
                bbox=dict(boxstyle=f'square,pad={LOAD_LABEL_PAD}',
                          facecolor=to_rgba(LOAD_LABEL_COLORS[group], LOAD_LABEL_ALPHA),
                          edgecolor=LOAD_LABEL_EDGE_COLOR, linewidth=LOAD_LABEL_LINEWIDTH))


def build_figure(cases):
    """Build independent Matplotlib artists; caller owns and closes the figure."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    settings = {
        'font.family': FONT_FAMILY, 'font.size': FONT_SIZES['base'] * FONT_SCALE,
        'axes.labelsize': FONT_SIZES['axis_label'] * FONT_SCALE,
        'axes.titlesize': FONT_SIZES['title'] * FONT_SCALE,
        'xtick.labelsize': FONT_SIZES['tick'] * FONT_SCALE,
        'ytick.labelsize': FONT_SIZES['tick'] * FONT_SCALE,
        'legend.fontsize': FONT_SIZES['legend'] * FONT_SCALE,
    }
    with matplotlib.rc_context(settings):
        fig, axes = plt.subplots(3, 4, figsize=FIGURE_SIZE, squeeze=False)
        for row, group in enumerate(GROUPS):
            for column, metric in enumerate(METRICS):
                case = cases[group, metric]
                times, base, post, limit_base, limit_post = extract_series(case, metric)
                ax = axes[row, column]
                tracks = [('baseline', base, 'Baseline'), ('jtp', post, 'JTP'),
                          ('baseline_limit', limit_base, 'Baseline limit')]
                if not np.allclose(limit_base, limit_post, rtol=1e-5, atol=1e-8):
                    tracks.append(('jtp_limit', limit_post, 'JTP limit'))
                for key, values, label in tracks:
                    ax.plot(times, values, color=COLORS[key], linestyle=LINE_STYLES[key],
                            linewidth=LINE_WIDTHS[key], label=label)
                for key, values, limit in (('baseline', base, limit_base), ('jtp', post, limit_post)):
                    ax.fill_between(times, limit, values, where=values > limit,
                                    color=COLORS[key], alpha=SHADE_ALPHA[key], interpolate=True)
                ax.set_title(LABELS[metric][0] if row == 0 else '', pad=TITLE_PAD)
                _load_label(ax, case, group)
                # Row-major panel numbers (a)-(l), below each subplot.
                panel_label = f'({chr(ord("a") + row * len(METRICS) + column)})'
                xlabel = f'Time (s)\n{panel_label}' if row == len(GROUPS)-1 else panel_label
                ax.set_xlabel(xlabel, labelpad=AXIS_LABEL_PAD)
                ax.set_ylabel(LABELS[metric][1], labelpad=AXIS_LABEL_PAD)
                ax.grid(alpha=GRID_ALPHA, linewidth=LINE_WIDTHS['grid'])
                for spine in ax.spines.values():
                    spine.set_linewidth(LINE_WIDTHS['spine'])
                if X_LIMITS[metric] is not None:
                    ax.set_xlim(X_LIMITS[metric])
                if Y_LIMITS[metric] is not None:
                    ax.set_ylim(Y_LIMITS[metric])
                # Per-panel limits take precedence over column defaults.
                panel_limits = PANEL_LIMITS.get((row + 1, column + 1), {})
                if panel_limits.get('xlim') is not None:
                    ax.set_xlim(panel_limits['xlim'])
                if panel_limits.get('ylim') is not None:
                    ax.set_ylim(panel_limits['ylim'])
        handles = {}
        for ax in axes.flat:
            artists, labels = ax.get_legend_handles_labels()
            handles.update(zip(labels, artists))
        fig.legend(handles.values(), handles.keys(), loc=LEGEND_LOCATION,
                   bbox_to_anchor=LEGEND_POSITION, ncol=LEGEND_COLUMNS,
                   borderaxespad=LEGEND_BORDER_PAD, frameon=False)
        fig.tight_layout(rect=LAYOUT_RECT)
        spacing = {}
        if SUBPLOT_WSPACE is not None:
            spacing['wspace'] = SUBPLOT_WSPACE
        if SUBPLOT_HSPACE is not None:
            spacing['hspace'] = SUBPLOT_HSPACE
        if spacing:
            fig.subplots_adjust(**spacing)
    return fig, axes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', required=True, help='Directory containing the 12 stability NPZ files')
    parser.add_argument('--output-stem', help='Output prefix; defaults to INPUT/projection_ablation_stability_replot')
    args = parser.parse_args(argv)
    input_dir = resolve_path(args.input_dir)
    stem = resolve_path(args.output_stem) if args.output_stem else input_dir / 'projection_ablation_stability_replot'
    if stem.suffix.lower() in ('.pdf', '.png'):
        stem = stem.with_suffix('')
    try:
        cases = load_cases(input_dir)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    fig, _ = build_figure(cases)
    import matplotlib.pyplot as plt
    try:
        stem.parent.mkdir(parents=True, exist_ok=True)
        for ext in ('pdf', 'png'):
            path = Path(str(stem) + '.' + ext)
            fig.savefig(path, bbox_inches='tight', dpi=PNG_DPI)
            print(f'[REPLOT] {path}')
    finally:
        plt.close(fig)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
