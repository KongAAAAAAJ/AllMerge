"""TRACE timing distributions from paired open-loop predictions."""
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import single_latency
from .metrics import OPEN_LOOP_PROTOCOL
from .paper_style import COLORS, paper_style
from .reporting import PAPER_GROUPS, write_csv

TRACE_METHODS = ('trace_k2_fuel', 'trace_k2_vt_cpfm')
MEAN_COLOR = '#008D0E'
MEDIAN_COLOR = '#B20101'
KEYS = 'sample_index episode_index expert_seed frame_index scenario physical_case reference_sha256 inference_seed'.split()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def _trace_timings(out, primary_case, scenarios):
    """Pool paired lead-vehicle observations just as in the main table."""
    timings = []
    for method in TRACE_METHODS:
        folder = out / method
        meta = read_json(folder / 'manifest.json')
        if meta.get('latency_protocol') is None:
            print(f'[TRACE LATENCY] Skipped: {method} lacks single-vehicle timing.')
            return None
        if (meta['method'] != method or meta['protocol'] != OPEN_LOOP_PROTOCOL
                or meta['latency_protocol'] != single_latency.PROTOCOL or meta.get('latency_batch_size') != 1):
            raise ValueError(f'Invalid TRACE timing protocol: {method}')
        samples = [r for r in rows(folder / 'samples.csv')
                   if r['physical_case'] == primary_case and r['scenario'] in scenarios]
        identities = [tuple(r[k] for k in KEYS) for r in samples]
        pairing = (meta['dataset_manifest_sha256'], meta['reference_sha256'], identities)
        if not timings:
            expected = pairing
        if pairing != expected or len(set(identities)) != len(identities):
            raise ValueError(f'Unpaired TRACE latency samples: {method}')
        timings.append([single_latency.validate(r, trace=True) for r in samples])
    if not timings[0]:
        print(f'[TRACE LATENCY] Skipped: no selected samples for {primary_case}.')
        return None
    return timings


def _scatter_sample(n):
    """Use the same paired frames and horizontal jitter in all five panels."""
    rng = np.random.default_rng(42)
    indices = rng.choice(n, size=min(n, 250), replace=False)
    return indices, rng.uniform(-.25, .25, size=len(indices))


def _latency_violin(ax, x, values, color, indices, jitter):
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    if np.ptp(values) == 0:
        ax.hlines(median, x-.36, x+.36, color=color, alpha=.6, linewidth=5)
    else:
        # Robust Silverman bandwidth keeps a few very slow calls from blurring the mode.
        std = values.std(ddof=1)
        scale = min(std, (q3-q1)/1.349) if q3 > q1 else std
        violin = ax.violinplot(values, positions=[x], widths=.78, showextrema=False,
                               points=2048, bw_method=.9 * (scale/std) * len(values)**(-.2))
        body = violin['bodies'][0]
        body.set_facecolor(color)
        body.set_edgecolor('black')
        body.set_linewidth(.8)
        body.set_alpha(.6)

    ax.scatter(x+jitter, values[indices], s=7, color=color, alpha=.45, linewidths=0, zorder=2)

    # Split nearly coincident lines horizontally, preserving both measured heights.
    mean = values.mean()
    gap_pt = abs(mean-median) / np.ptp(ax.get_ylim()) * ax.get_window_extent().height * 72 / ax.figure.dpi
    inner = 0 if gap_pt < 2.5 else .23
    ax.plot([x-.23, x+inner], [median]*2, color=MEDIAN_COLOR, lw=2, solid_capstyle='butt', zorder=3)
    ax.plot([x-inner, x+.23], [mean]*2, color=MEAN_COLOR, lw=2, solid_capstyle='butt', zorder=3)


@paper_style
@plt.rc_context({'axes.linewidth': .8, 'axes.titlesize': 20, 'axes.labelsize': 19,
                 'xtick.labelsize': 18, 'ytick.labelsize': 18, 'legend.fontsize': 16})
def plot_trace_latency(out, primary_case, scenarios, labels):
    timings = _trace_timings(out, primary_case, scenarios)
    if timings is None:
        return
    means = [single_latency.summarize(group) for group in timings]
    indices, jitter = _scatter_sample(len(timings[0]))
    titles = {key: label for key, label, *_ in dict(PAPER_GROUPS)['Compute (OL)']}
    fig, axes = plt.subplots(1, len(single_latency.FIELDS), figsize=(14.5, 3.9))
    try:
        fig.subplots_adjust(left=.056, right=.99, bottom=.34, top=.86, wspace=.25)
        for i, (ax, field) in enumerate(zip(axes, single_latency.FIELDS)):
            groups = [np.array([r[field] for r in group]) for group in timings]
            # Zoom the axes only. KDE, quartiles and means include the entire tail.
            upper = 1.15 * max(max(np.percentile(v, 95), v.mean()) for v in groups) or 1.
            lower = min(v.min() for v in groups)
            ax.set_ylim(max(0, lower-.06*(upper-lower)), upper)
            for j, values in enumerate(groups):
                _latency_violin(ax, j, values, COLORS[j], indices, jitter)
            key = 'mean_' + field
            ax.set_title(titles[key], pad=7)
            ax.set_xlabel(f'({chr(97+i)})', fontsize=18)
            ax.set_xticks([0, 1], [f'{m[key]:.2f}' for m in means])
            ax.set_xlim(-.53, 1.53)
            ax.locator_params(axis='y', nbins=5)
            ax.set_axisbelow(True)
            ax.grid(axis='y', color='#B0B0B0', alpha=.3, linewidth=.8)
        axes[0].set_ylabel('Latency (ms)')
        handles = [Patch(facecolor=COLORS[i], edgecolor='black', alpha=.6, label=labels[m])
                   for i, m in enumerate(TRACE_METHODS)]
        handles.extend([
            Line2D([], [], color=MEAN_COLOR, linewidth=2, label='Mean (ms)'),
            Line2D([], [], color=MEDIAN_COLOR, linewidth=2, label='Median'),
        ])
        fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False,
                   columnspacing=1.2, handlelength=1.8, handletextpad=.5)
        folder = out / 'figures'
        folder.mkdir(exist_ok=True)
        for ext in ('pdf', 'png'):
            fig.savefig(folder / f'open_loop_trace_latency_violin.{ext}', dpi=600, facecolor='white')
        print(f'[TRACE LATENCY] {primary_case}, {len(timings[0])} paired samples -> {folder}')
    finally:
        plt.close(fig)
