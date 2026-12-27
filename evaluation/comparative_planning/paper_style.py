"""Local IEEE styling, distribution rendering and export audits."""
from __future__ import annotations

import functools
import json
import warnings
from pathlib import Path

import matplotlib
from matplotlib.patches import Patch
from matplotlib.text import Text
import numpy as np

COLORS = ("#0072BD", "#D95319", "#EDB120", "#49A56B")
MARKERS = ("o", "s", "^", "D")
STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 16, "axes.labelsize": 16, "axes.titlesize": 16,
    "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 15,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": True, "axes.spines.right": True,
}


def paper_style(function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        with matplotlib.rc_context(STYLE):
            return function(*args, **kwargs)
    return wrapped


def finite(values):
    values = list(values)
    clean = np.asarray([float(v) for v in values if v is not None and np.isfinite(float(v))])
    return clean, len(values) - len(clean)


def draw_group(ax, values, position, index, *, group, discrete=False, points=True, max_points=None,
               mean_only=False):
    clean, omitted = finite(values)
    shown = clean
    if max_points is not None and clean.size > max_points:
        shown = np.random.default_rng(42).choice(clean, max_points, replace=False)
    color = COLORS[index % 4]
    if not hasattr(ax.figure, "_paper_groups"):
        ax.figure._paper_groups = []
    ax.figure._paper_groups.append({
        "group": group, "panel": ax.get_title(), "n": len(clean), "omitted": omitted,
        "plotted_points": len(shown),
        ("mean" if mean_only else "p95"): (
            float(np.mean(clean) if mean_only else np.percentile(clean, 95)) if len(clean) else None
        ),
    })
    if clean.size:
        ax.boxplot([clean], positions=[position], widths=.17, whis=1.5,
                   patch_artist=True, showfliers=False, manage_ticks=False,
                   showmeans=True, meanline=True,
                   boxprops=dict(facecolor=color, alpha=.6, edgecolor="black"),
                   medianprops=dict(color="#C00000", linewidth=1.5, zorder=5),
                   meanprops=dict(color="#009000", linestyle="-", linewidth=1.4, zorder=4))
        if shown is not clean:
            # Keep the same y limits even when the sample omits the extremes.
            ax.update_datalim([(position, clean.min()), (position, clean.max())])
        jitter = np.random.default_rng(0).normal(0, .033, shown.size).clip(-.085, .085)
        density = min(1., np.sqrt(100 / clean.size))
        ax.scatter(position + jitter, shown, s=max(3., 8*density), color=color,
                   linewidths=0, alpha=max(.24, .5*density), zorder=3)
    return clean


def finish_axis(ax, ylabel, title):
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.locator_params(axis="y", nbins=4)
    ax.grid(axis="y", color=".9", linewidth=.6)
    ax.set_axisbelow(True)


def method_legend(fig, methods, labels):
    if fig.legends:
        return
    handles = [Patch(facecolor=COLORS[i % 4], edgecolor="black",
                     alpha=.6, label=labels[m]) for i, m in enumerate(methods)]
    fig.legend(handles=handles, loc="lower center", ncol=len(methods) if fig.get_figwidth() > 6 else 2,
               columnspacing=.85, handletextpad=.4, fontsize=12, frameon=False)


def save_figure(fig, output_dir, stem, *, tight_layout=True):
    import matplotlib.pyplot as plt
    output_dir = Path(output_dir)
    if tight_layout:
        fig.tight_layout(rect=(0, 0, 1, 0.90 if fig.legends else 1), pad=0.9,
                         h_pad=0.9, w_pad=0.9)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.canvas.draw()
    renderer, canvas = fig.canvas.get_renderer(), fig.bbox
    issues = [str(item.message) for item in caught]
    hidden_ticks = set()
    for ax in fig.axes:
        for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not min(limits) <= tick.get_loc() <= max(limits):
                    hidden_ticks.update((tick.label1, tick.label2))
    for artist in fig.findobj(Text):
        if artist in hidden_ticks or not artist.get_visible() or not artist.get_text():
            continue
        box = artist.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > canvas.x1 + 1 or box.y1 > canvas.y1 + 1:
            issues.append("Text outside canvas: " + artist.get_text())
    for ax in fig.axes:
        for labels in (ax.get_xticklabels(), ax.get_yticklabels()):
            boxes = [t.get_window_extent(renderer) for t in labels if t.get_visible() and t.get_text()]
            if any(a.overlaps(b) for a, b in zip(boxes, boxes[1:])):
                issues.append("Overlapping tick labels")
    report = {
        "size_inches": fig.get_size_inches().tolist(), "dpi": 600,
        "issues": sorted(set(issues)), "groups": getattr(fig, "_paper_groups", []),
        "visual_review": "PDF-only export. Automated checks verify layout, but manual inspection is still required.",
    }
    (output_dir / f"{stem}.qa.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if issues:
        plt.close(fig)
        raise ValueError(f"Figure {stem} failed layout audit; inspect the PDF and .qa.json: {issues}")
    fig.savefig(output_dir / f"{stem}.pdf")
    plt.close(fig)

