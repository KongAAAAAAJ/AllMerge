"""Local IEEE styling, distribution rendering and export audits."""
from __future__ import annotations

import functools
import json
import textwrap
import warnings
from pathlib import Path

import matplotlib
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
from PIL import Image

COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
MARKERS = ("o", "s", "^", "D")
STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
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


def draw_group(ax, values, position, index, *, group, discrete=False, points=True):
    clean, omitted = finite(values)
    color, marker = COLORS[index % 4], MARKERS[index % 4]
    if not hasattr(ax.figure, "_paper_groups"):
        ax.figure._paper_groups = []
    ax.figure._paper_groups.append({
        "group": group, "panel": ax.get_title(), "n": len(clean), "omitted": omitted,
        "p95": float(np.percentile(clean, 95)) if len(clean) else None,
    })
    if len(clean):
        if len(clean) >= 10 and not discrete:
            ax.boxplot([clean], positions=[position], widths=0.26, whis=1.5,
                       patch_artist=True, showfliers=not points,
                       boxprops={"facecolor": color, "alpha": 0.25, "edgecolor": color},
                       medianprops={"color": "black", "linewidth": 1.0},
                       whiskerprops={"color": color}, capprops={"color": color},
                       flierprops={"marker": marker, "markersize": 2, "markeredgecolor": color})
        else:
            ax.plot([position - 0.12, position + 0.12], [np.median(clean)] * 2,
                    color="black", linewidth=1.2, zorder=4)
        if points or len(clean) < 10:
            jitter = np.random.default_rng(0).uniform(-0.09, 0.09, len(clean))
            ax.scatter(position + jitter, clean, s=9, marker=marker, edgecolors=color,
                       facecolors="none", linewidths=0.5, alpha=0.7, zorder=3)
    ax.text(position, 1.02, f"n={len(clean)}", ha="center", va="bottom",
            transform=ax.get_xaxis_transform(), fontsize=8)
    return clean


def finish_axis(ax, ylabel, title):
    ax.set_ylabel(ylabel)
    ax.set_title(textwrap.fill(title, 36), pad=25)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.18, linewidth=0.5)
    ax.set_axisbelow(True)


def method_legend(fig, methods, labels):
    if fig.legends:
        return
    handles = [Line2D([], [], marker=MARKERS[i % 4], color=COLORS[i % 4],
                      linestyle="none", markerfacecolor="none",
                      label=textwrap.fill(labels[m], 36)) for i, m in enumerate(methods)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1),
               ncol=min(2, len(methods)), frameon=False)


def save_figure(fig, output_dir, stem, *, tight_layout=True):
    import matplotlib.pyplot as plt
    output_dir = Path(output_dir)
    if tight_layout:
        fig.tight_layout(rect=(0, 0, 1, 0.88 if fig.legends else 1), pad=0.8,
                         h_pad=0.8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.canvas.draw()
    renderer, canvas = fig.canvas.get_renderer(), fig.bbox
    issues = [str(item.message) for item in caught]
    # Matplotlib keeps Text artists for locator ticks outside the view limits;
    # those artists are not drawn and must not count as clipped text.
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
    for upper in fig.axes:
        for lower in fig.axes:
            if upper is lower or upper.get_position().y0 <= lower.get_position().y0:
                continue
            if upper.xaxis.label.get_text() and lower.title.get_text():
                if upper.xaxis.label.get_window_extent(renderer).overlaps(lower.title.get_window_extent(renderer)):
                    issues.append("Panel title overlaps another panel's axis label")
    fig.savefig(output_dir / f"{stem}.png", dpi=600)
    with Image.open(output_dir / f"{stem}.png") as source:
        source.convert("L").save(output_dir / f"{stem}_grayscale.png", dpi=(600, 600))
    report = {
        "size_inches": fig.get_size_inches().tolist(), "dpi": 600,
        "issues": sorted(set(issues)), "groups": getattr(fig, "_paper_groups", []),
        "visual_review": "Required: inspect color and grayscale; automated checks are not visual approval.",
    }
    (output_dir / f"{stem}.qa.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if issues:
        plt.close(fig)
        raise ValueError(f"Figure {stem} failed layout audit; inspect its PNG and .qa.json: {issues}")
    for extension in ("pdf", "svg"):
        fig.savefig(output_dir / f"{stem}.{extension}")
    plt.close(fig)

