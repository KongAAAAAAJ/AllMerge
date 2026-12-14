"""Generate manuscript-aligned tables and figures from saved TruckSim episodes."""
from __future__ import annotations

import csv
import textwrap
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from .paper_style import (paper_style, save_figure as _save_figure, draw_group,
                          finish_axis, method_legend, COLORS)


SCENARIO_LABELS = {
    "straight": "Straight lane change",
    "curved": "Curved lane change",
    "merge_in": "On-ramp merge-in",
    "merge_out": "Off-ramp merge-out",
}


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _latex(text):
    escapes = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#",
               "$": r"\$", "{": r"\{", "}": r"\}"}
    return "".join(escapes.get(c, c) for c in str(text))


def _cell(value, digits=2):
    return "--" if value is None else f"{float(value):.{digits}f}"


def fuel_coverage_warnings(summary, method_labels):
    messages = []
    scenarios = summary["scenarios"]
    for method in summary["methods"]:
        scene_metrics = summary["scenario_metrics"][method]
        groups = {}
        for metric, label in (("total_fuel_l", "Total Fuel"),
                              ("per_truck_fc_l_per_100km", "Per-truck FC")):
            missing = tuple(s for s in scenarios if scene_metrics[s][metric] is None
                            or not np.isfinite(scene_metrics[s][metric]))
            if missing:
                groups.setdefault(missing, []).append(label)
        for missing, labels in groups.items():
            excluded = "; ".join(
                s + (" (no common successful episodes)" if scene_metrics[s]["paired_fuel_episodes"] == 0
                     else " (no valid metric values)") for s in missing
            )
            available = len(scenarios) - len(missing)
            messages.append(
                f"Warning: {summary['primary_physical_case']}, {method_labels[method]}, "
                f"{' and '.join(labels)}: averaging {available}/{len(scenarios)} available scenarios; "
                f"excluded: {excluded}." + (" No available fuel mean." if available == 0 else "")
            )
    return messages


def write_paper_table(summary, method_labels, output_dir):
    lines = [
        r"\begin{table*}[!t]", r"\centering",
        r"\caption{Comprehensive Closed-loop Performance Comparison of Platoon Motion Planning Methods}",
        r"\label{tab:planning_comparison}", r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.3}", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccc@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{\textbf{Navigation Goal Execution}} & \multicolumn{3}{c}{\textbf{Safety and Stability}} & \multicolumn{2}{c}{\textbf{Fuel Economy}} & \textbf{Efficiency} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){9-9}",
        r"\textbf{Method} & \shortstack{\textbf{NGCR}\\(\%)$\uparrow$} & \shortstack{\textbf{PGCT}\\(s)$\downarrow$} & \shortstack{\textbf{CER}\\(\%)$\downarrow$} & \shortstack{\textbf{RDR}\\(\%)$\downarrow$} & \shortstack{\textbf{CSVR}\\(\%)$\downarrow$} & \shortstack{\textbf{Total Fuel}\\(L)$\downarrow$} & \shortstack{\textbf{Per-truck FC}\\(L/100\,km)$\downarrow$} & \shortstack{\textbf{P95 Latency}\\(ms)$\downarrow$} \\",
        r"\midrule",
    ]
    for method in summary["methods"]:
        row = summary["overall"][method]
        values = [
            row["ngcr_pct"], row["pgct_s"], row["cer_pct"], row["rdr_pct"],
            row["csvr_pct"], row["total_fuel_l"],
            row["per_truck_fc_l_per_100km"], row["p95_latency_ms"],
        ]
        lines.append(_latex(method_labels[method]) + " & " + " & ".join(_cell(value) for value in values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\par\smallskip",
        r"\begin{minipage}{\textwidth}\scriptsize",
        "Primary physical case: " + _latex(summary["primary_physical_case"]) + ". "
        "NGCR: navigation goal completion rate; PGCT: platoon goal completion time; "
        "CER: collision event rate; RDR: road departure rate; CSVR: chassis stability violation rate; "
        "FC: fuel consumption. Metrics are equal-weight scenario macro averages. "
        "PGCT uses successful episodes; fuel uses tasks completed by all methods and averages available scenarios equally. "
        "P95 latency is the macro average of scenario P95 pure-planner compute times, excluding IPC, feature construction and control execution. "
        r"$\uparrow$/$\downarrow$: higher/lower is better. --: unavailable.",
        *[_latex(message) for message in fuel_coverage_warnings(summary, method_labels)],
        r"\end{minipage}", r"\end{table*}"])
    Path(output_dir, "planning_comparison_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _payload_label(physical_case):
    return physical_case.split("_")[0]


def _short_method_label(label):
    short = {
        "TRACE (K2-Fuel)": "TRACE-F",
        "TRACE (K2+VT-CPFM)": "TRACE-VT",
        "Apollo EM Planner": "Apollo",
        "TransFuser-AR": "TransFuser",
    }
    return short.get(label, label)


def _grouped_boxplot_by_payload(ax, records, cases, methods, method_labels,
                                key, ylabel, *, title, predicate=None):
    ax.set_title(title)
    for ci, case in enumerate(cases):
        for mi, method in enumerate(methods):
            values = [row.get(key) for row in records
                      if row["physical_case"] == case and row["method"] == method
                      and (predicate(row) if predicate else True)]
            position = ci + (mi - (len(methods) - 1) / 2) * 0.36
            draw_group(ax, values, position, mi, group=f"{case}/{method}/{key}",
                       discrete=key == "safety_event_count")
    ax.set_xticks(range(len(cases)), [_payload_label(c) for c in cases])
    ax.set_xlim(-0.6, len(cases) - 0.4)
    ax.set_xlabel("Payload case")
    if not any(g["n"] for g in ax.figure._paper_groups if g["panel"] == title):
        ax.text(0.5, 0.5, "No available finite observations", ha="center",
                va="center", transform=ax.transAxes)
    finish_axis(ax, ylabel, title)
    if key == "safety_event_count":
        ax.set_ylim(0, 3.3)
        ax.set_yticks([0, 1, 2, 3])
    method_legend(ax.figure, methods, method_labels)


def _boxplot_by_method(ax, data_map, method_labels, ylabel, *, title):
    ax.set_title(title)
    for i, (method, values) in enumerate(data_map.items()):
        draw_group(ax, values, i, i, group=method)
    ax.set_xticks(range(len(data_map)),
                  [textwrap.fill(_short_method_label(method_labels[m]), 14) for m in data_map])
    ax.tick_params(axis="x", labelsize=7, pad=2)
    for label in ax.get_xticklabels():
        label.set_rotation(18)
        label.set_ha("right")
    finish_axis(ax, ylabel, title)


@paper_style
def plot_fuel_distribution(summary, method_labels, output_dir):
    methods = summary["methods"]
    cases = summary["payload_cases"]
    records = summary["fuel_distribution"]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.8))
    if not records:
        for ax, title in zip(axes, ("(a) Total platoon fuel", "(b) Mean per-truck fuel consumption")):
            ax.text(0.5, 0.5, "No common successful episodes", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_title(title)
        _save_figure(fig, output_dir, "fuel_economy_distribution")
        return
    metrics = [
        ("total_fuel_l", "Total platoon fuel (L)", "(a) Total platoon fuel"),
        ("per_truck_fc_l_per_100km", "Per-truck fuel (L/100 km)", "(b) Mean per-truck fuel consumption"),
    ]
    for ax, (key, ylabel, title) in zip(axes, metrics):
        _grouped_boxplot_by_payload(ax, records, cases, methods, method_labels,
                                    key, ylabel, title=title)
    _save_figure(fig, output_dir, "fuel_economy_distribution")


@paper_style
def plot_chassis_stability_distribution(summary, method_labels, output_dir):
    methods = summary["methods"]
    cases = summary["payload_cases"]
    records = summary["stability_distribution"]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.8))
    metrics = [
        ("max_abs_ltr", "Maximum |LTR|", "(a) Lateral load transfer ratio"),
        ("max_abs_roll_deg", "Maximum |roll angle| (deg)", "(b) Roll angle"),
    ]
    for ax, (key, ylabel, title) in zip(axes, metrics):
        _grouped_boxplot_by_payload(ax, records, cases, methods, method_labels,
                                    key, ylabel, title=title)
    _save_figure(fig, output_dir, "chassis_stability_distribution")


@paper_style
def plot_safety_distribution(summary, method_labels, output_dir):
    methods = summary["methods"]
    cases = summary["payload_cases"]
    records = summary["safety_distribution"]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.8))
    _grouped_boxplot_by_payload(
        axes[0], records, cases, methods, method_labels,
        "min_clearance_m", "Minimum clearance (m)",
        title="(a) Clearance-based safety margin",
    )
    _grouped_boxplot_by_payload(
        axes[1], records, cases, methods, method_labels,
        "safety_event_count", "Safety events per episode",
        title="(b) Safety events",
    )
    _save_figure(fig, output_dir, "safety_distribution")


@paper_style
def plot_efficiency_distribution(summary, method_labels, output_dir):
    methods = summary["methods"]
    cases = summary["payload_cases"]
    records = summary["efficiency_distribution"]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.8))
    _grouped_boxplot_by_payload(
        axes[0], records, cases, methods, method_labels,
        "mean_speed_mps", "Episode-mean executed speed (m/s)",
        title="(a) Executed speed efficiency",
    )
    _grouped_boxplot_by_payload(
        axes[1], records, cases, methods, method_labels,
        "goal_completion_time_s", "Platoon goal completion time (s)",
        title="(b) Successful completion time",
        predicate=lambda row: bool(row.get("success")),
    )
    _save_figure(fig, output_dir, "efficiency_distribution")


@paper_style
def plot_ride_comfort_distribution(summary, method_labels, output_dir):
    methods = summary["methods"]
    cases = summary["payload_cases"]
    records = summary["comfort_distribution"]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.8))
    _grouped_boxplot_by_payload(
        axes[0], records, cases, methods, method_labels,
        "rms_longitudinal_jerk_mps3", "RMS longitudinal jerk (m/s$^3$)",
        title="(a) Longitudinal ride comfort",
    )
    _grouped_boxplot_by_payload(
        axes[1], records, cases, methods, method_labels,
        "rms_lateral_jerk_mps3", "RMS lateral jerk (m/s$^3$)",
        title="(b) Lateral ride comfort",
    )
    _save_figure(fig, output_dir, "ride_comfort_distribution")


@paper_style
def plot_expert_trajectory_deviation_distribution(summary, method_labels, output_dir):
    data = summary.get("expert_deviation_distribution", {})
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.8))
    if not data.get("available"):
        note = data.get("note", "No expert-deviation source was provided.")
        for ax, title in zip(axes, ("(a) ADE to expert trajectory", "(b) FDE to expert trajectory")):
            ax.text(0.5, 0.5, textwrap.fill(note, 38), ha="center", va="center", wrap=True,
                    transform=ax.transAxes)
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
        _save_figure(fig, output_dir, "expert_trajectory_deviation_distribution")
        return

    methods = summary["methods"]
    records = data["records"]
    ade_map = {
        method: [row.get("ade_m") for row in records if row["method"] == method]
        for method in methods
    }
    fde_map = {
        method: [row.get("fde_m") for row in records if row["method"] == method]
        for method in methods
    }
    _boxplot_by_method(
        axes[0], ade_map, method_labels, "ADE to expert (m)",
        title="(a) Selected trajectory ADE",
    )
    _boxplot_by_method(
        axes[1], fde_map, method_labels, "FDE to expert (m)",
        title="(b) Selected trajectory FDE",
    )
    _save_figure(fig, output_dir, "expert_trajectory_deviation_distribution")


@paper_style
def plot_planning_latency_distribution(summary, method_labels, output_dir):
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    ax.set_title("Planning latency")
    for i, method in enumerate(summary["methods"]):
        values = draw_group(ax, summary["latency_distribution"][method], i, i,
                            group=method, points=False)
        if len(values):
            p95 = float(np.percentile(values, 95))
            ax.plot([i - 0.22, i + 0.22], [p95, p95], color=COLORS[i % 4], linestyle="--")
            ax.annotate(f"P95 {p95:.1f}", (i, p95), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(range(len(summary["methods"])),
                  [_short_method_label(method_labels[m]) for m in summary["methods"]])
    ax.tick_params(axis="x", labelsize=7, pad=2)
    ax.set_xlim(-0.6, len(summary["methods"]) - 0.4)
    finish_axis(ax, "Pure planner compute time (ms)", "Planning latency")
    ax.set_ylim(0, max(ax.get_ylim()[1] * 1.2, 1))
    _save_figure(fig, output_dir, "planning_latency_distribution")


def select_representative_scenarios(summary, candidates):
    scenes = summary["scenario_metrics"]["trace_k2_fuel"]
    order = ("straight", "curved", "merge_in", "merge_out")
    return sorted(candidates, key=lambda s: (
        -scenes[s]["ngcr_pct"], scenes[s]["cer_pct"], scenes[s]["rdr_pct"],
        scenes[s]["csvr_pct"], order.index(s),
    ))[:3]


@paper_style
def plot_planning_comparison(summary, method_labels, representative_scenarios,
                             figure_seed, output_dir, *, episode_root=None):
    from matplotlib.patches import Patch
    groups = (("trace_k2_fuel", "trace_k2_vt_cpfm", "trace"),
              ("apollo_em", "transfuser_ar", "baselines"))
    root = Path(episode_root) if episode_root is not None else Path(output_dir).parents[1]
    for left, right, suffix in groups:
        methods = [m for m in (left, right) if m in summary["methods"]]
        if not methods:
            continue
        panels = []
        for scenario in representative_scenarios:
            row_panels = []
            for method in methods:
                episode_path = root / "episodes" / method / summary["primary_physical_case"] / scenario / f"seed_{figure_seed:03d}.json"
                episode = json.loads(episode_path.read_text(encoding="utf-8"))
                row_panels.append((episode, plt.imread(episode_path.with_suffix(".png"))))
            panels.append(row_panels)
        heights = [3.3 * max(image.shape[0] / image.shape[1] for _, image in row) + 0.4
                   for row in panels]
        fig, axes = plt.subplots(len(representative_scenarios), 2, squeeze=False,
                                 figsize=(7.16, sum(heights) + 0.6),
                                 gridspec_kw={"height_ratios": heights})
        for row, scenario in enumerate(representative_scenarios):
            for col, method in enumerate(methods):
                ax = axes[row, col]
                episode, image = panels[row][col]
                ax.imshow(image, interpolation="none")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_axis_off()
                status = ("Success" if episode["success"] else
                          "Collision" if episode["collision"] else
                          "Road departure" if episode["road_departure"] else "Timeout")
                label = method_labels[method] + (" (Ours)" if method == "trace_k2_fuel" else "")
                ax.set_title(f"({chr(97 + 2 * row + col)}) {label}\n"
                             f"{SCENARIO_LABELS[scenario]} | t={episode['evaluation_duration_s']:.1f} s | {status}",
                             fontsize=8)
            for col in range(len(methods), 2):
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])
                axes[row, col].set_axis_off()
        fig.legend(handles=[Patch(color="#0072B2", label="Ego"),
                            Patch(color="#D55E00", label="Platoon"),
                            Patch(color="0.57", label="Traffic"),
                            Line2D([], [], color="#0072B2", linewidth=3, alpha=.5, label="Ego plan")],
                   loc="upper center", ncol=4, frameon=False, fontsize=8)
        _save_figure(fig, output_dir, "planning_comparison_" + suffix)


def generate_paper_outputs(summary, method_labels, representative_scenarios,
                           figure_seed, output_dir, *, episode_root=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    write_paper_table(summary, method_labels, output_dir)
    plot_planning_comparison(summary, method_labels, representative_scenarios,
                             figure_seed, figures_dir, episode_root=episode_root)
    plot_fuel_distribution(summary, method_labels, figures_dir)
    plot_chassis_stability_distribution(summary, method_labels, figures_dir)
    plot_safety_distribution(summary, method_labels, figures_dir)
    plot_efficiency_distribution(summary, method_labels, figures_dir)
    plot_ride_comfort_distribution(summary, method_labels, figures_dir)
    plot_expert_trajectory_deviation_distribution(summary, method_labels, figures_dir)
    plot_planning_latency_distribution(summary, method_labels, figures_dir)
    write_figure_notes(summary, output_dir)


def write_figure_notes(summary, output_dir):
    """Document the actual sampling units and collect per-figure audit evidence."""
    output_dir = Path(output_dir)
    notes = [
        "# Figure captions and statistical definitions", "",
        "Box plots show medians, the 25th–75th percentiles, and whiskers extending to the most extreme observations within 1.5 IQR. Open symbols show individual observations; n denotes finite observations. Groups with n < 10 show observations and the median only. No significance tests are implied.",
        "Payload cases are categorical model identifiers, not interpolated payload masses. Methods have fixed colors and distinct markers. Deterministic jitter affects horizontal placement only. Nonfinite or missing values are omitted from plots and counted in the audit; saved statistics are unchanged.",
        "## planning_comparison_trace / planning_comparison_baselines",
        "Native highway render snapshots at each method's final executed state, using the same seed and primary physical case. Rows are the top three candidate scenarios ranked by K2-Fuel's own success rate, then lower collision, road-departure and stability-violation rates; registered scenario order breaks ties. These are selected qualitative cases, not an unbiased summary of all scenarios. Columns identify methods; final times may differ and are labeled individually. Blue identifies Ego, orange the remaining platoon, gray background traffic, and red with a Collision label identifies crashes. Translucent vehicle silhouettes show history at 0.2-s intervals; only Ego's remaining current plan is drawn, fading toward its future endpoint. Scale bars are in meters. Scene content is raster; labels remain vector in PDF/SVG.",
        "## fuel_economy_distribution",
        "Total platoon fuel and mean per-truck fuel consumption, using only paired tasks completed successfully by every method; scenarios are pooled within each payload case. n counts episodes per method.",
        "## chassis_stability_distribution",
        "Episode maxima of absolute LTR and absolute roll angle, using all episodes and pooling scenarios within payload cases.",
        "## safety_distribution",
        "Minimum vehicle clearance and number of triggered event categories per episode (collision, road departure, stability violation; 0–3). Event counts use individual observations and medians, without box plots. All episodes are included.",
        "## efficiency_distribution",
        "Mean executed speed uses all episodes; goal completion time uses successful episodes only. Scenarios are pooled within payload cases.",
        "## ride_comfort_distribution",
        "Episode RMS longitudinal and lateral jerk, using all episodes and pooling scenarios within payload cases.",
        "## expert_trajectory_deviation_distribution",
        "ADE and FDE use the saved paired open-loop expert-deviation records, not closed-loop executed paths. n counts saved open-loop records. A no-data panel is produced when this source is unavailable.",
        "Expert source: " + summary.get("expert_deviation_distribution", {}).get("note", "Not supplied."),
        "## planning_latency_distribution",
        "Distribution of post-warmup pure-planner compute times, excluding IPC, feature construction and control execution, at the primary physical case. n counts calls, not independent episodes. Dashed marks show pooled-call P95; the table averages scenario P95 values equally. These times are not directly comparable to the earlier full-call measurements.",
    ]
    (output_dir / "figure_captions.md").write_text("\n\n".join(notes) + "\n", encoding="utf-8")
    audits = {p.stem.removesuffix(".qa"): json.loads(p.read_text(encoding="utf-8"))
              for p in sorted((output_dir / "figures").glob("*.qa.json"))}
    (output_dir / "figure_quality_report.json").write_text(
        json.dumps({"figures": audits, "statistical_definitions": "figure_captions.md",
                    "completeness": "Rendering does not validate experiment completeness; runner pairing validation is unchanged."},
                   indent=2), encoding="utf-8")
