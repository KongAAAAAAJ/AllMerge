"""Generate manuscript-aligned tables and figures from saved TruckSim episodes."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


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


def _cell(value, digits=2):
    return "--" if value is None else f"{float(value):.{digits}f}"


def write_paper_table(summary, method_labels, output_dir):
    lines = [
        r"\begin{table*}[!t]", r"\centering",
        r"\caption{Comprehensive Closed-loop Performance Comparison of Platoon Motion Planning Methods}",
        r"\label{tab:planning_comparison}", r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.3}", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccc@{}}",
        r"\hline",
        r"& \multicolumn{2}{c}{\textbf{Navigation Goal Execution}} & \multicolumn{3}{c}{\textbf{Safety and Stability}} & \multicolumn{2}{c}{\textbf{Fuel Economy}} & \textbf{Efficiency} \\",
        r"\cline{2-3}\cline{4-6}\cline{7-8}\cline{9-9}",
        r"\textbf{Method} & \shortstack{\textbf{NGCR}\\(\%)$\uparrow$} & \shortstack{\textbf{PGCT}\\(s)$\downarrow$} & \shortstack{\textbf{CER}\\(\%)$\downarrow$} & \shortstack{\textbf{RDR}\\(\%)$\downarrow$} & \shortstack{\textbf{CSVR}\\(\%)$\downarrow$} & \shortstack{\textbf{Total Fuel}\\(L)$\downarrow$} & \shortstack{\textbf{Per-truck FC}\\(L/100\,km)$\downarrow$} & \shortstack{\textbf{P95 Latency}\\(ms)$\downarrow$} \\",
        r"\hline",
    ]
    for method in summary["methods"]:
        row = summary["overall"][method]
        values = [
            row["ngcr_pct"], row["pgct_s"], row["cer_pct"], row["rdr_pct"],
            row["csvr_pct"], row["total_fuel_l"],
            row["per_truck_fc_l_per_100km"], row["p95_latency_ms"],
        ]
        lines.append(method_labels[method] + " & " + " & ".join(_cell(value) for value in values) + r" \\")
    lines.extend([r"\hline", r"\end{tabular*}", r"\end{table*}"])
    Path(output_dir, "planning_comparison_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _save_figure(fig, output_dir, stem):
    fig.tight_layout()
    fig.savefig(Path(output_dir, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(Path(output_dir, f"{stem}.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def _payload_label(physical_case):
    return physical_case.split("_")[0]


def _short_method_label(label):
    return label.removeprefix("TRACE (").removesuffix(")")


def _grouped_boxplot_by_payload(ax, records, cases, methods, method_labels,
                                key, ylabel, *, title, predicate=None):
    data, positions, labels = [], [], []
    position = 1.0
    for case in cases:
        for method in methods:
            values = [
                row[key] for row in records
                if row["physical_case"] == case and row["method"] == method
                and (predicate(row) if predicate is not None else True)
                and row.get(key) is not None
            ]
            if values:
                data.append(values)
                positions.append(position)
                labels.append(f"{_payload_label(case)}\n{_short_method_label(method_labels[method])}")
            position += 1.0
        position += 0.6
    if data:
        ax.boxplot(data, positions=positions, widths=0.65, showfliers=True)
        ax.set_xticks(positions, labels, rotation=25, ha="right")
    else:
        ax.text(0.5, 0.5, "No available records", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_xticks([])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)


def _boxplot_by_method(ax, data_map, method_labels, ylabel, *, title):
    methods = list(data_map)
    data = [list(data_map[method]) for method in methods if data_map[method]]
    labels = [method_labels[method] for method in methods if data_map[method]]
    if data:
        ax.boxplot(data, showfliers=True)
        ax.set_xticks(np.arange(1, len(labels) + 1), labels, rotation=15, ha="right")
    else:
        ax.text(0.5, 0.5, "No available records", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_xticks([])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)


def plot_fuel_distribution(summary, method_labels, output_dir):
    methods = summary["methods"]
    cases = summary["payload_cases"]
    records = summary["fuel_distribution"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    if not records:
        for ax, title in zip(axes, ("(a) Total platoon fuel", "(b) Mean per-truck fuel consumption")):
            ax.text(0.5, 0.5, "No common successful episodes", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_title(title)
        _save_figure(fig, output_dir, "fuel_economy_distribution")
        return
    metrics = [
        ("total_fuel_l", "Total platoon fuel (L)", "(a) Total platoon fuel"),
        ("per_truck_fc_l_per_100km", "Mean per-truck fuel consumption (L/100 km)", "(b) Mean per-truck fuel consumption"),
    ]
    for ax, (key, ylabel, title) in zip(axes, metrics):
        _grouped_boxplot_by_payload(ax, records, cases, methods, method_labels,
                                    key, ylabel, title=title)
    _save_figure(fig, output_dir, "fuel_economy_distribution")


def plot_chassis_stability_distribution(summary, method_labels, output_dir):
    methods = summary["methods"]
    cases = summary["payload_cases"]
    records = summary["stability_distribution"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    metrics = [
        ("max_abs_ltr", "Maximum |LTR|", "(a) Lateral load transfer ratio"),
        ("max_abs_roll_deg", "Maximum |roll angle| (deg)", "(b) Roll angle"),
    ]
    for ax, (key, ylabel, title) in zip(axes, metrics):
        _grouped_boxplot_by_payload(ax, records, cases, methods, method_labels,
                                    key, ylabel, title=title)
    _save_figure(fig, output_dir, "chassis_stability_distribution")


def plot_safety_distribution(summary, method_labels, output_dir):
    methods = summary["methods"]
    cases = summary["payload_cases"]
    records = summary["safety_distribution"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))
    _grouped_boxplot_by_payload(
        axes[0], records, cases, methods, method_labels,
        "min_clearance_m", "Minimum clearance to any vehicle (m)",
        title="(a) Clearance-based safety margin",
    )
    _grouped_boxplot_by_payload(
        axes[1], records, cases, methods, method_labels,
        "safety_event_count", "Triggered safety event count per episode",
        title="(b) Collision / road departure / stability events",
    )
    _save_figure(fig, output_dir, "safety_distribution")


def plot_efficiency_distribution(summary, method_labels, output_dir):
    methods = summary["methods"]
    cases = summary["payload_cases"]
    records = summary["efficiency_distribution"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))
    _grouped_boxplot_by_payload(
        axes[0], records, cases, methods, method_labels,
        "mean_speed_mps", "Episode-mean executed speed (m/s)",
        title="(a) Executed speed efficiency",
    )
    _grouped_boxplot_by_payload(
        axes[1], records, cases, methods, method_labels,
        "goal_completion_time_s", "Platoon goal completion time (s)",
        title="(b) Completion-time efficiency on successful episodes",
        predicate=lambda row: bool(row.get("success")),
    )
    _save_figure(fig, output_dir, "efficiency_distribution")


def plot_ride_comfort_distribution(summary, method_labels, output_dir):
    methods = summary["methods"]
    cases = summary["payload_cases"]
    records = summary["comfort_distribution"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))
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


def plot_expert_trajectory_deviation_distribution(summary, method_labels, output_dir):
    data = summary.get("expert_deviation_distribution", {})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    if not data.get("available"):
        note = data.get("note", "No expert-deviation source was provided.")
        for ax, title in zip(axes, ("(a) ADE to expert trajectory", "(b) FDE to expert trajectory")):
            ax.text(0.5, 0.5, note, ha="center", va="center", wrap=True,
                    transform=ax.transAxes)
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
        _save_figure(fig, output_dir, "expert_trajectory_deviation_distribution")
        return

    methods = summary["methods"]
    records = data["records"]
    ade_map = {
        method: [float(row["ade_m"]) for row in records if row["method"] == method]
        for method in methods
    }
    fde_map = {
        method: [float(row["fde_m"]) for row in records if row["method"] == method]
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


def plot_planning_latency_distribution(summary, method_labels, output_dir):
    methods = summary["methods"]
    data = [summary["latency_distribution"][method] for method in methods]
    labels = [method_labels[method] for method in methods]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    nonempty = [(index + 1, values) for index, values in enumerate(data) if values]
    if nonempty:
        ax.boxplot([values for _, values in nonempty],
                   positions=[index for index, _ in nonempty], showfliers=True)
        for index, values in nonempty:
            p95 = float(np.percentile(values, 95))
            ax.plot([index - 0.28, index + 0.28], [p95, p95], linestyle="--",
                    label="P95" if index == nonempty[0][0] else None)
            ax.text(index + 0.3, p95, f"{p95:.1f} ms", va="center", fontsize=8)
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No post-warmup planning calls", ha="center", va="center",
                transform=ax.transAxes)
    ax.set_xticks(np.arange(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Complete planning-call latency (ms)")
    ax.set_title("Planning latency distribution")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)
    _save_figure(fig, output_dir, "planning_latency_distribution")


def plot_planning_comparison(summary, method_labels, representative_scenarios,
                             figure_seed, output_dir):
    methods = summary["methods"]
    primary_case = summary["primary_physical_case"]
    root = Path(output_dir).parents[1]
    fig, axes = plt.subplots(
        len(representative_scenarios), len(methods),
        figsize=(5.2 * len(methods), 3.8 * len(representative_scenarios)),
        squeeze=False,
    )
    for row_index, scenario in enumerate(representative_scenarios):
        for col_index, method in enumerate(methods):
            ax = axes[row_index, col_index]
            episode_json = root / "episodes" / method / primary_case / scenario / f"seed_{figure_seed:03d}.json"
            episode = json.loads(episode_json.read_text(encoding="utf-8"))
            archive = np.load(episode["episode_npz"], allow_pickle=False)
            lane_meta = json.loads(str(archive["road_lane_meta"].item()))
            for lane in lane_meta:
                center = archive[lane["center_key"]]
                left = archive[lane["left_key"]]
                right = archive[lane["right_key"]]
                ax.plot(center[:, 0], center[:, 1], linestyle="--", linewidth=0.7,
                        color="0.72")
                ax.plot(left[:, 0], left[:, 1], linewidth=1.0, color="0.35")
                ax.plot(right[:, 0], right[:, 1], linewidth=1.0, color="0.35")

            background = archive["background_positions"][0]
            if background.size:
                ax.scatter(background[:, 0], background[:, 1], s=16,
                           marker="s", color="0.68", label="Background vehicles")

            executed = archive["position_m"]
            planned = archive["planned_xy_world"]
            goals = (archive["target_points_world"][0]
                     if archive["target_points_world"].shape[0]
                     else np.empty((0, 2), dtype=np.float32))
            for vehicle_index in range(executed.shape[1]):
                line, = ax.plot(
                    executed[:, vehicle_index, 0], executed[:, vehicle_index, 1],
                    linewidth=1.7, label=f"Truck {vehicle_index + 1} executed",
                )
                if planned.shape[0]:
                    ax.plot(planned[0, vehicle_index, :, 0],
                            planned[0, vehicle_index, :, 1],
                            linestyle="--", linewidth=1.2, color=line.get_color(),
                            label=f"Truck {vehicle_index + 1} planned")
                ax.scatter(*executed[0, vehicle_index], marker="o", s=25,
                           color=line.get_color())
                ax.scatter(*executed[-1, vehicle_index], marker="*", s=55,
                           color=line.get_color())
            ax.scatter(goals[:, 0], goals[:, 1], marker="x", s=35,
                       color="black", label="Planner target point")
            ax.set_title(method_labels[method] if row_index == 0 else "")
            if col_index == 0:
                ax.set_ylabel(SCENARIO_LABELS.get(scenario, scenario))
            ax.set_xlabel("X (m)")
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(alpha=0.15)
            if row_index == 0 and col_index == 0:
                ax.legend(fontsize=7, loc="best", ncol=2)
            archive.close()
    _save_figure(fig, output_dir, "planning_comparison")


def generate_paper_outputs(summary, method_labels, representative_scenarios,
                           figure_seed, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    write_paper_table(summary, method_labels, output_dir)
    plot_planning_comparison(summary, method_labels, representative_scenarios,
                             figure_seed, figures_dir)
    plot_fuel_distribution(summary, method_labels, figures_dir)
    plot_chassis_stability_distribution(summary, method_labels, figures_dir)
    plot_safety_distribution(summary, method_labels, figures_dir)
    plot_efficiency_distribution(summary, method_labels, figures_dir)
    plot_ride_comfort_distribution(summary, method_labels, figures_dir)
    plot_expert_trajectory_deviation_distribution(summary, method_labels, figures_dir)
    plot_planning_latency_distribution(summary, method_labels, figures_dir)
