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
                s + (" (no common valid frames)" if scene_metrics[s]["paired_fuel_frames"] == 0
                     else " (no valid metric values)") for s in missing
            )
            available = len(scenarios) - len(missing)
            messages.append(
                f"Warning: {summary['primary_physical_case']}, {method_labels[method]}, "
                f"{' and '.join(labels)}: using {available}/{len(scenarios)} available scenarios; "
                f"excluded: {excluded}." + (" No available fuel value." if available == 0 else "")
            )
    return messages


def write_paper_table(summary, method_labels, output_dir):
    lines = [
        r"\begin{table*}[!t]", r"\centering",
        r"\caption{Comprehensive Performance Comparison of Platoon Motion Planning Methods}",
        r"\label{tab:planning_comparison}", r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.3}", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccccccccc@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{\textbf{Accuracy}} & \multicolumn{3}{c}{\textbf{Safety and Stability}} & \multicolumn{2}{c}{\textbf{Fuel Economy}} & \multicolumn{3}{c}{\textbf{Driving Efficiency}} & \textbf{Compute} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){9-11}\cmidrule(lr){12-12}",
        r"\textbf{Method} & \shortstack{\textbf{ADE}\\(m)$\downarrow$} & \shortstack{\textbf{FDE}\\(m)$\downarrow$} & \shortstack{\textbf{CFR}\\(\%)$\downarrow$} & \shortstack{\textbf{RDFR}\\(\%)$\downarrow$} & \shortstack{\textbf{CSVFR}\\(\%)$\downarrow$} & \shortstack{\textbf{Total Fuel}\\(L)$\downarrow$} & \shortstack{\textbf{Per-truck FC}\\(L/100\,km)$\downarrow$} & \shortstack{\textbf{Avg. Velocity}\\(m/s)} & \shortstack{\textbf{Progress Speed}\\(m/s)} & \shortstack{\textbf{Travel Distance}\\(m)} & \shortstack{\textbf{P95 Latency}\\(ms)$\downarrow$} \\",
        r"\midrule",
    ]
    hybrid = summary.get("paper_protocol") == "open_loop_planning_closed_loop_physics_v4"
    if hybrid:
        lines[2] = r"\caption{Open-Loop Planning and Closed-Loop Chassis/Fuel Performance}"
        lines[9] = r"& \multicolumn{2}{c}{\textbf{Accuracy (OL)}} & \multicolumn{2}{c}{\textbf{Safety (OL)}} & \textbf{Stability (CL)} & \multicolumn{2}{c}{\textbf{Fuel (CL)}} & \multicolumn{3}{c}{\textbf{Efficiency (OL)}} & \textbf{Compute (OL)} \\"
        lines[10] = r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-6}\cmidrule(lr){7-8}\cmidrule(lr){9-11}\cmidrule(lr){12-12}"
        lines[11] = lines[11].replace(r"\textbf{RDFR}",r"\textbf{Center RDFR}")
    for method in summary["methods"]:
        row = summary["overall"][method]
        values = [
            row["ade_m"], row["fde_m"], row["cfr_pct"], row["rdfr_pct"],
            row["csvfr_pct"], row["total_fuel_l"],
            row["per_truck_fc_l_per_100km"], row["mean_speed_mps"],
            row["mean_longitudinal_progress_speed_mps"], row["travel_distance_m"], row["p95_latency_ms"],
        ]
        lines.append(_latex(method_labels[method]) + " & " + " & ".join(_cell(value) for value in values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\par\smallskip",
        r"\begin{minipage}{\textwidth}\scriptsize",
        "Primary physical case: " + _latex(summary["primary_physical_case"]) + ". " +
        ("OL: independent open-loop expert-state planning; CL: native TruckSim execution. "
         "CFR uses true background futures and planned truck rectangles; Center RDFR uses planned vehicle centers. "
         "ADE/FDE, safety, efficiency and P95 use common full 40-node plans; CSVFR is the CL scenario-macro rate. "
         "Fuel is summed over common CL intervals and FC uses integrated per-truck fuel/distance. "
         "See closed-loop tables for observed rates and coverage. " if hybrid else
         "Closed-loop diagnostic table: scenario-macro frame rates on paired post-warmup frames; "
         "fuel summed across common valid intervals; FC uses integrated per-truck fuel/distance. ") +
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
        for ax, title in zip(axes, ("(a) Platoon fuel per frame", "(b) Frame per-truck fuel consumption")):
            ax.text(0.5, 0.5, "No common valid frames", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_title(title)
        _save_figure(fig, output_dir, "fuel_economy_distribution")
        return
    metrics = [
        ("total_fuel_l", "Platoon fuel per frame (L)", "(a) Platoon fuel per frame"),
        ("per_truck_fc_l_per_100km", "Frame per-truck FC (L/100 km)", "(b) Frame per-truck fuel consumption"),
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
        ("max_abs_ltr", "Frame maximum |LTR|", "(a) Lateral load transfer ratio"),
        ("max_abs_roll_deg", "Frame maximum |roll angle| (deg)", "(b) Roll angle"),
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
        "min_clearance_m", "Minimum signed SAT gap (m)" if summary.get("paper_protocol") else "Minimum clearance (m)",
        title="(a) Clearance-based safety margin",
    )
    _grouped_boxplot_by_payload(
        axes[1], records, cases, methods, method_labels,
        "safety_event_count", "Violated categories per frame",
        title="(b) Safety events",
    )
    if summary.get("paper_protocol"):
        axes[1].set_ylim(0, 2.2)
        axes[1].set_yticks([0, 1, 2])
    _save_figure(fig, output_dir, "safety_distribution")


@paper_style
def plot_efficiency_distribution(summary, method_labels, output_dir):
    methods = summary["methods"]
    cases = summary["payload_cases"]
    records = summary["efficiency_distribution"]
    fig, axes = plt.subplots(1, 3, figsize=(10.74, 3.8))
    _grouped_boxplot_by_payload(
        axes[0], records, cases, methods, method_labels,
        "mean_speed_mps", "Frame mean planned speed (m/s)" if summary.get("paper_protocol") else "Frame mean executed speed (m/s)",
        title="(a) Planned speed efficiency" if summary.get("paper_protocol") else "(a) Executed speed efficiency",
    )
    _grouped_boxplot_by_payload(
        axes[1], records, cases, methods, method_labels,
        "mean_longitudinal_progress_speed_mps", "Mean progress speed (m/s)",
        title="(b) Longitudinal progress",
    )
    _grouped_boxplot_by_payload(
        axes[2], records, cases, methods, method_labels,
        "distance_mean_m", "Mean distance per frame (m)",
        title="(c) Planned distance" if summary.get("paper_protocol") else "(c) Executed distance",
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
        "rms_longitudinal_jerk_mps3", "Frame RMS longitudinal jerk (m/s$^3$)",
        title="(a) Longitudinal ride comfort",
    )
    _grouped_boxplot_by_payload(
        axes[1], records, cases, methods, method_labels,
        "rms_lateral_jerk_mps3", "Frame RMS lateral jerk (m/s$^3$)",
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
    records = [r for r in data["records"] if r["physical_case"] == summary["primary_physical_case"] and r["scenario"] in summary["scenarios"]]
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


def _scene_vehicle(position, heading, length, width):
    corners = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) * [length / 2, width / 2]
    c, s = np.cos(heading), np.sin(heading)
    return corners @ np.array([[c, s], [-s, c]]) + position


@paper_style
def plot_planning_comparison(summary, method_labels, representative_scenarios,
                             figure_seed, output_dir, *, episode_root=None):
    from matplotlib.patches import Patch, Polygon
    from matplotlib.transforms import blended_transform_factory
    from highway_env.envs.scenarios.straight_lane_change_env import StraightLaneChangeEnv
    from highway_env.envs.scenarios.curved_lane_change_env import CurvedLaneChangeEnv
    from highway_env.envs.scenarios.merge_in_env import MergeInEnv
    from highway_env.envs.scenarios.merge_out_env import MergeOutEnv
    from highway_env.road.lane import LineType
    from highway_env.vehicle.kinematics import Vehicle

    classes = dict(straight=StraightLaneChangeEnv, curved=CurvedLaneChangeEnv,
                   merge_in=MergeInEnv, merge_out=MergeOutEnv)
    groups = (("trace_k2_fuel", "trace_k2_vt_cpfm", "trace"),
              ("apollo_em", "transfuser_ar", "baselines"))
    root = Path(episode_root) if episode_root is not None else Path(output_dir).parents[1]
    panels_dir = Path(output_dir) / "planning_comparison_panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    scenes, roads, spans = {}, {}, {}
    for scenario in representative_scenarios:
        # Construct only roads, without initializing vehicles, planners or TruckSim.
        env = classes[scenario].__new__(classes[scenario])
        env.config = classes[scenario].default_config()
        env.np_random = np.random.default_rng(figure_seed)
        env._create_road()
        roads[scenario] = env.road.network
        spans[scenario] = []
        for method in summary["methods"]:
            path = root / "episodes" / method / summary["primary_physical_case"] / scenario / f"seed_{figure_seed:03d}.json"
            episode = json.loads(path.read_text(encoding="utf-8"))
            with np.load(path.with_suffix(".npz")) as saved:
                data = {key: saved[key] for key in ("time_s", "position_m", "heading_rad",
                        "background_positions", "planned_xy_world", "plan_time_s")}
            times = data["time_s"]
            plan_index = np.searchsorted(data["plan_time_s"], times[-1], side="right") - 1
            elapsed = int(round((times[-1] - data["plan_time_s"][plan_index]) / .1))
            future = data["planned_xy_world"][plan_index, 0, elapsed:]
            history = np.flatnonzero(times >= times[-1] - 1.)
            footprints = [_scene_vehicle(data["position_m"][i, j], data["heading_rad"][i, j],
                          dim["length_m"], dim["width_m"])
                          for i in history for j, dim in enumerate(episode["vehicle_dimensions"])]
            points = np.concatenate(footprints + [future])
            low, high = points.min(axis=0) - 10., points.max(axis=0) + 10.
            spans[scenario].append(high - low)
            scenes[scenario, method] = episode, data, history, future, (low + high) / 2
    width = max(span[0] for row in spans.values() for span in row)
    row_heights = {scenario: max(span[1] for span in row) for scenario, row in spans.items()}
    for left, right, suffix in groups:
        methods = [m for m in (left, right) if m in summary["methods"]]
        if not methods:
            continue
        panel_width = 3.37
        panel_heights = {scenario: panel_width * row_heights[scenario] / width
                         for scenario in representative_scenarios}
        figure_height = (.16 + .22 + .42 + .10 * (len(representative_scenarios) - 1)
                         + sum(.30 + height for height in panel_heights.values()))
        fig = plt.figure(figsize=(7.16, figure_height))
        top = figure_height - .08
        for col, method in enumerate(methods):
            header = fig.add_axes([(.12 + col * (panel_width + .18)) / 7.16,
                                   (top - .22) / figure_height,
                                   panel_width / 7.16, .22 / figure_height])
            header.set_axis_off()
            label = method_labels[method] + (" (Ours)" if method == "trace_k2_fuel" else "")
            header.text(.5, .5, label, ha="center", va="center", fontsize=9)
        top -= .22
        for row, scenario in enumerate(representative_scenarios):
            heading = fig.add_axes([.12 / 7.16, (top - .14) / figure_height,
                                    6.92 / 7.16, .14 / figure_height])
            heading.set_axis_off()
            heading.text(.5, .5, SCENARIO_LABELS[scenario], ha="center", va="center", fontsize=8)
            top -= .30
            panel_height = panel_heights[scenario]
            for col, method in enumerate(methods):
                ax = fig.add_axes([(.12 + col * (panel_width + .18)) / 7.16,
                                   (top - panel_height) / figure_height,
                                   panel_width / 7.16, panel_height / figure_height])
                episode, data, history, future, center = scenes[scenario, method]
                extent = np.array([width, row_heights[scenario]])
                for lane in roads[scenario].lanes_dict().values():
                    longitudinal = np.linspace(0., lane.length, max(2, int(np.ceil(lane.length)) + 1))
                    edges = [np.array([lane.position(s, sign * lane.width_at(s) / 2)
                                      for s in longitudinal]) for sign in (-1, 1)]
                    ax.add_patch(Polygon(np.concatenate([edges[0], edges[1][::-1]]),
                                         color="0.96", linewidth=0, zorder=0))
                    for edge, line_type in zip(edges, lane.line_types):
                        if line_type != LineType.NONE:
                            ax.plot(*edge.T, color="0.68", linewidth=.45,
                                    linestyle=(0, (5, 4)) if line_type == LineType.STRIPED else "-", zorder=1)
                colors = ["#0072B2"] + ["#D55E00"] * (len(episode["vehicle_dimensions"]) - 1)
                for i in history[:-1:2]:
                    for j, dim in enumerate(episode["vehicle_dimensions"]):
                        ax.add_patch(Polygon(_scene_vehicle(data["position_m"][i, j],
                            data["heading_rad"][i, j], dim["length_m"], dim["width_m"]),
                            facecolor=colors[j], alpha=.12, linewidth=0, zorder=2))
                ax.plot(*future.T, color="#0072B2", linewidth=1.5, alpha=.8, zorder=3)
                background = data["background_positions"]
                for j, position in enumerate(background[-1]):
                    delta = position - background[-2, j]
                    heading_rad = np.arctan2(delta[1], delta[0])
                    ax.add_patch(Polygon(_scene_vehicle(position, heading_rad, Vehicle.LENGTH, Vehicle.WIDTH),
                                         facecolor="0.57", edgecolor="0.35", linewidth=.25, zorder=4))
                for j, dim in enumerate(episode["vehicle_dimensions"]):
                    ax.add_patch(Polygon(_scene_vehicle(data["position_m"][-1, j],
                        data["heading_rad"][-1, j], dim["length_m"], dim["width_m"]),
                        facecolor=colors[j], edgecolor="0.25", linewidth=.3, zorder=5))
                if episode["collision"]:
                    ax.plot(*data["position_m"][-1, 0], marker="x", color="#C82D2D", markersize=6, zorder=6)
                ax.set_xlim(center[0] - extent[0] / 2, center[0] + extent[0] / 2)
                ax.set_ylim(center[1] + extent[1] / 2, center[1] - extent[1] / 2)
                ax.set_aspect("equal")
                ax.set_axis_off()
                status = ("Collision" if episode["collision"] else
                          "Road departure" if episode["road_departure"] else
                          "Full horizon" if episode["full_horizon_completed"] else "Incomplete")
                filename = (f"{method}__{scenario}__seed_{figure_seed:03d}__"
                            f"t_{episode['evaluation_duration_s']:.1f}s__"
                            f"{status.lower().replace(' ', '_')}.png")
                fig.canvas.draw()
                bounds = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
                fig.savefig(panels_dir / filename, dpi=600, facecolor="white",
                            bbox_inches=bounds, pad_inches=0)
                ax.set_title(f"({chr(97 + 2 * row + col)}) t={episode['evaluation_duration_s']:.1f} s | {status}", fontsize=7, pad=2)
            top -= panel_height + .10
        footer = fig.add_axes([.12 / 7.16, .08 / figure_height,
                               6.92 / 7.16, .42 / figure_height])
        footer.set_axis_off()
        footer.legend(handles=[Patch(color="#0072B2", label="Ego"),
                               Patch(color="#D55E00", label="Platoon"),
                               Patch(color="0.57", label="Traffic"),
                               Line2D([], [], color="#0072B2", linewidth=1.5, label="Ego plan"),
                               Line2D([], [], marker="x", color="#C82D2D", linestyle="none", label="Collision")],
                      loc="upper center", ncol=5, frameon=False, fontsize=8)
        # Data coordinates keep the common 20-m bar exact after layout.
        transform = blended_transform_factory(ax.transData, footer.transAxes)
        footer.plot([center[0] - 10, center[0] + 10], [.15, .15],
                    transform=transform, color="0.25", linewidth=1, clip_on=False)
        footer.text(center[0], .3, "20 m (all panels)", transform=transform,
                    ha="center", va="bottom", fontsize=7)
        for axes in fig.axes:
            axes.set_xticks([])
            axes.set_yticks([])
        _save_figure(fig, output_dir, "planning_comparison_" + suffix, tight_layout=False)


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
        "Local views reconstructed from saved episodes and scenario road geometry at each method's final executed state, using the same seed and primary physical case. Rows follow the preselected scenario order, independent of planner performance. Columns identify methods; final times may differ and are labeled individually. Blue identifies Ego, orange the remaining platoon, gray background traffic, and a red cross marks Ego in collision episodes. Translucent platoon silhouettes show the last second of history at 0.2-s intervals; only Ego's remaining current plan is drawn. All panels share one physical scale and one 20-m scale bar per figure. Background headings are estimated from the last saved displacement. Geometry and labels remain vector in PDF/SVG.",
        "## fuel_economy_distribution",
        "Per-frame platoon fuel and instantaneous interval FC, using common valid post-warmup intervals. n counts paired frames. Main table FC integrates fuel and distance before division, rather than averaging interval ratios.",
        "## chassis_stability_distribution",
        "Per-frame maxima across controlled trucks of absolute LTR and absolute roll angle, using paired post-warmup frames.",
        "## safety_distribution",
        "Per-frame minimum rectangular footprint clearance and number of violated categories (collision, road departure, stability violation; 0–3) on paired post-warmup frames.",
        "## efficiency_distribution",
        "Per-frame mean executed speed, signed target-route progress speed and interval distance on paired post-warmup frames.",
        "## ride_comfort_distribution",
        "Per-frame RMS longitudinal and lateral jerk across controlled trucks on paired post-warmup frames.",
        "## expert_trajectory_deviation_distribution",
        "ADE and FDE use the saved paired open-loop expert-deviation records, not closed-loop executed paths. n counts saved open-loop records. A no-data panel is produced when this source is unavailable.",
        "Expert source: " + summary.get("expert_deviation_distribution", {}).get("note", "Not supplied."),
        "## planning_latency_distribution",
        "Distribution of post-warmup pure-planner compute times, excluding IPC, feature construction and control execution, at the primary physical case. n counts paired calls, not independent episodes. Dashed marks and the table show pooled-call P95. These times are not directly comparable to the earlier full-call measurements.",
    ]
    if summary.get("paper_protocol"):
        changes = {
            "## safety_distribution": "Open-loop future-node signed SAT separation and 0–2 violated traffic categories (collision, center road departure), using common true background futures. No stability flag in this plot.",
            "## efficiency_distribution": "Open-loop future-node finite-difference speed, signed fixed-route progress speed and interval distance; all 40 nodes.",
            "## ride_comfort_distribution": "Open-loop discrete trajectory derivatives; first two jerk nodes excluded because their stencil is incomplete.",
            "## planning_latency_distribution": "Open-loop pure-planner batch compute at the primary physical case; one call per paired expert sample; pooled P95.",
        }
        for title, description in changes.items():
            notes[notes.index(title)+1] = description
    (output_dir / "figure_captions.md").write_text("\n\n".join(notes) + "\n", encoding="utf-8")
    audits = {p.stem.removesuffix(".qa"): json.loads(p.read_text(encoding="utf-8"))
              for p in sorted((output_dir / "figures").glob("*.qa.json"))}
    (output_dir / "figure_quality_report.json").write_text(
        json.dumps({"figures": audits, "statistical_definitions": "figure_captions.md",
                    "completeness": "Rendering does not validate experiment completeness; runner pairing validation is unchanged."},
                   indent=2), encoding="utf-8")
