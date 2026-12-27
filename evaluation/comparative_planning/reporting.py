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
from .metrics import PAPER_PROTOCOL, non_curved_cfr, NON_CURVED_SCENARIOS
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


# One presentation schema shared by CSV, LaTeX and Markdown. Metric
# calculations and the V4 open/closed-loop protocol are unchanged.
PAPER_GROUPS = (
    ("Safety (OL)", (("cfr_pct", "CFR", "%", True),
                     ("non_curved_cfr_pct", "Non-curved CFR", "%", True),
                     ("intertruck_cfr_pct", "Intertruck CFR", "%", True))),
    ("Geometry (OL)", (("rdfr_pct", "Center RDFR", "%", True),)),
    ("Comfort (OL)", (("rms_longitudinal_jerk_mps3", "Long. jerk RMS", "m/s³", True),
                      ("rms_lateral_jerk_mps3", "Lat. jerk RMS", "m/s³", True))),
    ("Driving efficiency (OL)", (("mean_speed_mps", "Avg. velocity", "m/s", False),)),
    ("Stability (CL)", (("mean_max_abs_yaw_rate_deg_s", "Yaw rate", "deg/s", False),
                       ("mean_max_abs_sideslip_deg", "Sideslip", "deg", True),
                       ("mean_max_abs_roll_deg", "Roll", "deg", True),
                       ("mean_max_abs_ltr", "LTR", "1", True),
                       ("csvfr_pct", "CSVFR", "%", True))),
    ("Fuel (CL)", (("total_fuel_l", "Total fuel", "L", True),
                   ("per_truck_fc_l_per_100km", "Per-truck FC", "L/100 km", True))),
    ("Compute (OL)", (("mean_latency_ms", "Mean latency", "ms", True),
                     ("p95_latency_ms", "P95 latency", "ms", True),
                     ("mean_latency_without_jtp_ms", "Mean latency w/o JTP", "ms", True),
                     ("p95_latency_without_jtp_ms", "P95 latency w/o JTP", "ms", True))),
)


def _restore_table_metrics(summary):
    from .metrics import latency_without_jtp_summary
    records = summary.get('expert_deviation_distribution', {}).get('records', [])
    for method, row in summary['overall'].items():
        timing = latency_without_jtp_summary([r for r in records if r['method'] == method
            and r['physical_case'] == summary['primary_physical_case']])
        for key, value in timing.items():
            row.setdefault(key, value)
    """Derive newly displayed columns from saved V4 samples; never use CL timing as OL."""
    case = summary["primary_physical_case"]
    if summary.get("paper_protocol") == PAPER_PROTOCOL:
        # Older V4 summaries retain every OL safety node. Reconstruct only the
        # aggregate-only columns; do not use closed-loop flags or average scenes.
        grouped = {}
        for node in summary.get("safety_distribution", []):
            grouped.setdefault((node["physical_case"], node["method"]), []).append(node)
        for c, method_map in summary["case_overall"].items():
            for m, row in method_map.items():
                nodes = grouped.get((c,m), [])
                if "non_curved_cfr_pct" not in row:
                    row.update(non_curved_cfr(nodes))
                for scene, scene_row in summary["case_scenario_metrics"][c][m].items():
                    if "non_curved_cfr_pct" not in scene_row:
                        scene_row.update(non_curved_cfr([n for n in nodes if n["scenario"]==scene]))
        # After JSON round-trip, overall and case_overall are distinct objects.
        for m, row in summary["overall"].items():
            for key in ("non_curved_cfr_pct", "non_curved_frames", "non_curved_collision_frames"):
                row[key] = summary["case_overall"][case][m][key]
    for method, row in summary["overall"].items():
        frames = [f for f in summary.get("stability_distribution", [])
                  if f["method"] == method and f["physical_case"] == case]
        for key in ("max_abs_yaw_rate_deg_s", "max_abs_sideslip_deg", "max_abs_roll_deg", "max_abs_ltr"):
            if "mean_" + key not in row:
                values = [f[key] for f in frames]
                row["mean_" + key] = float(np.mean(values)) if values else None
        if "mean_latency_ms" not in row:
            # Both V4 and the standalone CL reference store primary-case timing here.
            values = summary.get("latency_distribution", {}).get(method, [])
            row["mean_latency_ms"] = float(np.mean(values)) if values else None


def _paper_groups(summary):
    if summary.get("paper_protocol") == PAPER_PROTOCOL:
        return PAPER_GROUPS
    # The separate Polynomial reference is a closed-loop diagnostic, not the
    # formal hybrid paper comparison. It has no center-based road metric.
    return tuple((group.replace("(OL)", "(CL)"), tuple(
        (key, "Footprint RDFR" if key == "rdfr_pct" else label, unit, lower)
        for key, label, unit, lower in fields if key not in ("footprint_rdfr_pct", "non_curved_cfr_pct", "intertruck_cfr_pct")))
        for group, fields in PAPER_GROUPS)


def _paper_fields(summary):
    return tuple(field for _, fields in _paper_groups(summary) for field in fields)


def paper_markdown_rows(summary, method_labels):
    _restore_table_metrics(summary)
    fields = _paper_fields(summary)
    labels = [f"{label} {group[-3:-1]} ({unit})"
              for group, items in _paper_groups(summary) for _, label, unit, _ in items]
    return ["| Method | " + " | ".join(labels) + " |",
            "|---|" + "---:|" * len(fields),
            *["| " + method_labels[m] + " | " + " | ".join(
                _cell(summary["overall"][m][key], 3) for key, *_ in fields) + " |"
              for m in summary["methods"]]]


def accuracy_markdown_rows(summary, method_labels):
    return ["| Method | ADE OL (m) | FDE OL (m) | Expert samples |",
            "|---|---:|---:|---:|",
            *["| " + method_labels[m] + " | " + " | ".join(
                (_cell(summary["overall"][m]["ade_m"], 3),
                 _cell(summary["overall"][m]["fde_m"], 3),
                 str(summary["overall"][m]["expert_samples"]))) + " |"
              for m in summary["methods"]]]


def write_paper_table(summary, method_labels, output_dir):
    _restore_table_metrics(summary)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hybrid = summary.get("paper_protocol") == PAPER_PROTOCOL
    groups = _paper_groups(summary)
    fields = _paper_fields(summary)
    rules, column = [], 2
    for _, items in groups:
        rules.append(r"\cmidrule(lr){%d-%d}" % (column, column + len(items) - 1))
        column += len(items)
    units = {"%": r"\%", "m/s³": r"m/s$^3$", "L/100 km": r"L/100\,km"}
    short_labels = {"Mean latency w/o JTP": r"Mean latency\\w/o JTP", "P95 latency w/o JTP": r"P95 latency\\w/o JTP",
                    "Non-curved CFR": r"Non-curved\\CFR", "Intertruck CFR": r"Intertruck\\CFR", "Center RDFR": r"Center\\RDFR", "Footprint RDFR": r"Footprint\\RDFR",
                    "Long. jerk RMS": r"Long. jerk\\RMS", "Lat. jerk RMS": r"Lat. jerk\\RMS",
                    "Avg. velocity": r"Avg.\\velocity", "Progress speed": r"Progress\\speed",
                    "Travel distance": r"Travel\\distance", "Total fuel": r"Total\\fuel",
                    "Per-truck FC": r"Per-truck\\FC", "P95 latency": r"P95\\latency",
                    "Mean latency": r"Mean\\latency", "Yaw rate": r"Yaw\\rate"}
    headers = [r"\shortstack{%s\\(%s)%s}" % (
        r"\\".join(r"\textbf{%s}" % part for part in short_labels.get(label, _latex(label)).split(r"\\")),
        units.get(unit, unit), r"$\downarrow$" if lower else "")
        for _, label, unit, lower in fields]
    lines = [r"\begin{table*}[!t]", r"\centering",
        r"\caption{" + ("Open-Loop Planning and Closed-Loop Chassis/Fuel Performance" if hybrid
                         else "Closed-Loop Execution Diagnostics") + "}",
        r"\label{tab:planning_comparison}", r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.3}", r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + "c" * len(fields) + "@{}}",
        r"\toprule", " & " + " & ".join(r"\multicolumn{%d}{c}{\textbf{%s}}" % (len(items), name)
                                         for name, items in groups) + r" \\",
        "".join(rules), r"\textbf{Method} & " + " & ".join(headers) + r" \\", r"\midrule"]
    for method in summary["methods"]:
        row = summary["overall"][method]
        lines.append(_latex(method_labels[method]) + " & " + " & ".join(
            _cell(row[key], 3) for key, *_ in fields) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\par\smallskip",
        r"\begin{minipage}{\textwidth}\scriptsize",
        "Primary physical case: " + _latex(summary["primary_physical_case"]) + ". " +
        ("OL: independent expert-state planning; CL: native TruckSim execution. "
         "CFR uses true background futures and planned truck rectangles. Non-curved CFR pools straight, merge-in and merge-out nodes only; Intertruck CFR counts any internal overlap across all scenes. All CFR denominators are eligible OL frames. Center RDFR "
         "uses planned centers. Jerk is RMS of discrete trajectory "
         "derivatives over nodes with a complete stencil (not measured ride response). "
         "Other OL metrics use common 40-node plans or one planner call per sample. "
         "Yaw rate, sideslip, roll and LTR are means of the per-frame maximum absolute truck response on paired CL frames. "
         "CSVFR is the CL scenario-macro rate for any of the four violations. Mean and P95 latency use OL planner calls. " if hybrid else
         "Closed-loop diagnostic table: scenario-macro rates on paired post-warmup frames. ") +
        "Fuel is summed on common valid CL intervals; FC uses integrated per-truck fuel/distance. " +
        r"$\downarrow$: lower is better; speed and yaw rate are task-dependent. --: unavailable.",
        *[_latex(message) for message in fuel_coverage_warnings(summary, method_labels)],
        r"\end{minipage}", r"\end{table*}"])
    (output_dir / "planning_comparison_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if hybrid:
        write_csv(output_dir / "paper_metrics.csv", [dict(method=m, method_label=method_labels[m],
            **{key:summary["overall"][m][key] for key,*_ in fields}) for m in summary["methods"]])
        write_csv(output_dir / "paper_diagnostics.csv", [dict(method=m, method_label=method_labels[m],
            **summary["overall"][m]) for m in summary["methods"]])
        write_csv(output_dir / "safety_metrics_by_payload.csv", [dict(method=m, method_label=method_labels[m],
            physical_case=c, **{k:v[k] for k in ("cfr_pct", "non_curved_cfr_pct", "intertruck_cfr_pct",
                "background_cfr_pct", "open_loop_frames", "non_curved_frames", "non_curved_collision_frames")})
            for c, method_map in summary["case_overall"].items() for m,v in method_map.items()])
        write_csv(output_dir / "expert_accuracy_metrics.csv", [dict(method=m, method_label=method_labels[m],
            physical_case=c, scenario=scene, **{k:r[k] for k in ("ade_m", "fde_m", "expert_samples")})
            for c, method_map in summary["case_overall"].items() for m, value in method_map.items()
            for scene, r in [("all", value), *summary["case_scenario_metrics"][c][m].items()]])
        (output_dir / "planning_comparison_table.md").write_text("\n".join([
            "# Main performance comparison", "", f"Primary case: {summary['primary_physical_case']}", "",
            "OL: safety, center geometry, jerk, mean speed, mean/P95 latency. CFR includes all scenes; Non-curved CFR pools straight, merge-in and merge-out frames; Intertruck CFR counts any internal overlap over all scenes. CL: stability and fuel. Stability response values are means of per-frame maximum absolute truck responses; CSVFR is the existing scenario-macro rate.", "",
            *paper_markdown_rows(summary, method_labels), "", "## Auxiliary expert trajectory accuracy", "",
            *accuracy_markdown_rows(summary, method_labels), "",
            *fuel_coverage_warnings(summary, method_labels), ""]), encoding="utf-8")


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


MAIN_METRIC_FIGURES = (
    dict(key="cfr_pct", stem="metric_cfr", title="Collision frame rate", ylabel="Collision flag (%)",
         source="safety_distribution", field="collision", scale=100.0),
    dict(key="non_curved_cfr_pct", stem="metric_non_curved_cfr", title="Non-curved collision frame rate", ylabel="Collision flag (%)",
         source="safety_distribution", field="collision", scale=100.0, scenario_filter=NON_CURVED_SCENARIOS),
    dict(key="intertruck_cfr_pct", stem="metric_intertruck_cfr", title="Intertruck collision frame rate", ylabel="Internal collision flag (%)",
         source="safety_distribution", field="internal_collision", scale=100.0),
    dict(key="rdfr_pct", stem="metric_center_rdfr", title="Center road-departure frame rate", ylabel="Center road-departure flag (%)",
         source="safety_distribution", field="road_departure", scale=100.0),
    dict(key="rms_longitudinal_jerk_mps3", stem="metric_longitudinal_jerk", title="Longitudinal jerk RMS", ylabel="Longitudinal jerk RMS (m/s$^3$)",
         source="comfort_distribution", field="rms_longitudinal_jerk_mps3"),
    dict(key="rms_lateral_jerk_mps3", stem="metric_lateral_jerk", title="Lateral jerk RMS", ylabel="Lateral jerk RMS (m/s$^3$)",
         source="comfort_distribution", field="rms_lateral_jerk_mps3"),
    dict(key="mean_speed_mps", stem="metric_average_velocity", title="Average velocity", ylabel="Planned average velocity (m/s)",
         source="efficiency_distribution", field="mean_speed_mps"),
    dict(key="mean_max_abs_yaw_rate_deg_s", stem="metric_yaw_rate", title="Yaw-rate response", ylabel="Frame max |yaw rate| (deg/s)",
         source="stability_distribution", field="max_abs_yaw_rate_deg_s"),
    dict(key="mean_max_abs_sideslip_deg", stem="metric_sideslip", title="Sideslip response", ylabel="Frame max |sideslip| (deg)",
         source="stability_distribution", field="max_abs_sideslip_deg"),
    dict(key="mean_max_abs_roll_deg", stem="metric_roll", title="Roll response", ylabel="Frame max |roll angle| (deg)",
         source="stability_distribution", field="max_abs_roll_deg"),
    dict(key="mean_max_abs_ltr", stem="metric_ltr", title="LTR response", ylabel="Frame max |LTR|",
         source="stability_distribution", field="max_abs_ltr"),
    dict(key="csvfr_pct", stem="metric_csvfr", title="Stability-constraint violation frame rate", ylabel="Stability violation flag (%)",
         source="closed_loop_safety_distribution", field="stability_violation", scale=100.0),
    dict(key="total_fuel_l", stem="metric_total_fuel", title="Total fuel support distribution", ylabel="Fuel per valid interval (L)",
         source="fuel_distribution", field="total_fuel_l"),
    dict(key="per_truck_fc_l_per_100km", stem="metric_per_truck_fc", title="Per-truck fuel consumption support distribution", ylabel="Fuel consumption (L/100 km)",
         source="fuel_distribution", field="per_truck_fc_l_per_100km"),
    dict(key="mean_latency_ms", stem="metric_mean_latency", title="Planning latency distribution for mean-latency metric", ylabel="Planning latency (ms)",
         source="open_loop_latency_records", field="planning_latency_ms", annotate="mean"),
    dict(key="mean_latency_without_jtp_ms", stem="metric_mean_latency_without_jtp", title="Mean planning latency without JTP", ylabel="Planning latency w/o JTP (ms)",
         source="open_loop_latency_records", field="planning_latency_without_jtp_ms", annotate="mean"),
    dict(key="p95_latency_without_jtp_ms", stem="metric_p95_latency_without_jtp", title="P95 planning latency without JTP", ylabel="Planning latency w/o JTP (ms)",
         source="open_loop_latency_records", field="planning_latency_without_jtp_ms", annotate="p95"),
    dict(key="p95_latency_ms", stem="metric_p95_latency", title="Planning latency distribution for P95-latency metric", ylabel="Planning latency (ms)",
         source="open_loop_latency_records", field="planning_latency_ms", annotate="p95"),
)


def _metric_source_records(summary, source):
    if source == "open_loop_latency_records":
        records = summary.get("expert_deviation_distribution", {}).get("records", [])
        return [r for r in records if r.get("planning_latency_ms") is not None]
    return list(summary.get(source, []))


def _metric_group_values(summary, spec, *, case, method):
    records = _metric_source_records(summary, spec["source"])
    if spec['field'] == 'planning_latency_without_jtp_ms':
        group = [r for r in records if r.get('physical_case') == case and r.get('method') == method]
        if any(r.get(spec['field']) is None for r in group):
            return []
    values = []
    for row in records:
        if row.get("physical_case") != case or row.get("method") != method:
            continue
        scenarios = spec.get("scenario_filter")
        if scenarios is not None and row.get("scenario") not in scenarios:
            continue
        value = row.get(spec["field"])
        if value is None:
            continue
        value = float(value)
        if not np.isfinite(value):
            continue
        value *= spec.get("scale", 1.0)
        values.append(value)
    return values


METRIC_PANELS = {
    "metric_stability": ("ltr", "roll", "sideslip", "yaw_rate"),
    "metric_fuel": ("total_fuel", "per_truck_fc", "average_velocity"),
}
_METRICS = {spec["stem"][7:]: spec for spec in MAIN_METRIC_FIGURES}
# Average velocity also has a standalone PDF. Only retire grouped-only files.
GROUPED = {key for keys in METRIC_PANELS.values() for key in keys} - {"average_velocity"}
METRIC_PANELS.update({spec["stem"]: (key,) for key, spec in _METRICS.items() if key not in GROUPED})
_PANEL_LABELS = {
    "ltr": ("LTR", "Max |LTR|"),
    "roll": ("Roll", "Max |roll| (deg)"),
    "sideslip": ("Sideslip", "Max |sideslip| (deg)"),
    "yaw_rate": ("Yaw rate", "Max |yaw rate| (deg/s)"),
    "total_fuel": ("Total fuel", "Fuel per interval (L)"),
    "per_truck_fc": ("Per-truck FC", "FC (L/100 km)"),
    "mean_latency": ("Mean latency", "Planning latency (ms)"),
    "p95_latency": ("P95 latency", "Planning latency (ms)"),
    "mean_latency_without_jtp": ("Mean latency w/o JTP", "Planning latency (ms)"),
    "p95_latency_without_jtp": ("P95 latency w/o JTP", "Planning latency (ms)"),
}


@paper_style
def plot_main_metric_boxplots(summary, method_labels, output_dir):
    methods, cases = summary["methods"], summary["payload_cases"]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = {m: _short_method_label(method_labels[m]).replace("Apollo EM (adapted)", "Apollo EM")
              for m in methods}
    offsets = (np.arange(len(methods)) - (len(methods)-1)/2) * .205
    for stem, keys in METRIC_PANELS.items():
        cols = 2 if len(keys) == 4 else len(keys)
        rows = len(keys) // cols
        # Lay out the original fuel pair first to preserve its physical dimensions.
        base_cols = min(cols, 2)
        fig, axes = plt.subplots(rows, base_cols, squeeze=False,
                                 figsize=(4.25*base_cols, 3.65*rows+.6))
        for i, key in enumerate(keys):
            if i == axes.size:
                fig.tight_layout(rect=(0, .38/fig.get_figheight(), 1, 1), pad=.45)
                positions = [panel.get_position().bounds for panel in axes.flat]
                fig.set_figwidth(4.25*cols)
                for panel, (x, y, w, h) in zip(axes.flat, positions):
                    panel.set_position([x*base_cols/cols, y, w*base_cols/cols, h])
                x, y, w, h = axes.flat[-1].get_position().bounds
                ax = fig.add_axes([x + 1/cols, y, w, h])
            else:
                ax = axes.flat[i]
            spec = _METRICS[key]
            title, ylabel = _PANEL_LABELS.get(key, (spec["title"], spec["ylabel"]))
            finish_axis(ax, ylabel, title)
            for ci, case in enumerate(cases):
                for mi, method in enumerate(methods):
                    values = _metric_group_values(summary, spec, case=case, method=method)
                    draw_group(ax, values, ci + offsets[mi], mi, group=f"{case}/{method}/{spec['key']}",
                               max_points=800 if key == "average_velocity" else None)
            if not ax.has_data():
                ax.text(.5, .5, "Data unavailable", transform=ax.transAxes, ha="center")
            ax.set_xticks(range(len(cases)), [_payload_label(c) for c in cases])
            ax.set_xlim(-.55, len(cases)-.45)
            xlabel = "Payload case" if i >= len(keys)-cols else ""
            if cols > 1:
                xlabel = (xlabel + "\n" if xlabel else "") + f"({chr(97+i)})"
            ax.set_xlabel(xlabel)
        method_legend(fig, methods, labels)
        if cols == base_cols:
            fig.tight_layout(rect=(0, .15 if cols == 1 else .38/fig.get_figheight(), 1, 1), pad=.45)
        _save_figure(fig, output_dir, stem, tight_layout=False)
    for key in GROUPED:
        for suffix in (".pdf", ".qa.json"):
            obsolete = output_dir / ("metric_" + key + suffix)
            try:
                obsolete.unlink(missing_ok=True)
            except PermissionError:
                import warnings
                warnings.warn(f"Cannot remove obsolete file: {obsolete}")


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
    plot_main_metric_boxplots(summary, method_labels, figures_dir)
    if representative_scenarios and figure_seed is not None:
        plot_planning_comparison(summary, method_labels, representative_scenarios,
                                 figure_seed, figures_dir, episode_root=episode_root)
    write_figure_notes(summary, output_dir)


def write_figure_notes(summary, output_dir):
    """Document the PDF-only per-metric boxplot outputs."""
    output_dir = Path(output_dir)
    notes = [
        "# Figure captions and statistical definitions", "",
        "Stability panels show frame maxima of absolute LTR, roll, sideslip and yaw rate. Fuel and speed panels show total fuel per valid interval, per-truck FC and planned average velocity (m/s). Red lines indicate medians and green lines means. Boxes span quartiles with 1.5 IQR whiskers. All statistics use all finite observations. Both average velocity plots show the same random sample of up to 800 points per method and payload case, drawn without replacement (seed 42). Other panels show all finite observations.",
        "Payload cases are categorical labels. Methods use fixed colors and markers. Deterministic jitter affects horizontal placement only. Nonfinite or missing values are omitted. Adjacent boxes are separated by fixed offsets and reduced widths so neighboring boxes do not overlap.",
        "Open-loop safety, center-road-departure, comfort and average-velocity metrics use saved future-node records. Closed-loop stability and fuel metrics use saved paired execution-frame records. Latency metrics use saved open-loop planner-call records. Mean-latency and P95-latency PDFs share the same planner-call distribution with summary statistics reported in the table.",
        "The PDF set corresponds to the current main table: CFR, Non-curved CFR, Intertruck CFR, Center RDFR, longitudinal jerk RMS, lateral jerk RMS, average velocity, yaw rate, sideslip, roll angle, LTR, CSVFR, total fuel, per-truck FC, mean/P95 latency and mean/P95 latency w/o JTP. The latter subtract synchronized JTP projection time per OL planner call before aggregation; anchors, inference, selection and other runtime processing remain included. Legacy or mixed timing groups are unavailable.",
    ]
    (output_dir / "figure_captions.md").write_text("\n\n".join(notes) + "\n", encoding="utf-8")
    audits = {p.stem.removesuffix(".qa"): json.loads(p.read_text(encoding="utf-8"))
              for p in sorted((output_dir / "figures").glob("*.qa.json")) if p.stem.removesuffix(".qa") in METRIC_PANELS}
    (output_dir / "figure_quality_report.json").write_text(
        json.dumps({"figures": audits, "statistical_definitions": "figure_captions.md",
                    "completeness": "PDF-only metric boxplots regenerated from saved results."},
                   indent=2), encoding="utf-8")
