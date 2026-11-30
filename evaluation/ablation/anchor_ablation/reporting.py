from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np


PAPER_METRIC_KEYS = (
    'anchor_minade_m', 'anchor_safe_ratio_pct', 'anchor_safe_score',
    'trajectory_diversity_m', 'control_diversity_normalized',
    'planning_minade_m', 'planning_safe_ratio_pct', 'planning_safe_score',
    'anchor_generation_w1_m', 'generated_diversity_m', 'top3_mean_safe_score',
)


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return value.detach().cpu().tolist()
    raise TypeError(f"Cannot JSON serialize {type(value).__name__}")


def _clean(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False, default=_json_default)
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return value


def write_csv(path: Path, rows: Sequence[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _clean(row.get(key)) for key in fields})


def _mean(rows, key):
    values = []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            values.append(number)
    return float(np.mean(values)) if values else None


def summarize(anchor_rows: Sequence[dict], planning_rows: Sequence[dict],
              methods: Sequence[str] = ('A0', 'A1', 'A2')):
    output = []
    for method in methods:
        anchors = [row for row in anchor_rows if row['method'] == method]
        plans = [row for row in planning_rows if row['method'] == method]
        row = {'method': method}
        for key in PAPER_METRIC_KEYS:
            records = anchors if key in PAPER_METRIC_KEYS[:5] else plans
            source = {'anchor_safe_ratio_pct': 'safe_ratio',
                      'planning_safe_ratio_pct': 'planning_safe_ratio'}.get(key, key)
            value = _mean(records, source)
            row[key] = value * 100 if key.endswith('ratio_pct') and value is not None else value
        row.update(num_anchor_scenes=len(anchors), num_planning_runs=len(plans))
        output.append(row)
    return output


def write_latex_table(path: Path, summary: Sequence[dict]):
    labels = ('minADE', 'Safe Ratio', 'Safe Score', 'Trajectory Div.', 'Control Div.',
              'minADE', 'Safe Ratio', 'Safe Score', 'Anchor--Gen. W1', 'Generated Div.', 'Top-3 Safe Score')
    units = ('m', r'\%', '-', 'm', '-', 'm', r'\%', '-', 'm', 'm', '-')
    down = {0, 5, 8}
    columns = [r'\shortstack{\textbf{' + label + r'}\\(' + unit + ')$' +
               (r'\downarrow' if index in down else r'\uparrow') + '$}'
               for index, (label, unit) in enumerate(zip(labels, units))]
    lines = [r'\begin{table*}[!t]', r'\centering',
             r'\caption{Adaptive Anchor Ablation Results}', r'\label{tab:anchor_ablation}',
             r'\renewcommand{\arraystretch}{1.15}', r'\setlength{\tabcolsep}{3pt}',
             r'\begin{tabular}{@{}lccccccccccc@{}}', r'\hline',
             r' & \multicolumn{5}{c}{\textbf{Anchor Quality}} & \multicolumn{6}{c}{\textbf{Planning Performance}} \\',
             r'\cline{2-6} \cline{7-12}',
             r'\textbf{Method} & ' + ' & '.join(columns) + r' \\', r'\hline']
    names = {'A0': 'Fixed Anchors', 'A1': 'Dynamic Anchors',
             'A2': 'Kinematic Adaptive', 'A3': 'Dynamics-aware Adaptive'}
    for row in summary:
        values = [f"{float(row[key]):.3f}" if row[key] is not None and math.isfinite(float(row[key]))
                  else '--' for key in PAPER_METRIC_KEYS]
        lines.append(names[row['method']] + ' & ' + ' & '.join(values) + r' \\')
    lines.extend([r'\hline', r'\end{tabular}', r'\end{table*}'])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default) + "\n",
                    encoding="utf-8")
