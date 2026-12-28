"""Reconstruct TRACE candidate priorities and measure feasibility using V2 CSVs only."""
import math
from collections import Counter

import numpy as np

from .offline import (DIVERSITY, KS, SOURCE_VERSION, flag, inputs, plan_groups,
                      shared_metrics, summaries as checked_summaries)
from .runner import save_json, write_csv

VERSION = 'trace_multimodal_v3'
SCORES = ('candidate_violation_count', 'candidate_violation_severity', 'candidate_efficiency_score')
RANK_RULE = ('Repeated selection over valid modes with fixed online efficiency. Safe first, '
             'otherwise minimum violation count then severity within tolerance of the minimum. '
             'Maximize efficiency, breaking ties by lowest original mode index.')


def rank_modes(valid, count, severity, efficiency, tolerance):
    """Return original zero-based indices. No offline labels enter the ordering."""
    remaining = [i for i, ok in enumerate(valid) if ok]
    order = []
    while remaining:
        fewest = min(count[i] for i in remaining)
        pool = [i for i in remaining if count[i] == fewest]
        if fewest:
            # Match the FP32 addition in candidate_scoring.py. Re-form the pool
            # after each pick, since pairwise tolerance is not transitive.
            limit = np.float32(min(severity[i] for i in pool)) + np.float32(tolerance)
            pool = [i for i in pool if severity[i] <= limit]
        winner = max(pool, key=lambda i: (efficiency[i], -i))
        order.append(winner)
        remaining.remove(winner)
    return order


def score_plan(plan, modes, tolerance):
    """Validate a single truck's nominal choice before looking up task feasibility."""
    modes.sort(key=lambda r: int(r['mode_index']))
    valid = [flag(r['valid']) for r in modes]
    count = [int(r['candidate_violation_count']) for r in modes]
    severity = [float(r['candidate_violation_severity']) for r in modes]
    efficiency = [float(r['candidate_efficiency_score']) for r in modes]
    for i, r in enumerate(modes):
        if flag(r['candidate_safe_mask']) != (valid[i] and count[i] == 0):
            raise ValueError(f'Inconsistent online safety mask for mode {i}')
        if valid[i] and (count[i] < 0 or not math.isfinite(severity[i]) or not math.isfinite(efficiency[i])):
            raise ValueError(f'Invalid online scores for mode {i}')
    order = rank_modes(valid, count, severity, efficiency, tolerance)
    selected = [i for i, r in enumerate(modes) if flag(r['selected'])]
    if not order or order[0] != int(plan['selected_mode']) or selected != order[:1]:
        raise ValueError(f"Top-1 mismatch: reconstructed {order[:1]}, selected {selected}, "
                         f"sample selected_mode {plan['selected_mode']}")

    ranks = {mode: rank for rank, mode in enumerate(order, 1)}
    for i, r in enumerate(modes):
        r['rank'] = ranks.get(i)
    feasible = [flag(r['task_feasible']) for r in modes]
    if (len(order) != int(plan['valid_modes']) or sum(feasible) != int(plan['task_modes'])
            or any(ok and not valid[i] for i, ok in enumerate(feasible))):
        raise ValueError('V2 valid or task-feasible counts inconsistent')
    first = next((ranks[i] for i in order if feasible[i]), None)
    hits = {f'fr_at_{k}': first is not None and first <= k for k in KS}
    if hits['fr_at_10'] != any(feasible) or hits['fr_at_1'] != feasible[order[0]]:
        raise ValueError('Inconsistent feasibility hits')
    final = flag(plan['final_task_feasible'])
    plan.update(valid_modes=len(order), task_modes=sum(feasible), dar=flag(plan['dar']),
                nominal_internal_collision=flag(modes[order[0]]['internal_collision']),
                final_internal_collision=flag(plan.pop('selected_internal_collision')),
                final_task_feasible=final, first_feasible_rank=first, **hits,
                nominal_to_final_gain=final and not hits['fr_at_1'],
                nominal_to_final_loss=hits['fr_at_1'] and not final)
    for k in (3, 5):
        plan[f'top_{k}_feasible_ratio'] = sum(feasible[i] for i in order[:k]) / min(k, len(order))
    for key in DIVERSITY:
        plan[key] = float(plan[key]) if plan[key] else None


def evaluate(folder, meta, tolerance):
    fields = ('selected_mode', 'final_task_feasible', 'selected_internal_collision',
              'jtp_status', 'projection_delta_m')
    mode_fields = ('selected', 'candidate_safe_mask') + SCORES + ('task_feasible', 'internal_collision')
    plans, rankings = [], []
    for plan, modes in plan_groups(folder, meta['frames'], fields, mode_fields):
        idx = plan['archive_index'], plan['vehicle_index']
        plans.append(plan)
        try:
            score_plan(plan, modes, tolerance)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Frame {idx[0]}, truck index {idx[1]}: {exc}') from exc
        rankings.extend(sorted(modes, key=lambda r: r['rank'] or 11))
    return plans, rankings


def aggregate(case, scene, plans):
    result = shared_metrics(case, scene, plans)
    n = len(plans)
    for k in (3, 5):
        name = f'top_{k}_feasible_ratio'
        result[name+'_pct'] = 100*sum(r[name] for r in plans)/n
    histogram = Counter(r['first_feasible_rank'] for r in plans)
    for i in range(1, 11):
        result[f'first_rank_{i}_count'] = histogram[i]
    result.update(no_feasible_count=histogram[None], no_feasible_pct=100*histogram[None]/n,
                  frame_dar_pct=result.pop('frame_dar_pct'),
                  coverage_gap_pp=100*(result['fr_at_10_count']-result['fr_at_1_count'])/n,
                  nominal_to_final_gain=sum(r['nominal_to_final_gain'] for r in plans),
                  nominal_to_final_loss=sum(r['nominal_to_final_loss'] for r in plans))
    return result


def summaries(plans, settings, path):
    return checked_summaries(plans, settings, path, aggregate)


def run(config, args):
    from .v3_report import publish

    src, out, source, hashes = inputs(config, args, 'v3')
    meta = source['inference']
    tolerance = float(meta['actual_scoring']['severity_tie_tolerance'])
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Invalid V2 severity tie tolerance')
    plans, rankings = evaluate(src/'metrics', meta, tolerance)
    stats = summaries(plans, meta['settings'], src/'metrics/scenario_metrics.csv')
    info = dict(protocol=VERSION, source=str(src), source_sha256=hashes,
                archive_sha256=meta['archive_sha256'], smoke=meta['smoke'], frames=meta['frames'],
                vehicles=len(plans), candidates=len(rankings), top1_matches=len(plans),
                ranking=RANK_RULE, severity_tie_tolerance=tolerance, k=KS,
                task=source['task'], dar=source['dar'], diversity=source['settings']['diversity'])
    for sub in ('metrics', 'tables'):
        (out/sub).mkdir(parents=True, exist_ok=True)
    write_csv(out/'metrics/candidate_rankings.csv', rankings)
    write_csv(out/'metrics/sample_metrics.csv', plans)
    write_csv(out/'metrics/scenario_summary.csv', stats)
    publish(out, stats, info, plans)
    save_json(out/'manifest.json', info)
    print(f'V3 complete: {len(plans)} verified Top-1 choices, {len(rankings)} candidates, {out}')
