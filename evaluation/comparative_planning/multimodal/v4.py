"""V4 feasible candidate coverage. Each truck contributes one unranked set of ten."""
from collections import Counter

from .offline import DIVERSITY, KS, flag, inputs, plan_groups, shared_metrics, summaries
from .runner import save_json, write_csv

VERSION = 'trace_multimodal_v4'
COUNTS = range(11)


def evaluate(folder, frames):
    plans = []
    for plan, modes in plan_groups(folder, frames):
        valid = sum(flag(r['valid']) for r in modes)
        count = sum(flag(r['valid']) and flag(r['task_feasible']) for r in modes)
        dar = flag(plan['dar'])
        if valid != int(plan['valid_modes']) or count != int(plan['task_modes']) or (dar and count < 2):
            raise ValueError(f"Inconsistent V2 counts or DAR at frame {plan['archive_index']}, "
                             f"truck index {plan['vehicle_index']}")
        plan.update(valid_modes=valid, task_modes=count, dar=dar,
                    final_task_feasible=flag(plan['final_task_feasible']))
        for k in KS:
            plan[f'fr_at_{k}'] = count >= k
        for key in DIVERSITY:
            plan[key] = float(plan[key]) if plan[key] else None
        plans.append(plan)
    return plans


def aggregate(case, scene, plans):
    row = shared_metrics(case, scene, plans)
    row['mean_task_modes'] = row['task_modes']/len(plans)
    histogram = Counter(p['task_modes'] for p in plans)
    for i in COUNTS:
        row[f'exact_{i}_count'] = histogram[i]
        row[f'exact_{i}_pct'] = 100*histogram[i]/len(plans)
    for k in KS:
        if row[f'fr_at_{k}_count'] != sum(histogram[i] for i in COUNTS if i >= k):
            raise ValueError(f'FR@{k} disagrees with the histogram for {case}/{scene}')
    return row


def distribution(stats):
    for r in stats:
        for i in COUNTS:
            yield dict(physical_case=r['physical_case'], scenario=r['scenario'],
                       feasible_candidates=i, plans=r[f'exact_{i}_count'],
                       total_plans=r['vehicles'], pct=r[f'exact_{i}_pct'])


def run(config, args):
    from .v4_report import publish

    src, out, source, hashes = inputs(config, args, 'v4')
    meta = source['inference']
    plans = evaluate(src/'metrics', meta['frames'])
    stats = summaries(plans, meta['settings'], src/'metrics/scenario_metrics.csv', aggregate)
    info = dict(protocol=VERSION, source=str(src), source_sha256=hashes,
                archive_sha256=meta['archive_sha256'], smoke=meta['smoke'], frames=meta['frames'],
                vehicles=len(plans), candidates=10*len(plans), k=KS,
                fr_definition='Percentage of truck plans with at least K valid task-feasible nominal candidates.',
                task=source['task'], dar=source['dar'], diversity=source['settings']['diversity'])
    for sub in ('metrics', 'tables'):
        (out/sub).mkdir(parents=True, exist_ok=True)
    write_csv(out/'metrics/sample_metrics.csv', plans)
    write_csv(out/'metrics/scenario_summary.csv', stats)
    write_csv(out/'metrics/feasible_count_distribution.csv', distribution(stats))
    publish(out, stats, info)
    save_json(out/'manifest.json', info)
    print(f"V4 complete: {len(plans)} truck plans, {info['candidates']} candidates, {out}")
