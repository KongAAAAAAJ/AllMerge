"""Compare paired profile_latency runs and independent A1 diagnostics."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .reporting import write_csv


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def stats(rows, key):
    values = np.asarray([float(r[key]) for r in rows])
    p50,p95,p99 = np.percentile(values,[50,95,99])
    return dict(n=len(values),mean=float(values.mean()),p50=float(p50),p95=float(p95),
                p99=float(p99),std=float(values.std()),over_100_pct=float(np.mean(values>100)*100))


def compare(root):
    stages = read(root/'consistency/a1_stages.csv')
    checks = read(root/'consistency/planner_checks.csv')
    candidates = read(root/'consistency/candidate_checks.csv')
    metadata = json.loads((root/'optimized/benchmark.json').read_text())
    sets = ('baseline','optimized')
    labels = {'trace_k2_fuel':'K2-Fuel','trace_k2_vt_cpfm':'K2+VT-CPFM','transfuser_ar':'TransFuser-AR'}
    report, modules, anchors, raw = {}, [], [], {}
    paired = []
    for method in labels:
        for size in (1,3):
            key = f'{method}_b{size}'
            calls = [read(root/v/key/'calls.csv') for v in sets]
            profiles = [read(root/v/(key+'.csv')) for v in sets]
            for group in (calls,profiles):
                ids = [[(r['reference_sha256'],r.get('repeat')) for r in rows] for rows in group]
                if ids[0]!=ids[1] or len(set(ids[0]))!=len(ids[0]):
                    raise ValueError('Unpaired samples '+key)
            p,q = [np.load(root/v/key/'poses.npy') for v in sets]
            np.testing.assert_allclose(p,q,atol=1e-4,rtol=1e-5)
            paired.append(dict(method=method,batch=size,frames=len(p),max_abs_pose_error=float(abs(p-q).max())))
            report[key] = {}
            for version,rows in zip(sets,calls):
                report[key][version] = {k:stats(rows,k) for k in
                    ('total','planning_latency_without_jtp_ms','jtp_latency_ms')}
                raw[key,version] = np.array([float(r['total']) for r in rows])
            for field in list(profiles[0][0])[list(profiles[0][0]).index('profiled_total'):]:
                add_pair(modules,key,field,profiles,'profiled_total')
    for size in (1,3):
        groups = [[r for r in stages if r['version']==v and int(r['batch'])==size] for v in sets]
        for field in list(stages[0])[list(stages[0]).index('transfer'):]:
            add_pair(anchors,f'A1_b{size}',field,groups,'total')
    write_csv(root/'consistency/pose_comparison.csv',paired)
    write_csv(root/'module_latency_comparison.csv',modules)
    write_csv(root/'a1_latency_breakdown.csv',anchors)
    (root/'latency_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    lines = ['# A1 online planning latency','',
             f"{metadata['gpu']}, {metadata['case']}, {metadata['frames']} expert frames, "
             f"{metadata['warmup']} warmup calls and {metadata['rounds']} measured passes per model and batch. "
             'B1 plans the lead truck alone. B3 plans all three trucks together. Times are milliseconds.',
             '', '| Planner | Batch | Before mean | After mean | Before P95 | After P95 | After >100 ms | Speedup |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, data in report.items():
        old,new = [data[v]['total'] for v in sets]
        lines.append(f"| {labels[key[:-3]]} | {key[-1]} | {old['mean']:.2f} | {new['mean']:.2f} | {old['p95']:.2f} | {new['p95']:.2f} | {new['over_100_pct']:.1f}% | {old['mean']/new['mean']:.2f}x |")
    lines += ['', '## TRACE K2-Fuel module means', '',
              '| Module | Before B1 | After B1 | Before B3 | After B3 |','|---|---:|---:|---:|---:|']
    for r in modules:
        if r['key']=='trace_k2_fuel_b1':
            other = next(x for x in modules if x['key']=='trace_k2_fuel_b3' and x['field']==r['field'])
            lines.append(f"| {r['field']} | {r['baseline_mean']:.3f} | {r['optimized_mean']:.3f} | {other['baseline_mean']:.3f} | {other['optimized_mean']:.3f} |")
    lines += ['', '## A1 stage means (ms)', '',
              '| Stage | Before B1 | After B1 | Before B3 | After B3 |','|---|---:|---:|---:|---:|']
    for r in anchors:
        if r['key']=='A1_b1':
            other = next(x for x in anchors if x['key']=='A1_b3' and x['field']==r['field'])
            lines.append(f"| {r['field']} | {r['baseline_mean']:.3f} | {r['optimized_mean']:.3f} | {other['baseline_mean']:.3f} | {other['optimized_mean']:.3f} |")
    lines += ['', 'Module timings use a separate synchronized pass. Extra synchronization affects elapsed time. '
              'The isolated A1 breakdown uses 12 frames spanning all three payloads and four scenes. '
              'Optimized rollout includes dense trajectories. Assembly also includes indexing and validation.',
              '',f"All {len(candidates)} vehicle samples matched ordered candidate indices and masks. "
              f"Maximum absolute differences for controls and dense trajectories were "
              f"{max(float(r['controls_max_error']) for r in candidates):.8g} and "
              f"{max(float(r['dense_max_error']) for r in candidates):.8g}.",
              '',f"All {len(checks)} paired planner checks matched modes, JTP status, constraint flags and safety flags. "
              f"Maximum pose difference over all paired benchmark runs was {max(r['max_abs_pose_error'] for r in paired):.8g}.",
              '', 'The baseline overlapped a short smoke test and CPU validation during part of the run. '
              'GPU scheduling and load fluctuations can affect comparisons. No hard real-time guarantee is inferred.',
              '', 'Use latency_summary.json for pooled statistics from calls.csv. The original baseline summary.json '
              'and per-frame module CSVs use the first pass for their uninstrumented reference columns.']
    (root/'performance_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for name,rows,key in [('a1_stages',anchors,'A1_b1'),('trace_modules',modules,'trace_k2_fuel_b1')]:
        selected = [r for r in rows if r['key']==key and r['field'] not in ('total','profiled_total')]
        bars(root,name,[r['field'] for r in selected],[[r[v+'_mean'] for r in selected] for v in sets])
    bars(root,'batch_latency',list(report),[[r[v]['total']['mean'] for r in report.values()] for v in sets])
    bars(root,'mean_p95',[labels[m]+' '+s for m in labels for s in ('mean','p95')],
         [[report[m+'_b1'][v]['total'][s] for m in labels for s in ('mean','p95')] for v in sets])
    fig,ax = plt.subplots(figsize=(8,4),layout='constrained')
    ax.boxplot([raw[m+'_b1',v] for m in labels for v in sets],showfliers=True,
               flierprops=dict(markersize=2))
    ax.set_xticks(range(1,7),[labels[m]+'\n'+v for m in labels for v in sets],fontsize=8)
    ax.axhline(100,color='#b83636',ls='--',label='100 ms')
    ax.set_ylabel('Single-vehicle latency (ms)')
    ax.legend()
    save(fig,root,'single_vehicle_latency')


def add_pair(table,key,field,groups,total):
    row = dict(key=key,field=field)
    for version,group in zip(('baseline','optimized'),groups):
        result = stats(group,field)
        result['share_pct'] = 100*result['mean']/stats(group,total)['mean']
        row.update({version+'_'+k:v for k,v in result.items()})
    row['speedup'] = row['baseline_mean']/row['optimized_mean'] if row['optimized_mean'] else None
    table.append(row)


def bars(root,name,labels,values):
    fig,ax = plt.subplots(figsize=(8,max(3,len(labels)*.46)),layout='constrained')
    y = np.arange(len(labels))
    for i,(label,color) in enumerate([('Baseline','#386695'),('Optimized','#db7c29')]):
        ax.barh(y+(i-.5)*.36,values[i],.36,label=label,color=color)
    ax.set_yticks(y,labels)
    ax.set_xlabel('Time (ms)')
    ax.legend(loc='lower right',bbox_to_anchor=(1,1),ncol=2)
    save(fig,root,name)


def save(fig,root,name):
    for ext in ('png','pdf'):
        fig.savefig(root/(name+'.'+ext),dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    compare(parser.parse_args().root)
