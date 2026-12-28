"""Task-conditioned selection, tables and vector publication figures."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import visualization as viz
from .metrics import summarize
from .runner import write_csv, save_json
from ..paper_style import paper_style

ORDER = dict(straight=('task_lateral_m','task_entry_spread_s'),
             curved=('task_lateral_m','task_entry_spread_s'),
             merge_in=('task_velocity_mps','task_entry_spread_s'),
             merge_out=('task_entry_spread_s','task_velocity_mps'))


def reason(r):
    for k in ('change_required','final_platoon_safe','final_task_feasible','final_entry_s','common_reference'):
        if not r[k]:
            return 'failed_'+k
    if r['task_modes']<2:
        return 'insufficient_task_modes'
    return 'eligible' if r['dar'] else 'no_distinct_pair'


def choose(groups, cfg):
    ranked, main, extra = [], [], []
    for scenario, group in groups.items():
        for r in group:
            r['reason'] = reason(r)
        def order(r):
            return (r['reason']!='eligible', scenario=='straight' and not r['task_entry_spread_s'],
                    *(-r[k] if r[k] is not None else np.inf for k in (*ORDER[scenario],'task_ratio')),
                    int(r['sample_index']),r['vehicle_index'])
        group.sort(key=order)
        for rank,r in enumerate(group,1):
            r['rank']=rank
        ranked.extend(group)
        main.append(group[0] if group and group[0]['reason']=='eligible' else None)
    if all(r and r['vehicle_index']==0 for r in main):
        options=[]
        for i,(scenario,group) in enumerate(groups.items()):
            field=ORDER[scenario][0]
            best=main[i][field]
            for r in group:
                if r['reason']!='eligible' or not r['vehicle_index']:
                    continue
                if scenario=='straight' and main[i]['task_entry_spread_s'] and not r['task_entry_spread_s']:
                    continue
                ratio=r[field]/best if best else 1
                if ratio>=cfg['selection']['follower_quality_ratio']:
                    options.append((1-ratio,r['rank'],i,r))
        if options:
            _,_,i,r=min(options)
            main[i]=r
    used=[{r['episode_index']} if r else set() for r in main]
    for _ in range(cfg['extra_cases_per_scenario']):
        page=[]
        for seen,group in zip(used,groups.values()):
            r=next((x for x in group if x['reason']=='eligible' and x['episode_index'] not in seen),None)
            if r:
                seen.add(r['episode_index'])
            page.append(r)
        extra.append(page)
    return ranked,main,extra


def aggregate(group):
    result=summarize(group)
    for key in ('task_trajectory_m','task_lateral_m','task_velocity_mps','task_entry_spread_s'):
        values=[r[key] for r in group if r[key] is not None]
        result['mean_'+key]=float(np.mean(values)) if values else None
        result['n_'+key]=len(values)
    valid=sum(r['valid_modes'] for r in group)
    count=sum(r['task_modes'] for r in group)
    frames={r['archive_index'] for r in group if r['dar']}
    return dict(result,task_modes=count,task_feasible_pct=100*count/valid if valid else None,
                dar_count=sum(r['dar'] for r in group),dar_pct=100*np.mean([r['dar'] for r in group]),
                frame_dar_pct=100*len(frames)/result['frames'])


def tables(out,groups,cfg):
    stats,subset,sensitivity,paper=[],[],[],[]
    tex=[r'\begin{table*}[t]',r'\centering',r'\caption{Multimodal planning quality of TRACE}',
         r'\label{tab:trace_multimodal}',r'\small',r'\begin{tabular}{lrrrrr}',r'\toprule',
         r'Scenario & Traj. div. (m) & Velocity div. (m/s) & Anchor--Gen. $W_1$ (m) & Task-feasible (\%) & DAR (\%) \\',
         r'\midrule']
    keys=('mean_trajectory_m','mean_velocity_mps','mean_anchor_generation_w1_m','task_feasible_pct','dar_pct')
    for case,scenes in groups.items():
        tex.append(r'\multicolumn{6}{l}{'+case.replace('_',r'\_')+r'} \\')
        for scenario,group in list(scenes.items())+[('overall',sum(scenes.values(),[]))]:
            if not group:
                continue
            label=dict(physical_case=case,scenario=scenario)
            stats.append(dict(label,**aggregate(group)))
            changed=[r for r in group if r['change_required']]
            if changed:
                subset.append(dict(label,**aggregate(changed)))
            for i,(dx,dv) in enumerate(cfg['diversity']['sensitivity_thresholds']):
                count=sum(r[f'dar_{i}'] for r in group)
                sensitivity.append(dict(label,distance_m=dx,velocity_mps=dv,vehicles=len(group),
                                        dar_count=count,dar_pct=100*count/len(group)))
            cells={k:('--' if stats[-1][k] is None else format(stats[-1][k],'.2f' if k.endswith('pct') else '.3f')) for k in keys}
            paper.append(dict(label,**cells))
            tex.append(' & '.join([scenario.replace('_','-').capitalize(),*cells.values()])+r' \\')
    tex.extend([r'\bottomrule',r'\end{tabular}',r'\par\smallskip',r'\begin{minipage}{0.94\textwidth}\footnotesize',
                'Diversity and matching use all valid nominal modes. Task feasibility includes conditional environmental safety, stability, controls and navigation. DAR is the percentage of individual truck plans with a distinct task-feasible pair.',
                r'\end{minipage}',r'\end{table*}'])
    folder=out/'metrics'
    write_csv(folder/'scenario_metrics.csv',stats)
    write_csv(folder/'lane_change_subset_metrics.csv',subset)
    write_csv(folder/'dar_sensitivity.csv',sensitivity)
    write_csv(folder/'feasible_diversity_metrics.csv',[{k:v for k,v in r.items() if 'task' in k or k in ('physical_case','scenario','vehicles')} for r in stats])
    save_json(folder/'multimodal_summary.json',dict(statistics=stats,change_required=subset,sensitivity=sensitivity))
    write_csv(out/'tables/multimodal_quality_table.csv',paper)
    (out/'tables/multimodal_quality_table.tex').write_text('\n'.join(tex)+'\n',encoding='utf8')
    return stats


@paper_style
def render(path,pages,data,style,extra=False, *, individual=False, by_load=False):
    with PdfPages(path,metadata={'CreationDate':None,'Title':'TRACE task feasibility and diversity'}) as pdf:
        for page,(case,scenes,picks) in enumerate(pages,1):
            # Preserve the four-row paper layout's physical panel size and margins.
            rows=len(picks)
            pitch=(.91-.069)*(1+.61)/(4+3*.61)
            scale=1-(4-rows)*pitch
            fig=plt.figure(figsize=(style['width_mm']/25.4,style['height_mm']*scale/25.4))
            grid=fig.add_gridspec(rows,3,width_ratios=[1.8,1,1],left=.025,right=.982,
                                 top=1-.09/scale,bottom=.069/scale,hspace=.61,wspace=.44)
            nominal=False
            for j,(scene,r) in enumerate(zip(scenes,picks)):
                bev,lat,speed=[fig.add_subplot(grid[j,k]) for k in range(3)]
                box=bev.get_position()
                title=('' if individual else f'({chr(97+j)})  ')+viz.SCENARIO_LABELS[scene]
                if r is None:
                    for ax in (bev,lat,speed):
                        ax.set_axis_off()
                    bev.text(.1,.5,'No qualifying case',fontsize=8)
                else:
                    if extra and by_load:
                        title+=f"   ·   {r['physical_case'].split('_')[0]}"
                    title+=f"   ·   Truck {r['vehicle_index']+1}"
                    if extra:
                        title+=f"   ·   Sample {r.get('sample_label', r['archive_index'])}"
                    archive = data[r['physical_case']] if by_load else data
                    nominal |= viz.draw_row(bev,speed,archive,r,lateral=lat,style_cfg=style)
                    for ax,ylabel in [(lat,'Lateral offset (m)'),(speed,'Longitudinal velocity (m/s)')]:
                        ax.set_xlim(0,4+style.get('endpoint_padding_s', 0))
                        ax.set_xticks(range(5))
                        ax.locator_params(axis='y',nbins=4)
                        ax.tick_params(labelsize=7,length=2,pad=2)
                        ax.set_xlabel('Prediction time (s)',fontsize=7,labelpad=1)
                        ax.set_ylabel(ylabel,fontsize=7)
                        ax.yaxis.set_label_coords(-.24,.5)
                        ax.set_axisbelow(True)
                        ax.grid(color='#dee3e9',lw=.4)
                    fig.text(box.x0+box.width/2,box.y0-.015/scale,
                             f"Valid modes: {r['valid_modes']}    |    Feasible modes: {r['task_modes']}/{r['valid_modes']}",
                             ha='center',fontsize=8)
                fig.text(box.x0,box.y1+.008/scale,title,fontsize=8.5,fontweight='bold')
            handles=[Line2D([],[],color=viz.SAFE,label='Feasible candidate'),
                     Line2D([],[],color=viz.UNSAFE,ls='--',label='Infeasible candidate'),
                     Line2D([],[],color=viz.BLUE,lw=1.8,label='Final selected')]
            if nominal:
                handles.append(Line2D([],[],color=viz.BLUE,ls='--',label='Nominal'))
            handles.extend([Patch(fc=viz.EGO,label='Ego truck'),Patch(fc=viz.ORANGE,label='Platoon members'),
                            Patch(fc=viz.TRAFFIC,label='Traffic'),
                            Line2D([],[],marker=(5,1),ms=6,mfc='none',mec='#202b35',ls='',label='Target')])
            fig.legend(handles=handles,ncol=len(handles),loc='upper center',frameon=False,fontsize=7.2,
                       columnspacing=.85,handlelength=1.45,handletextpad=.35)
            if not individual and (extra or len(pages)>1):
                fig.text(.5,.008/scale,f'{case}   /   {page} of {len(pages)}',ha='center',fontsize=7)
            pdf.savefig(fig)
            plt.close(fig)


def publish(out,rows,data,meta,cfg):
    groups={case:{s:[] for s in meta['settings']['scenarios']} for case in meta['settings']['physical_cases']}
    for r in rows:
        groups[r['physical_case']][r['scenario']].append(r)
    stats=tables(out,groups,cfg)
    ranked,main,extra=[],[],[]
    for case,scenes in groups.items():
        ranking,picks,pages=choose(scenes,cfg)
        ranked.extend(ranking)
        main.append((case,list(scenes),picks))
        extra.extend((case,list(scenes),page) for page in pages)
    dest=out/'selection'
    write_csv(dest/'case_ranking.csv',ranked)
    lines=['# TRACE V2 task feasibility and diversity','',
           'All valid modes enter generation statistics. Screening and ranking use only task-feasible modes. '
           'Environmental checks use the communicated intentions at each selection step. '
           'The unit of DAR is a truck plan. Adjacent windows overlap.','',
           '| Load / scenario | Plans | Task-feasible | DAR | Frame DAR |','|---|---:|---:|---:|---:|']
    for r in stats:
        lines.append(f"| {r['physical_case']} / {r['scenario']} | {r['vehicles']} | {r['task_feasible_pct']:.2f}% | {r['dar_pct']:.2f}% | {r['frame_dar_pct']:.2f}% |")
    for suffix,pages in [('',main),('_extra',extra)]:
        if not pages:
            continue
        result=[]
        for num,(case,scenes,picks) in enumerate(pages,1):
            result.append(dict(page=num,physical_case=case,scenarios=scenes,selected=picks,
                               missing=[s for s,r in zip(scenes,picks) if not r]))
            lines.extend(['',f"## {'Supplement' if suffix else 'Main'} {num}",''])
            for scene,r in zip(scenes,picks):
                lines.append(f"- {scene} — sample {r['archive_index']}, truck {r['vehicle_index']+1}, rank {r['rank']}" if r else f'- {scene} — unavailable')
            if not suffix and all(r and not r['vehicle_index'] for r in picks):
                lines.append('No qualifying follower within the quality tolerance.')
        save_json(dest/f'selected_cases{suffix}.json',result)
        render(out/f'figures/multimodal_planning{suffix}.pdf',pages,data,cfg['visualization'],bool(suffix))
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
