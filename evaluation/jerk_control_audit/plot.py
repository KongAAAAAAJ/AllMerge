"""Render stage and representative signal plots from an existing audit only."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from .metrics import signals,DT


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-dir',default='G:/all_merge/outputs/compare/jerk_control_audit_v1');p.add_argument('--top-k',type=int,default=3)
    args=p.parse_args(argv)
    if args.top_k<1:raise ValueError('Positive top-k required')
    root=Path(args.input_dir);meta=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if meta['protocol']!='jerk_control_smoothness_audit_v1':raise ValueError('Wrong audit protocol')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=root/'figures';out.mkdir(exist_ok=True)
    with (root/'stage_summary.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    stages=['expert_truth','constant_hold','constant_zero','anchor_selected_mode','diffusion_selected','fuel_zero_local_rescore','jtp_final']
    names=['Expert','Hold','Zero','Anchor','Diffusion','Fuel=0*','JTP']
    methods=list(meta['methods']); lookup={(r['method'],r['stage']):r for r in rows}
    fig,axes=plt.subplots(2,2,figsize=(11,6),constrained_layout=True)
    for ax,field,unit in zip(axes.flat,['position_jerk_lon_rms','position_jerk_lat_rms','command_rate_lon_rms','command_rate_lat_rms'],['Longitudinal jerk (m/s³)','Lateral jerk (m/s³)','Acceleration command rate (m/s³)','Steering command rate (rad/s)']):
        for i,m in enumerate(methods):
            v=[float(lookup[m,s][field]) if lookup.get((m,s),{}).get(field) else np.nan for s in stages]
            ax.bar(np.arange(len(stages))+(i-.5)*.36,v,.36,label=m.replace('trace_',''))
        ax.set_xticks(np.arange(len(stages)),names,rotation=25,ha='right');ax.set_ylabel(unit);ax.grid(axis='y',alpha=.2)
    axes[0,0].legend();fig.suptitle('Paired smoothness stages (*local re-score only)');fig.savefig(out/'stage_comparison.png',dpi=180);plt.close(fig)
    with (root/'paired_stage_changes.csv').open(encoding='utf-8-sig') as f:pairs=list(csv.DictReader(f))
    for method in methods:
        pool=sorted([r for r in pairs if r['method']==method],key=lambda r:float(r['jtp_position_jerk_lon_rms'])**2+float(r['jtp_position_jerk_lat_rms'])**2,reverse=True)
        chosen=[];seen=set()
        for r in pool:
            if r['sample_index'] in seen:continue
            seen.add(r['sample_index']);chosen.append(r)
            if len(chosen)>=args.top_k:break
        for r in chosen:
            i=int(r['ego_index']);idx=int(r['sample_index'])
            with np.load(root/'raw'/method/f'sample_{idx:06d}.npz',allow_pickle=False) as z:
                k=int(z['selected_mode'][i]);b=int(z['fuel_zero_mode'][i]);prev=z['previous_u'][i]
                stages_data=[('Anchor',z['anchor_pose'][i,k],z['anchor_states'][i,k],z['anchor_u'][i,k]),('Diffusion',z['diffusion_pose'][i,k],z['diffusion_states'][i,k],z['diffusion_u'][i,k]),('JTP',z['final_pose'][i],z['final_states'][i],z['final_u'][i]),('Fuel=0 local',z['diffusion_pose'][i,b],z['diffusion_states'][i,b],z['diffusion_u'][i,b]),('Expert',z['expert_pose'][i],z['expert_states'][i],None)]
                fig,ax=plt.subplots(3,2,figsize=(10,8),sharex=True,constrained_layout=True)
                for label,pose,states,u in stages_data:
                    sig=signals(pose,states,u,prev if u is not None else None)
                    if u is not None:
                        t=np.arange(len(u))*DT;ax[0,0].plot(t,u[:,0],label=label);ax[0,1].plot(t,u[:,1],label=label)
                        t=np.arange(1,len(u))*DT;ax[1,0].plot(t,sig['command_rate'][:,0]);ax[1,1].plot(t,sig['command_rate'][:,1])
                    t=np.arange(3,len(pose))*DT;ax[2,0].plot(t,sig['position_jerk'][:,0]);ax[2,1].plot(t,sig['position_jerk'][:,1])
                for a,l in zip(ax.flat,['Acceleration command (m/s²)','Steering command (rad)','Command rate (m/s³)','Steering rate (rad/s)','Position lon. jerk (m/s³)','Position lat. jerk (m/s³)']):a.set_ylabel(l);a.grid(alpha=.2)
                ax[0,0].legend(fontsize=8);ax[2,0].set_xlabel('Time (s)');ax[2,1].set_xlabel('Time (s)');fig.suptitle(f'{method}, sample {idx}, truck {i}, {r["physical_case"]}/{r["scenario"]}');fig.savefig(out/f'{method}_{idx:06d}_ego{i}.png',dpi=180);plt.close(fig)
    print(f'[FIGURES DONE] {out}')
if __name__=='__main__':main()
