"""Paired 4 s fuel prediction validation on the frozen v1_fuel partition.

Fuel-map labels are converted from kg to L once. All table statistics pool
windows; distribution figures use one summary per episode and method.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from highway_env.vehicle.koopman.data.dataset import KoopmanWindowDataset
from highway_env.vehicle.koopman.data.shared_split import load
from highway_env.vehicle.koopman.training.base_train import choose_device
from highway_env.vehicle.koopman.training.neural_train import load_neural, prediction
from highway_env.planner.diffusion.common.fuel import FuelParameters, vt_cpfm_from_states
from highway_env.vehicle.koopman.evaluation.fuel_metrics import COLUMNS, metrics

METHODS = ('K2 + VT-CPFM', 'K2-Fuel (Ours)')
SPEED = ('Low-speed', 'High-speed')
PAYLOAD = ('Light-load', 'Medium-load', 'Heavy-load')
LABELS = {'Low-speed': '60–75 km/h', 'High-speed': '80–90 km/h',
          'Light-load': '0–1750 kg', 'Medium-load': '2625–4375 kg',
          'Heavy-load': '5250–7000 kg'}


def categories(speed_kmh, payload_kg):
    """Group by the episode's nominal initial speed and added payload."""
    speed = SPEED[int(speed_kmh >= 77.5)]
    payload = PAYLOAD[int(payload_kg >= 2187.5) + int(payload_kg >= 4812.5)]
    return speed, payload


def _write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _row(data, mask, method, group):
    return {'group': group, 'model': METHODS[method],
            'episodes': len(np.unique(data['episode'][mask])), 'windows': int(mask.sum()),
            **metrics(data['rate'][mask, method], data['truth_rate'][mask],
                      data['cumulative'][mask, method, -1], data['truth_cumulative'][mask, -1])}


def summarize(data):
    overall_mask = np.ones(len(data['episode']), dtype=bool)
    overall = [_row(data, overall_mask, m, 'Overall') for m in range(2)]
    groups = []
    for field, names in (('speed_group', SPEED), ('payload_group', PAYLOAD)):
        for name in names:
            mask = data[field] == name
            if mask.any():
                groups.extend(_row(data, mask, m, name) for m in range(2))
    episodes = []
    for ep in np.unique(data['episode']):
        mask = data['episode'] == ep
        i = np.flatnonzero(mask)[0]
        for m in range(2):
            episodes.append({'episode': ep, 'speed_group': data['speed_group'][i],
                             'payload_group': data['payload_group'][i], **_row(data, mask, m, 'Episode')})
    return overall, groups, episodes


def _tex_values(row, columns):
    return ' & '.join(('N/A' if not np.isfinite(row[key]) else
                       f'{row[key]:.2f}' if key.endswith('_pct') else f'{row[key]:.6f}')
                      for key in columns)


def write_tables(out, overall, groups):
    end = r' \\'
    lines = [r'\begin{table*}[!t]', r'\centering',
             r'\caption{Overall Fuel Prediction Accuracy of K2-Fuel and VT-CPFM}',
             r'\label{tab:koopman_fuel_validation}', r'\footnotesize',
             r'\renewcommand{\arraystretch}{1.25}', r'\setlength{\tabcolsep}{5pt}',
             r'\begin{tabular}{lcccccc}', r'\hline',
             r'& \multicolumn{3}{c}{Fuel Rate (L/s)} & \multicolumn{3}{c}{Cumulative Fuel (4 s)}' + end,
             r'\cline{2-4}\cline{5-7}',
             r'Model & MAE$\downarrow$ & RMSE$\downarrow$ & MBE & MAE (L)$\downarrow$ & RMSE (L)$\downarrow$ & WAPE (\%)$\downarrow$' + end,
             r'\hline']
    lines.extend(row['model'] + ' & ' + _tex_values(row, COLUMNS) + end for row in overall)
    lines += [r'\hline', r'\end{tabular}', r'\end{table*}']
    (out/'fuel_prediction_validation_table.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    lines = [r'\begin{table*}[!t]', r'\centering',
             r'\caption{Fuel Prediction Accuracy under Speed and Payload Categories}',
             r'\label{tab:fuel_prediction_grouped}', r'\footnotesize',
             r'\renewcommand{\arraystretch}{1.25}', r'\setlength{\tabcolsep}{4pt}']
    for panel, title, cols, header in (
        ('a', 'Fuel Rate (L/s)', COLUMNS[:3], r'MAE & RMSE & MBE & MAE & RMSE & MBE'),
        ('b', 'Cumulative Fuel (4 s)', COLUMNS[3:], r'MAE (L) & RMSE (L) & WAPE (\%) & MAE (L) & RMSE (L) & WAPE (\%)'),
    ):
        lines += [r'\begin{tabular}{lrcccccc}', r'\hline',
                  r'\multicolumn{8}{l}{(' + panel + ') ' + title + '}' + end,
                  r'& & \multicolumn{3}{c}{K2 + VT-CPFM} & \multicolumn{3}{c}{K2-Fuel (Ours)}' + end,
                  r'\cline{3-5}\cline{6-8}', 'Category & Episodes & '+header+end, r'\hline']
        for group in SPEED + PAYLOAD:
            rows = [r for r in groups if r['group'] == group]
            if rows:
                group_label = LABELS[group].replace('–', '--')
                lines.append(f'{group} ({group_label}) & {rows[0]["episodes"]} & ' + ' & '.join(_tex_values(r, cols) for r in rows)+end)
        lines += [r'\hline', r'\end{tabular}', r'\par\medskip']
    lines += [r'\end{table*}']
    (out/'fuel_prediction_grouped_table.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def plot_results(out, data, episodes, dt):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ('#C87532', '#2166AC')
    # Predefined operating combinations; select paired median joint MAE window.
    cases = [(SPEED[0], PAYLOAD[0]), (SPEED[1], PAYLOAD[2]), (SPEED[1], PAYLOAD[0])]
    time = (np.arange(data['truth_rate'].shape[-1])+1)*dt
    fig, axes = plt.subplots(3, 2, figsize=(7.1, 6.1))
    selected = []
    joint_mae = np.abs(data['rate']-data['truth_rate'][:, None, :]).mean(axis=(1, 2))
    for r, (sg, pg) in enumerate(cases):
        ids = np.flatnonzero((data['speed_group']==sg)&(data['payload_group']==pg))
        for c in range(2):
            ax = axes[r,c]
            ax.grid(alpha=.22, linewidth=.5)
            ax.set_xlabel('Prediction time (s)')
            ax.set_ylabel('Fuel rate (L/s)' if c==0 else 'Cumulative fuel (L)')
        if not len(ids):
            for ax in axes[r]:
                ax.text(.5,.5,'No held-out sequence',ha='center',va='center',transform=ax.transAxes)
            selected.append({'speed_group': sg, 'payload_group': pg, 'window': None})
            continue
        # Median is computed symmetrically for both models; no best-case selection.
        i = int(ids[np.argsort(joint_mae[ids], kind='stable')[len(ids)//2]])
        selected.append({'speed_group': sg, 'payload_group': pg,
                         'episode': str(data['episode'][i]), 'start_index': int(data['start_index'][i])})
        axes[r,0].set_title(f'{data["speed_kmh"][i]:g} km/h, {data["payload_kg"][i]:g} kg', fontsize=9)
        axes[r,0].step(np.r_[0,time], np.r_[data['truth_rate'][i,0],data['truth_rate'][i]], where='pre',color='black',lw=1.4,label='Fuel-map reference')
        axes[r,1].plot(np.r_[0,time],np.r_[0,data['truth_cumulative'][i]],color='black',lw=1.4,label='Fuel-map reference')
        for m,color in enumerate(colors):
            rate = data['rate'][i,m]
            axes[r,0].step(np.r_[0,time],np.r_[rate[0],rate],where='pre',color=color,ls='--' if m==0 else '-',lw=1.3,label=METHODS[m])
            axes[r,1].plot(np.r_[0,time],np.r_[0,data['cumulative'][i,m]],color=color,ls='--' if m==0 else '-',lw=1.3,label=METHODS[m])
    handles, labels = [], []
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        if handles: break
    if handles: fig.legend(handles,labels,loc='upper center',ncol=3,fontsize=8,frameon=False)
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(out/'fuel_rate_prediction_profiles.pdf'); plt.close(fig)
    fig, axes = plt.subplots(2,2,figsize=(7.1,4.9))
    for r,key in enumerate(('rate_mae_lps','volume_mae_l')):
        for c,(field,names) in enumerate((('speed_group',SPEED),('payload_group',PAYLOAD))):
            ax=axes[r,c]
            for j,name in enumerate(names):
                for m,color in enumerate(colors):
                    values = [row[key] for row in episodes if row[field]==name and row['model']==METHODS[m]]
                    if not values: continue
                    box=ax.boxplot(values,positions=[j+(-.18 if m==0 else .18)],widths=.28,
                                   patch_artist=True,manage_ticks=False,showfliers=True,
                                   flierprops={'markersize':2,'alpha':.4},medianprops={'color':'black'})
                    box['boxes'][0].set_facecolor(color); box['boxes'][0].set_alpha(.60)
            ax.set_xticks(range(len(names)),[n.replace('-','\n') for n in names],fontsize=8)
            ax.set_ylabel('Episode fuel rate MAE (L/s)' if r==0 else 'Episode cumulative MAE (L)')
            ax.set_title(f'({chr(97+2*r+c)}) '+('Initial speed' if c==0 else 'Payload'),fontsize=9)
            ax.grid(axis='y',alpha=.22,linewidth=.5)
    from matplotlib.patches import Patch
    fig.legend([Patch(facecolor=c,alpha=.60) for c in colors],METHODS,
               loc='upper center',ncol=2,fontsize=8,frameon=False)
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(out/'fuel_error_distributions.pdf'); plt.close(fig)
    return selected


def evaluate(cfg, root, standard_checkpoint, fuel_checkpoint, vt_parameters,
             output, split='test', data_root=None, device='auto', batch_size=128):
    device=choose_device(device)
    dc=cfg['data']; dt=float(dc['dt_s']); horizon=int(dc['horizon_steps'])
    if horizon != 40 or not np.isclose(dt,.1):
        raise ValueError('Fuel prediction paper validation requires 40 intervals at 0.1 s')
    partitions, manifest=load(cfg,root,data_root)
    std, sc=load_neural(standard_checkpoint,device)
    fuel, fc=load_neural(fuel_checkpoint,device)
    for ck in (sc,fc):
        if ck['model_type']!='K2' or ck['split_sha256']!=manifest['sha256']:
            raise ValueError('Both K2 checkpoints must use the frozen fuel dataset partition')
    if std.fuel_enabled or not fuel.fuel_enabled or fc['model_settings']['fuel_prediction']!='direct':
        raise ValueError('Expected ordinary K2 and Direct Fuel K2 checkpoints')
    for key in ('normalization','condition_normalization'):
        if sc[key]!=fc[key] or fc[key]!=manifest[key]:
            raise ValueError(f'Checkpoint {key} differs from frozen split')
    rho=float(fuel.fuel_density_kg_per_l)
    params=FuelParameters(**vt_parameters)
    chunks=[]
    for n,ep in enumerate(partitions[split]):
        ds=KoopmanWindowDataset([ep],history_steps=int(dc['history_steps']),horizon_steps=horizon,
                               warmup_s=float(dc['warmup_s']),window_stride=int(dc['eval_stride']),dt=dt,include_fuel=True)
        speed=float(ep.info['vx_init_kmh']); payload=float(ep.info['payload_kg']); sg,pg=categories(speed,payload)
        offset=0
        for batch in DataLoader(ds,batch_size=batch_size,shuffle=False,num_workers=0):
            batch={k:v.to(device) for k,v in batch.items()}
            with torch.inference_mode():
                sp=prediction(std,'K2',batch,dt)
                fp=prediction(fuel,'K2',batch,dt)
                vt=vt_cpfm_from_states(sp['states'][...,0],batch['conditions'][:,0],params,dt)
                rates=torch.stack((vt['fuel_rate'],fp['fuel_rate_lps']),dim=1)
                cumulative=torch.stack((torch.cumsum(vt['fuel_rate']*dt,dim=-1),fp['cumulative_fuel_l']),dim=1)
                true_rate=batch['target_fuel_rate_kgps']/rho
                true_cumulative=torch.cumsum(batch['target_fuel_mass_kg']/rho,dim=-1)
            count=len(rates)
            if rates.shape!=(count,2,horizon) or cumulative.shape!=rates.shape:
                raise ValueError('Fuel prediction interval alignment mismatch')
            chunks.append({'rate':rates.cpu().numpy(),'cumulative':cumulative.cpu().numpy(),
                           'truth_rate':true_rate.cpu().numpy(),'truth_cumulative':true_cumulative.cpu().numpy(),
                           'episode':np.repeat(str(ep.path),count),'start_index':np.array([k for _,k in ds.keys[offset:offset+count]]),
                           'speed_kmh':np.full(count,speed),'payload_kg':np.full(count,payload),
                           'speed_group':np.repeat(sg,count),'payload_group':np.repeat(pg,count)})
            offset+=count
        if (n+1)%25==0: print(f'[FUEL VALIDATION] {n+1}/{len(partitions[split])} episodes',flush=True)
    if not chunks: raise ValueError('No complete fuel evaluation windows in selected split')
    data={k:np.concatenate([c[k] for c in chunks],axis=0) for k in chunks[0]}
    overall,groups,episodes=summarize(data)
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    _write_csv(output/'metrics_summary.csv',overall)
    _write_csv(output/'metrics_grouped.csv',groups)
    _write_csv(output/'metrics_per_episode.csv',episodes)
    windows=[]
    for m,name in enumerate(METHODS):
        re=data['rate'][:,m]-data['truth_rate']; ve=data['cumulative'][:,m,-1]-data['truth_cumulative'][:,-1]
        for i in range(len(re)):
            windows.append({'model':name,**{k:data[k][i] for k in ('episode','start_index','speed_kmh','payload_kg','speed_group','payload_group')},
                            'rate_mae_lps':float(np.abs(re[i]).mean()),'rate_rmse_lps':float(np.sqrt((re[i]**2).mean())),
                            'rate_mbe_lps':float(re[i].mean()),'reference_volume_l':float(data['truth_cumulative'][i,-1]),
                            'predicted_volume_l':float(data['cumulative'][i,m,-1]),'volume_abs_error_l':float(abs(ve[i])),
                            'volume_signed_error_l':float(ve[i])})
    _write_csv(output/'metrics_per_window.csv',windows)
    np.savez_compressed(output/'paired_predictions.npz',**data)
    write_tables(output,overall,groups)
    selected=plot_results(output,data,episodes,dt)
    metadata={'split':split,'split_sha256':manifest['sha256'],'density_kg_per_l':rho,'dt_s':dt,
              'horizon_steps':horizon,'eval_stride':int(dc['eval_stride']),'reference':'TruckSim fuel-map-derived labels',
              'aggregation':'pooled windows; episode-level boxplots','grouping':{'speed_cut_kmh':77.5,'payload_cuts_kg':[2187.5,4812.5], 'labels':LABELS},
              'checkpoints':{str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (standard_checkpoint,fuel_checkpoint)},
              'vt_parameters':vt_parameters,'representative_windows':selected}
    (output/'evaluation_manifest.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'[FUEL VALIDATION DONE] {output}',flush=True)
    for row in overall: print(row,flush=True)
    return overall,groups,episodes
