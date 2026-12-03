"""Scene-level offline conversion. Writes an independent, diagnostic-only schema."""
from pathlib import Path
import csv
import json
import numpy as np
import yaml
from .reader import read_scene
from .tracks import build_tracks
from .lane_map import build_maps
from .windows import build_windows
from .audit import scene_report

SCHEMA='trace_truckdrive_v2'


def split_scenes(names, cfg):
    names=sorted(names); ratios=np.array([cfg[k+'_ratio'] for k in ('train','val','test')],float)
    if not np.isfinite(ratios).all() or (ratios<0).any() or ratios.sum()<=0: raise ValueError('invalid scene split ratios')
    ratios/=ratios.sum()
    rng=np.random.RandomState(cfg['seed']); names=list(np.array(names)[rng.permutation(len(names))])
    active=np.flatnonzero(ratios>0); counts=np.zeros(3,int)
    if len(names)>=len(active):
        counts[active]=1; rest=len(names)-len(active); exact=rest*ratios; counts+=np.floor(exact).astype(int)
        for i in sorted(active,key=lambda i:-(exact[i]-np.floor(exact[i])))[:len(names)-counts.sum()]: counts[i]+=1
    else: counts[active[:len(names)]]=1
    return {k:[str(x) for x in names[a:b]] for k,a,b in zip(('train','val','test'),np.r_[0,np.cumsum(counts)[:-1]],np.cumsum(counts))}


def validate_config(cfg):
    tr=cfg['trajectory']; f=cfg['features']; g=cfg['road_geometry']; v=cfg['vehicle']
    if (cfg['platoon']['size'],tr['history_steps'],tr['horizon_steps'],tr['dt_s'])!=(1,5,40,.1): raise ValueError('P1 TRACE contract is single ego, 5 history, 40 future, dt=0.1')
    if (f['max_agents'],f['max_map_polylines'],f['map_points'],g['max_lanes'],g['max_points_per_lane'])!=(16,8,32,16,256): raise ValueError('P1 TRACE feature dimensions must match active model')
    if tr['stride_steps']<1: raise ValueError('stride_steps must be positive')
    if v['reference_point']!='cab_bbox_center': raise ValueError('TruckDrive planning reference must be the Cab annotation center')


def map_json(maps):
    return json.dumps([dict(pose_index=int(i),timestamp_s=t,lanes=[dict(id=k,center=l.center.tolist(),left=l.left.tolist(),right=l.right.tolist(),
      degraded=l.degraded,line_types=l.line_types,current=l.current,prev=l.prev,next=l.next,left_ids=l.left_ids,right_ids=l.right_ids) for k,l in lanes.items()]) for i,t,lanes in maps],separators=(',',':'))


def preprocess(cfg,raw_root=None,output_root=None,scene_ids=None,smoke=False):
    validate_config(cfg); root=Path(raw_root or cfg['dataset']['raw_root']); output=Path(output_root or cfg['dataset']['output_root'])
    # Official downloader may be pointed at a parent containing TruckDrive/.
    if (root/'TruckDrive').is_dir(): root=root/'TruckDrive'
    paths=sorted(p for p in root.glob('scene_*') if p.is_dir())
    if scene_ids:
        wanted={s if s.startswith('scene_') else 'scene_'+s for s in scene_ids}; paths=[p for p in paths if p.name in wanted]
        if {p.name for p in paths}!=wanted: raise ValueError('requested scene missing')
    if not paths: raise ValueError(f'no scenes under {root}')
    if smoke and len(paths)!=1: raise ValueError('smoke requires exactly one scene')
    if not smoke and len(paths)<3: raise ValueError('formal split requires at least 3 scenes; use --smoke for one scene')
    splits={'smoke':[paths[0].name]} if smoke else split_scenes([p.name for p in paths],cfg['split'])
    out_s=output/'scenes'; reports=output/'reports'; out_s.mkdir(parents=True,exist_ok=True); reports.mkdir(parents=True,exist_ok=True)
    if list(out_s.glob('scene_*.npz')) or (reports/'manifest.json').exists(): raise ValueError('output already contains a dataset; choose an empty output directory')
    statistics=[]; records=[]
    for path in paths:
        scene=read_scene(path); tracks=build_tracks(scene); maps=build_maps(scene,tracks); arrays,rejected=build_windows(scene,tracks,maps,cfg)
        stat=scene_report(scene,tracks,arrays,rejected); statistics.append(stat)
        print(f"[{path.name}] {stat['samples']} windows; {stat['map_quality_ok']} non-degraded current/target; rejected={rejected}",flush=True)
        if not stat['samples']: continue
        # Keep complete observed tracks (including obstacles and non-selected agents)
        # once per scene, not duplicated across all sliding windows.
        archive={k:v for k,v in tracks.items() if k!='invalid_boxes'}
        archive.update(pose_sync=scene.sync,pose_time=scene.times,pose_xyz=scene.xyz,pose_localization_rpy=scene.rpy,
                       box_sync=np.array([f.sync for f in scene.boxes]),box_time=np.array([f.time for f in scene.boxes]),
                       box_pose_indices=np.array([f.pose_index for f in scene.boxes]),lane_maps_json=np.asarray(map_json(maps)),
                       calibration_pairs=np.asarray(list(scene.calibration)),calibration_transforms=np.stack(list(scene.calibration.values())),
                       raw_lane_snapshots_json=np.asarray(json.dumps([dict(sync=f.sync,timestamp_s=f.time,objects=f.objects) for f in scene.lanes],separators=(',',':'))))
        file=out_s/(path.name+'.npz'); np.savez_compressed(file,**arrays,**archive)
        records.append(dict(scene_id=path.name,name=file.name,samples=stat['samples']))
    if not records: raise ValueError('no eligible diagnostic windows')
    valid={r['scene_id'] for r in records}; splits={k:[n for n in names if n in valid] for k,names in splits.items()}
    manifest=dict(schema_version=SCHEMA,complete=True,training_ready=False,reference_point='cab_bbox_center',pose_source='Cab annotation at box timestamp; raw localization retained separately',platoon_size=1,
                  trajectory=cfg['trajectory'],split_policy='scene-level; no window overlap across splits',smoke=smoke,scene_files=records,
                  splits=splits,split_empty=[k for k,names in splits.items() if not names],feature_config=cfg['features'],road_geometry=cfg['road_geometry'],vehicle=cfg['vehicle'],
                  target_intent='expert future lane (conditional evaluation only)',map_policy='latest causal snapshot; snapshot-local IDs; no cross-snapshot fusion',
                  missing_feature_policy='NaN + masks; no fake controls or chassis state')
    (reports/'splits.json').write_text(json.dumps(splits,indent=2),encoding='utf-8')
    (reports/'quality_report.json').write_text(json.dumps(statistics,indent=2),encoding='utf-8')
    with (reports/'scene_statistics.csv').open('w',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(statistics[0])); w.writeheader(); w.writerows(statistics)
    (reports/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest


def load_config(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))
