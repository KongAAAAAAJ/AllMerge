"""Independent Polynomial/TruckSim test set with synchronized actor truth.

Run collection in native one-episode workers; never alter the training set.
Each test sample is an observed three-truck frame with a full 4 s future.
"""
from __future__ import annotations
import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

PROTOCOL = 'paired_expert_scene_v4'


class ActorTruthRecorder:
    """Record only actual expert execution; no extrapolation of ground truth."""
    def __init__(self, env):
        from .runner import _road_geometry, _progress_reference
        self.vehicles = tuple(env.controlled_vehicles) + tuple(env.background_vehicles)
        self.n_ego = len(env.controlled_vehicles)
        self.dimensions = np.asarray([[v.LENGTH, v.WIDTH] for v in self.vehicles], dtype=np.float64)
        self.network_json = json.dumps(env.road.network.to_config())
        meta, arrays = _road_geometry(env)
        self.progress_reference = _progress_reference(env, meta, arrays)
        self.states, self.lane_indices, self.times = [], [], []
        self.append(env)

    def append(self, env):
        vehicles = tuple(env.controlled_vehicles) + tuple(env.background_vehicles)
        if len(vehicles) != len(self.vehicles) or any(a is not b for a,b in zip(vehicles,self.vehicles)):
            raise RuntimeError('Expert actor identity changed during recorded episode')
        values = []
        for v in vehicles:
            speed = float(v.speed)
            vx = getattr(v, 'body_vx_mps', None)
            vy = getattr(v, 'body_vy_mps', None)
            if vx is None or vy is None:
                vx, vy = speed, 0.
            acceleration = np.asarray(getattr(v, 'measured_acceleration', [0., 0.]), dtype=float).reshape(-1)
            yaw_rate = getattr(v, 'yaw_rate_rad_s', None)
            values.append([*v.position, v.heading, speed, vx, vy,
                           acceleration[0], acceleration[1], float(yaw_rate) if yaw_rate is not None else 0.])
        self.states.append(values)
        self.lane_indices.append([[str(x) for x in v.lane_index] for v in env.controlled_vehicles])
        self.times.append(float(env.time))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        states = np.asarray(self.states, dtype=np.float64)
        times = np.asarray(self.times, dtype=np.float64)
        if not np.isfinite(states).all() or not np.allclose(np.diff(times), .1, atol=1e-6):
            raise ValueError('Invalid observed actor states or 10 Hz timestamps')
        np.savez_compressed(path, states=states, dimensions=self.dimensions,
            lane_indices=np.asarray(self.lane_indices, dtype='U64'), time_s=times,
            n_ego=np.int32(self.n_ego), network_json=np.asarray(self.network_json),
            progress_reference=self.progress_reference)


def main(argv=None):
    from .runner import ROOT, load_evaluation_config, resolve_path, sha256_file
    import os
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--eval-config', default='evaluation/comparative_planning/config.yaml')
    p.add_argument('--episodes', type=int, help='Number of independent expert attempts per case/scenario')
    p.add_argument('--physical-cases')
    p.add_argument('--scenarios')
    p.add_argument('--output-dir')
    args = p.parse_args(argv)
    os.chdir(ROOT)
    _, cfg = load_evaluation_config(args.eval_config)
    oc = cfg['open_loop']
    root = resolve_path(args.output_dir or oc['dataset_root'])
    config_path = resolve_path(oc['expert_collection_config'])
    scenarios = args.scenarios.split(',') if args.scenarios else cfg['scenarios']
    cases = args.physical_cases.split(',') if args.physical_cases else cfg['payload_physical_cases']
    attempts = args.episodes if args.episodes is not None else int(oc['episodes_per_scenario'])
    seed_start = int(oc['seed_start'])
    if attempts <= 0:
        raise ValueError('Need positive expert episode count')
    if root.exists():
        raise FileExistsError(f'Use a new dedicated test directory: {root}')
    # Actual source training/validation inventory, not merely a seed-range claim.
    training_root = resolve_path(oc['source_training_dataset'])
    source_manifest = training_root/'reports/manifest.json'
    manifest = json.loads(source_manifest.read_text(encoding='utf-8'))
    used_seeds = set()
    for record in manifest['episode_files']:
        with np.load(training_root/'episodes'/record['name'], allow_pickle=False) as z:
            used_seeds.update(np.unique(z['seed']).astype(int).tolist())
    seeds = set(range(seed_start,seed_start+len(cases)*len(scenarios)*attempts))
    if seeds & used_seeds:
        raise ValueError('Dedicated expert test seeds overlap the existing source dataset')
    root.mkdir(parents=True)
    raw_dir, truth_dir = root/'episodes', root/'truth'
    raw_dir.mkdir(); truth_dir.mkdir()
    accepted, rejected = [], []
    for index,(case,scenario,rep) in enumerate(itertools.product(cases, scenarios, range(attempts))):
        seed = seed_start+index
        name = f'episode_{index:06d}.npz'
        cmd = [sys.executable,'-u','-m','data_pipeline.expert_collection.worker',
            '--config',str(config_path),'--scenario',scenario,'--episode-index',str(index),
            '--seed',str(seed),'--duration',str(oc['duration_s']),
            '--group-action',str(cfg['group_action']),'--output-dir',str(raw_dir),
            '--trucksim-model-id',case,'--open-loop-truth-dir',str(truth_dir)]
        if cfg['copy_dlls']:
            cmd.append('--copy-trucksim-dll-instances')
        print(f'[EXPERT TEST] {case} {scenario} seed={seed}',flush=True)
        code = subprocess.run(cmd,cwd=ROOT).returncode
        identity = dict(name=name,episode_index=index,seed=seed,physical_case=case,scenario=scenario)
        if code == 20:  # no complete expert window; not a simulator failure
            rejected.append(identity)
            continue
        if code != 0:
            raise RuntimeError(f'Native expert test worker failed: {identity}, exit={code}')
        with np.load(raw_dir/name,allow_pickle=False) as z:
            identity['samples'] = len(z['ego_index'])
        identity.update(raw_sha256=sha256_file(raw_dir/name),truth_sha256=sha256_file(truth_dir/name))
        accepted.append(identity)
    required = set(itertools.product(cases,scenarios))
    if {(r['physical_case'],r['scenario']) for r in accepted} != required:
        raise RuntimeError('At least one case/scenario has no complete expert future windows')
    result = dict(protocol=PROTOCOL,split='test',data_source='trucksim',
        trajectory_source='trucksim_closed_loop',dt_s=.1,horizon_steps=40,
        platoon_size=int(cfg['platoon_size']),scenarios=list(scenarios),physical_cases=list(cases),
        attempts_per_stratum=attempts,seed_start=seed_start,accepted=accepted,rejected=rejected,
        source_training_dataset=str(training_root),source_manifest_sha256=sha256_file(source_manifest),
        expert_config_sha256=sha256_file(config_path),seed_overlap_count=0,
        selection='Complete synchronized expert future windows only; no model-dependent filtering.')
    (root/'manifest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f'[EXPERT TEST DONE] {root}: {len(accepted)} accepted, {len(rejected)} no-window episodes')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
