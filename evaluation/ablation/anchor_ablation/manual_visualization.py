"""Exact scene selection and arbitrary checkpoint comparison, without JTP.

Run from all_merge: python -m evaluation.ablation.anchor_ablation.manual_visualization --config ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
import warnings

import numpy as np
import torch
import yaml

from data_pipeline.raw_expert_dataset import RawExpertDataset, raw_episode_paths
from highway_env.planner.diffusion.config.experiment import project_root
from highway_env.planner.diffusion.common.execution import K2_CONTEXT
from .data import collate_anchor_batch
from .paper_metrics import geometry_valid_mask
from .manual_plotting import save_scene_figure


def repo_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else project_root() / path).resolve()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def scene_key(scene):
    return tuple(scene[k] for k in ('episode', 'frame', 'ego'))


def validate_config(raw):
    if not isinstance(raw, dict):
        raise ValueError('Configuration must be a YAML mapping')
    cfg = dict(raw)
    for key in ('dataset_root', 'output_dir'):
        if not isinstance(cfg.get(key), str) or not cfg[key]:
            raise ValueError(f'{key} must be a nonempty path')
        cfg[key] = str(repo_path(cfg[key]))
    cfg.setdefault('split', 'all')
    cfg.setdefault('trajectory_source', 'trucksim_closed_loop')
    cfg.setdefault('seed', 5)
    cfg.setdefault('device', 'auto')
    if cfg['split'] not in ('all', 'train', 'val', 'test'):
        raise ValueError('split must be all, train, val or test')
    if cfg['trajectory_source'] not in ('polynomial', 'trucksim_closed_loop'):
        raise ValueError('trajectory_source must be polynomial or trucksim_closed_loop')
    if type(cfg['seed']) is not int or not 0 <= cfg['seed'] < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32)')
    models, scenes = cfg.get('models'), cfg.get('scenes')
    if not isinstance(models, list) or not models or not isinstance(scenes, list) or not scenes:
        raise ValueError('models and scenes must be nonempty lists')
    cfg['models'], cfg['scenes'] = [], []
    ids = set()
    for item in models:
        if (not isinstance(item, dict) or not isinstance(item.get('id'), str)
                or not re.fullmatch(r'[A-Za-z0-9_-]+', item['id'])):
            raise ValueError('Each model needs an id using letters, numbers, underscore or hyphen')
        if item['id'] in ids:
            raise ValueError(f'Duplicate model id: {item["id"]}')
        ids.add(item['id'])
        if not isinstance(item.get('checkpoint'), str) or not item['checkpoint']:
            raise ValueError(f'{item["id"]}: checkpoint must be a path')
        label = item.get('label', item['id'])
        if not isinstance(label, str) or not label:
            raise ValueError('Model label must be nonempty text')
        cfg['models'].append(dict(item, label=label, checkpoint=str(repo_path(item['checkpoint']))))
    for index, item in enumerate(scenes):
        if not isinstance(item, dict) or any(type(item.get(k)) is not int or item[k] < 0 for k in ('episode','frame','ego')):
            raise ValueError('Each scene needs nonnegative integer episode, frame and ego IDs')
        label = item.get('label', f'Scene {index+1}')
        if not isinstance(label, str) or not label:
            raise ValueError('Scene label must be nonempty text')
        cfg['scenes'].append(dict(item, label=label))
    return cfg


def locate_scenes(scenes, inventory):
    """Match stored IDs, never array offsets; inventory entries are (split,path,episode)."""
    wanted = {scene_key(scene) for scene in scenes}
    episodes = {key[0] for key in wanted}
    matches = {key: [] for key in wanted}
    for split, path, episode in inventory:
        if episode not in episodes:
            continue
        with np.load(path, allow_pickle=False) as archive:
            arrays = [archive[k] for k in ('episode_index','frame_index','ego_index')]
            for row, key in enumerate(zip(*arrays)):
                key = tuple(int(v) for v in key)
                if key in matches:
                    matches[key].append(dict(split=split, shard_path=str(path), shard_sample_index=row))
    errors = [f'episode={key[0]}, frame={key[1]}, ego={key[2]}: '
              f'{"missing" if not found else "ambiguous: " + str(len(found)) + " matches"}'
              for key, found in matches.items() if len(found) != 1]
    if errors:
        raise ValueError('Scene lookup failed:\n' + '\n'.join(sorted(errors)))
    return [dict(matches[scene_key(scene)][0], episode=scene['episode'], frame=scene['frame'], ego=scene['ego'])
            for scene in scenes]


class SelectedSceneDataset(RawExpertDataset):
    """Reuse raw sample decoding, reading only requested episode shards.

    The inherited decoder needs synchronized partner rows, so those are indexed
    within each selected shard as well. Unselected shards are never decompressed.
    """
    def __init__(self, locations, trajectory_source):
        self.trajectory_source = trajectory_source
        self.include_platoon_reference = True
        self.shard_paths = list(dict.fromkeys(Path(row['shard_path']) for row in locations))
        self._cached_index = self._cached = None
        self._frame_rows = []
        self.platoon_size = None
        self.controlled_ego_indices = None
        for path in self.shard_paths:
            with np.load(path, allow_pickle=False) as archive:
                required = (*self.FEATURE_KEYS,*self.ROAD_KEYS,*self.CONTEXT_KEYS,
                            'polynomial_future_xy','trucksim_future_poses','episode_index','frame_index','ego_index')
                missing = set(required) - set(archive.files)
                if missing:
                    raise ValueError(f'{path}: missing fields {sorted(missing)}')
                ego_ids = tuple(int(value) for value in np.unique(archive['ego_index']))
                expected_ego_ids = tuple(range(len(ego_ids)))
                if ego_ids != expected_ego_ids:
                    raise ValueError(f'{path}: controlled ego IDs must be contiguous from zero, got {ego_ids}')
                if self.platoon_size is None:
                    self.platoon_size = len(ego_ids)
                    self.controlled_ego_indices = expected_ego_ids
                elif ego_ids != self.controlled_ego_indices:
                    raise ValueError(f'{path}: platoon size differs across selected episode shards')
                frames = {}
                for row,(frame,ego) in enumerate(zip(archive['frame_index'],archive['ego_index'])):
                    group = frames.setdefault(int(frame),{})
                    if int(ego) in group:
                        raise ValueError(f'{path}: duplicate ego={ego} at frame={frame}')
                    group[int(ego)] = row
            self._frame_rows.append(frames)
        self._index = []
        for location in locations:
            shard = self.shard_paths.index(Path(location['shard_path']))
            group = self._frame_rows[shard].get(location['frame'],{})
            if set(group) != set(self.controlled_ego_indices):
                raise ValueError(f'Incomplete synchronized frame: {location}; ego IDs={sorted(group)}')
            self._index.append((shard,location['shard_sample_index']))


def build_inventory(root, split):
    inventory = []
    for name in (('train','val','test') if split == 'all' else (split,)):
        try:
            paths, records, _ = raw_episode_paths(Path(root), name)
        except ValueError as exc:
            if split == 'all' and str(exc) == f'Raw dataset has no {name} episodes':
                continue
            raise
        inventory.extend((name,path,int(records[path.name]['episode_index'])) for path in paths)
    return inventory


def _k2_hash(state):
    digest = hashlib.sha256()
    keys = sorted(k for k in state if k.startswith('vehicle_model.koopman.'))
    if not keys:
        raise ValueError('Checkpoint does not contain frozen K2 weights')
    for key in keys:
        digest.update(key.encode())
        digest.update(state[key].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def preflight_model(spec, source):
    path = Path(spec['checkpoint'])
    if not path.is_file():
        raise FileNotFoundError(f'{spec["id"]}: diffusion checkpoint missing: {path}')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    anchors = payload.get('anchors_config') or {}
    strategy = anchors.get('strategy', '').lower()
    if strategy not in ('fixed','a0','a1','adaptive','a2','a3'):
        raise ValueError(f'{spec["id"]}: unsupported anchor strategy {strategy!r}')
    dependencies = {}
    for key in ('bank_path','scorer_checkpoint'):
        if anchors.get(key):
            dependency = repo_path(anchors[key])
            if not dependency.is_file():
                raise FileNotFoundError(f'{spec["id"]}: {key} missing: {dependency}')
            dependencies[key] = dict(path=str(dependency),sha256=sha256(dependency))
    mismatch = payload.get('trajectory_source') != source
    if mismatch:
        warnings.warn(f'{spec["id"]}: checkpoint trajectory_source={payload.get("trajectory_source")!r}; '
                      f'evaluation reference={source!r}', stacklevel=2)
    result = dict(spec, sha256=sha256(path), strategy=strategy, epoch=payload.get('epoch'),
                  trajectory_source=payload.get('trajectory_source'), evaluation_trajectory_source=source,
                  trajectory_source_mismatch=mismatch, dependencies=dependencies,
                  k2_state_sha256=_k2_hash(payload['model_state']),
                  model_config=payload['model_config'], control_config=payload['control_config'],
                  execution_config=payload.get('execution_config'), loss_config=payload.get('loss_config'),
                  koopman_metadata=payload.get('koopman_metadata'), anchors_config=anchors)
    # Construct each model on CPU before any scene inference so missing nested
    # config/scorer/K2 dependencies and incompatible weights fail up front.
    del payload
    from highway_env.planner.diffusion.training.control import load_control_checkpoint
    try:
        model, loaded = load_control_checkpoint(path, device='cpu')
        if getattr(model.vehicle_model, 'kind', None) != 'koopman_k2':
            raise ValueError('Model must use Koopman K2 execution')
        if model.ctrl_cfg.horizon_steps != 40 or not np.isclose(model.ctrl_cfg.dt, .1):
            raise ValueError('Manual plots require 40 control steps at dt=0.1 s')
        del model, loaded
    except Exception as exc:
        raise RuntimeError(f'{spec["id"]}: checkpoint preflight failed: {path}: {exc}') from exc
    return result


def reset_seed(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return torch.Generator(device=device).manual_seed(seed)


def evaluate_scene(model, sample, *, teacher, seed, device):
    from highway_env.planner.anchor_scoring.safety import anchor_safety_cost
    features, targets, _ = collate_anchor_batch([sample])
    features = {key:value.to(device) for key,value in features.items()}
    context = {key:targets[key].to(device) for key in K2_CONTEXT}
    strategy = model.anchors_config['strategy'].lower()
    generator = reset_seed(seed,device)
    with torch.inference_mode():
        prepared = model._prepare_anchors(features,context)
        anchor_prediction = model._all_predictions(prepared['coarse_controls'],prepared,context)
        valid = geometry_valid_mask(strategy,prepared,targets,prepared['coarse_trajectories'])
        anchor_xy = anchor_prediction['poses'][:,:,5::5,:2]
        valid = valid & torch.isfinite(anchor_xy).all(dim=(-1,-2))
        if not valid.any():
            raise ValueError('Scene has no valid anchors')
        anchor_safe = anchor_safety_cost(features,anchor_xy,valid=valid,**teacher)['hard_safe']
        controls = model._sample_controls(prepared,generator=generator)
        prediction = model._all_predictions(controls,prepared,context)
        candidates = prediction['poses'][:,:,5::5,:2]
        candidate_valid = valid & torch.isfinite(candidates).all(dim=(-1,-2))
        if not candidate_valid.any():
            raise ValueError('Scene has no valid diffusion candidates')
        selection = model._select_candidate_mode(controls,prediction,prepared,context)
        selected = int(selection['selected_mode'][0].cpu())
        if not candidate_valid[0,selected]:
            raise ValueError(f'Model selected invalid candidate {selected}')
        generated_safe = anchor_safety_cost(features,candidates,valid=candidate_valid,**teacher)['hard_safe']
        array = lambda value: value[0].detach().cpu().numpy().copy()
        return dict(strategy=strategy, anchors_xy=array(anchor_xy),valid=array(valid),hard_safe=array(anchor_safe),
                    diffusion_candidates=array(candidates),diffusion_valid=array(candidate_valid),
                    diffusion_hard_safe=array(generated_safe),candidate_safe=array(selection['candidate_safe_mask']),
                    selected_mode=np.asarray(selected),selected_raw_xy=array(candidates)[selected],
                    anchor_controls=array(prepared['coarse_controls']),diffusion_controls=array(controls))


def save_scene_data(stem, sample, items):
    features, targets, _ = sample
    arrays = {f'features__{key}':value.cpu().numpy() for key,value in features.items()}
    arrays.update({f'targets__{key}':value.cpu().numpy() for key,value in targets.items() if isinstance(value,torch.Tensor)})
    arrays['expert_xy'] = targets['trajectory'].cpu().numpy()
    arrays['model_ids'] = np.asarray([item['id'] for item in items])
    for item in items:
        for key,value in item.items():
            if isinstance(value,(np.ndarray,str)):
                arrays[f'model__{item["id"]}__{key}'] = np.asarray(value)
    np.savez_compressed(stem.with_suffix('.npz'),**arrays)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/evaluation/anchor_manual_visualization.yaml')
    args = parser.parse_args(argv)
    config_path = repo_path(args.config)
    cfg = validate_config(yaml.safe_load(config_path.read_text(encoding='utf-8-sig')))
    inventory = build_inventory(cfg['dataset_root'],cfg['split'])
    locations = locate_scenes(cfg['scenes'],inventory)
    dataset = SelectedSceneDataset(locations,cfg['trajectory_source'])
    samples = [dataset[i] for i in range(len(dataset))]
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if cfg['device'] == 'auto' else cfg['device'])
    models_info = [preflight_model(spec,cfg['trajectory_source']) for spec in cfg['models']]
    from highway_env.planner.anchor_scoring.config import load_scorer_config
    from highway_env.planner.diffusion.training.control import load_control_checkpoint
    teacher = load_scorer_config(repo_path('configs/train/a2_scorer.yaml'))['teacher']
    payloads = [[] for _ in samples]
    for spec, info in zip(cfg['models'],models_info):
        print(f'[MANUAL] loading model={spec["id"]} checkpoint={spec["checkpoint"]}',flush=True)
        try:
            model, checkpoint = load_control_checkpoint(spec['checkpoint'],device=device)
            del checkpoint
            if getattr(model.vehicle_model,'kind',None) != 'koopman_k2':
                raise ValueError('Model must use Koopman K2 execution')
            for index,sample in enumerate(samples):
                print(f'[MANUAL] model={spec["id"]} scene={scene_key(cfg["scenes"][index])}',flush=True)
                try:
                    item = evaluate_scene(model,sample,teacher=teacher,seed=cfg['seed'],device=device)
                except Exception as exc:
                    raise RuntimeError(f'{spec["id"]}, scene={scene_key(cfg["scenes"][index])}: {exc}') from exc
                payloads[index].append(dict(item,id=spec['id'],label=spec['label']))
        except Exception as exc:
            raise RuntimeError(f'Model {spec["id"]}: {exc}') from exc
        finally:
            if 'model' in locals():
                del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    output = Path(cfg['output_dir'])
    output.mkdir(parents=True,exist_ok=True)
    output_scenes = []
    for index,(scene,location,sample,items) in enumerate(zip(cfg['scenes'],locations,samples,payloads),1):
        stem = output / f'scene_{index:03d}_episode_{scene["episode"]}_frame_{scene["frame"]}_ego_{scene["ego"]}'
        features = {key:value.cpu().numpy() for key,value in sample[0].items()}
        title = f'{scene["label"]}: episode {scene["episode"]}, frame {scene["frame"]}, ego {scene["ego"]}'
        save_scene_data(stem,sample,items)
        save_scene_figure(stem,features,sample[1]['trajectory'].numpy(),items,title=title)
        output_scenes.append(dict(scene,**location,files={ext:str(stem.with_suffix('.'+ext)) for ext in ('pdf','png','npz')}))
        print(f'[MANUAL] saved {stem}',flush=True)
    manifest = dict(config_path=str(config_path),config_sha256=sha256(config_path),config=cfg,
                    device=str(device),seed=cfg['seed'],teacher=teacher,models=models_info,
                    scenes=output_scenes,projection='none',sampling='8 future XY points at 0.5 s',
                    seed_policy='reset same configured seed before each scene/model inference')
    (output/'run_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return output


if __name__ == '__main__':
    run()
