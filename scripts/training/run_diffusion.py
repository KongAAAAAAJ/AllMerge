"""Train or resume control-space diffusion from a YAML experiment config."""
from __future__ import annotations

import argparse
import copy
import json
import warnings
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from highway_env.planner.diffusion.config.experiment import load_mode_yaml, resolve_repo_file
from scripts.training.auto_resume import _run_attempt, auto_resume


def _auto_resume(cfg, train_args, initial_resume):
    output = Path(train_args['output_dir'])
    if initial_resume is None and output.exists() and any(output.glob('*.pt')):
        raise ValueError('--auto-resume from scratch requires an output directory without checkpoints')
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / 'auto_resume_run.json'
    snapshot.write_text(json.dumps({'config': cfg, 'train_args': train_args,
                                   'initial_resume': initial_resume}, indent=2), encoding='utf-8')
    return auto_resume(output, train_args['max_epochs'], initial_resume,
                       [sys.executable, '-u', str(Path(__file__).resolve()),
                        '--_auto-worker', str(snapshot)], run_attempt=_run_attempt)


def main(argv=None):
    parser = argparse.ArgumentParser(description='AllMerge YAML diffusion mode training')
    parser.add_argument('--auto-resume', action='store_true', help='Restart failed training processes from last.pt; preserve patience')
    parser.add_argument('--_auto-worker', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--config', default='configs/train/diffusion.yaml')
    parser.add_argument('--dataset-root', default=None)
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--anchor-cache-dir', default=None, help='Read A1/A2 candidate pools or the A3 scorer cache root')
    parser.add_argument('--resume', default=None, help='Resume model, optimizer and epoch history from last.pt')
    parser.add_argument('--max-steps', type=int, default=None)
    parser.add_argument('--max-epochs', type=int, default=None)
    parser.add_argument('--device', default=None)
    parser.add_argument('--limit-samples', type=int, default=0)
    args = parser.parse_args(argv)
    if args._auto_worker:
        run = json.loads(Path(args._auto_worker).read_text(encoding='utf-8'))
        from highway_env.planner.diffusion.training.control import train
        train(run['config'], **run['train_args'], resume=args.resume)
        return 0
    initial = resolve_repo_file(args.resume) if args.resume else None
    if initial:
        snapshot = initial.parent / 'training_run.json'
        if snapshot.is_file():
            run = json.loads(snapshot.read_text(encoding='utf-8'))
            if load_mode_yaml(args.config) != run['yaml_config']:
                warnings.warn(
                    'Current YAML differs from the original training configuration; '
                    'resuming with training_run.json. Current YAML changes are ignored.',
                    RuntimeWarning, stacklevel=2)
            print(f'[TRACE RESUME CONFIG] using original parameters from {snapshot}; '
                  'current training overrides are ignored', flush=True)
            if args.auto_resume:
                return _auto_resume(run['config'], run['train_args'], str(initial))
            from highway_env.planner.diffusion.training.control import train
            train(run['config'], **run['train_args'], resume=str(initial))
            return 0
        warnings.warn(
            'Missing training_run.json: original startup parameters are unavailable. '
            'Using the current YAML and CLI overrides for this resume and saving a new snapshot; '
            'checkpoint compatibility checks still apply.', RuntimeWarning, stacklevel=2)
    cfg = load_mode_yaml(args.config)
    mode = cfg['output_space']
    if mode != 'control':
        raise ValueError('Trajectory-space pretraining is retired; use output_space: control')
    from highway_env.planner.diffusion.training.control import train
    tr = cfg['training']
    root = resolve_repo_file(args.dataset_root or tr['dataset_root'])
    output = resolve_repo_file(args.output_dir or (initial.parent if initial else tr['output_dir']))
    import torch
    device = args.device or tr.get('device', 'auto')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_args = {
        'root': str(root), 'output_dir': str(output),
        'max_steps': args.max_steps,
        'max_epochs': args.max_epochs if args.max_epochs is not None else int(tr.get('max_epochs', 50)),
        'limit_samples': args.limit_samples, 'device': device,
        'anchor_cache_dir': str(resolve_repo_file(args.anchor_cache_dir)) if args.anchor_cache_dir else None,
    }
    fixed_cfg = copy.deepcopy(cfg)
    fixed_cfg['training'].update(dataset_root=str(root), output_dir=str(output),
                                 max_epochs=train_args['max_epochs'], device=device)
    if args.auto_resume and initial is None and output.exists() and any(output.glob('*.pt')):
        raise ValueError('--auto-resume from scratch requires an output directory without checkpoints')
    output.mkdir(parents=True, exist_ok=True)
    if initial and (output / 'training_run.json').exists():
        raise FileExistsError('training_run.json already exists in the output directory; '
                              'remove it explicitly before adopting different resume parameters')
    (output / 'training_run.json').write_text(
        json.dumps({'config': fixed_cfg, 'train_args': train_args, 'yaml_config': cfg}, indent=2), encoding='utf-8')
    if args.auto_resume:
        return _auto_resume(fixed_cfg, train_args, str(initial) if initial else None)
    print('[DIFFUSION MODE] control (40-step acceleration/steering; configurable dynamics and objectives)', flush=True)
    if initial:
        train(fixed_cfg, **train_args, resume=str(initial))
        return 0
    train(cfg, root=root, output_dir=output, max_steps=args.max_steps,
          max_epochs=args.max_epochs, limit_samples=args.limit_samples,
          device=args.device, resume=args.resume,
          anchor_cache_dir=resolve_repo_file(args.anchor_cache_dir) if args.anchor_cache_dir else None)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
