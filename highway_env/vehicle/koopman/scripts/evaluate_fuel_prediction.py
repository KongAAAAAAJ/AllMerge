"""Evaluate K2-Fuel against K2 + VT-CPFM on the frozen held-out TruckSim split."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description='Held-out K2-Fuel / VT-CPFM fuel prediction evaluation')
    parser.add_argument('--config', default=str(ROOT / 'configs/koopman/experiment.yaml'))
    parser.add_argument('--split', default='test', choices=('val', 'test'))
    parser.add_argument('--k2-checkpoint', default='G:/all_merge/outputs/koopman/checkpoints/v0/k2/best.pt')
    parser.add_argument('--k2-fuel-checkpoint', default='G:/all_merge/outputs/koopman/checkpoints/v2_direct_fuel/k2/best.pt')
    parser.add_argument('--vt-cpfm-config', default='configs/train/diffusion.yaml')
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda'))
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()

    print(f'[FUEL EVAL START] split={args.split} device={args.device}', flush=True)
    print('[FUEL EVAL] Loading configuration and Python dependencies...', flush=True)
    import yaml
    cfg_path = Path(args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
    k2_fuel_checkpoint = args.k2_fuel_checkpoint
    if k2_fuel_checkpoint is None:
        k2_fuel_checkpoint = str(Path(cfg['outputs']['checkpoints']) / 'k2' / 'best.pt')
    from highway_env.vehicle.koopman.evaluation.fuel_prediction import evaluate_fuel_prediction
    evaluate_fuel_prediction(
        cfg, ROOT,
        k2_checkpoint=args.k2_checkpoint,
        k2_fuel_checkpoint=k2_fuel_checkpoint,
        vt_cpfm_config=args.vt_cpfm_config,
        split=args.split,
        data_root=args.data_root,
        output_dir=args.output_dir,
        device=args.device,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
