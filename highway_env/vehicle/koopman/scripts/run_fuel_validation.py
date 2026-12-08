"""Dedicated fuel prediction validation; does not train or change checkpoints."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/koopman/experiment.yaml')
    p.add_argument('--standard-k2',required=True,help='Ordinary K2 checkpoint; training split may differ from the evaluation split')
    p.add_argument('--k2-fuel',default=None,help='Default: experiment.yaml outputs.checkpoints/k2/best.pt')
    p.add_argument('--vt-config',default='configs/train/diffusion.yaml')
    p.add_argument('--split',choices=('val','test'),default='test')
    p.add_argument('--data-root',default=None)
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--output',default=None)
    a=p.parse_args()
    import yaml
    from highway_env.vehicle.koopman.evaluation.fuel_validation import evaluate
    from highway_env.vehicle.koopman.data.shared_split import resolve
    cfg=yaml.safe_load(resolve(ROOT,a.config).read_text(encoding='utf-8'))
    vt=yaml.safe_load(resolve(ROOT,a.vt_config).read_text(encoding='utf-8'))['control']['losses']['fuel']['parameters']
    fuel=resolve(ROOT,a.k2_fuel or (Path(cfg['outputs']['checkpoints'])/'k2/best.pt'))
    out=resolve(ROOT,a.output or (Path(cfg['outputs']['evaluation'])/'fuel_prediction_validation'/a.split))
    evaluate(cfg,ROOT,resolve(ROOT,a.standard_k2),fuel,vt,out,a.split,a.data_root,a.device,a.batch_size)
    return 0

if __name__=='__main__': raise SystemExit(main())
