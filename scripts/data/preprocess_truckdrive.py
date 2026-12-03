"""Run: python -m scripts.data.preprocess_truckdrive --help"""
import argparse
from data_pipeline.truckdrive.preprocess import load_config,preprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/data/truckdrive.yaml'); p.add_argument('--raw-root'); p.add_argument('--output-root'); p.add_argument('--scene-ids',nargs='+'); p.add_argument('--smoke',action='store_true')
    a=p.parse_args(); preprocess(load_config(a.config),a.raw_root,a.output_root,a.scene_ids,a.smoke)

if __name__=='__main__': main()
