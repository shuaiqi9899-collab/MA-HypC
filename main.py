"""Run MA-HypC on a built-in small dataset or a local feature/label NPZ."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for variable in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[variable] = '1'

from mahypc.config import load_config
from mahypc.pipeline import DATASET_CATEGORIES, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-algo', choices=['dbscan', 'ac'])
    parser.add_argument('--config', type=Path, help='JSON configuration (default: configs/default.json)')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--dataset', choices=list(DATASET_CATEGORIES))
    parser.add_argument('--input', type=Path, help='NPZ containing dense X and one-dimensional y')
    parser.add_argument('--cache-dir', type=Path, help='Optional reusable geometry cache')
    parser.add_argument('--output', type=Path, help='Write labels, regional parameters and all metrics as JSON')
    args = parser.parse_args()
    config_path = args.config if args.config is not None else Path(__file__).resolve().parent / 'configs/default.json'
    config = load_config(config_path)
    for name in ['base_algo', 'seed', 'dataset']:
        if getattr(args, name) is not None: config[name] = getattr(args, name)
    if args.dataset is not None and args.config is None:
        config['category'] = DATASET_CATEGORIES[args.dataset]
    features = truth = None
    if args.input is not None:
        if args.dataset is None:
            config['dataset'] = args.input.stem
        import numpy as np
        with np.load(args.input, allow_pickle=False) as data:
            features, truth = data['X'].copy(), data['y'].copy()
    result = run(config, features, truth, args.cache_dir)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n')
    print(text)

if __name__ == '__main__':
    main()
