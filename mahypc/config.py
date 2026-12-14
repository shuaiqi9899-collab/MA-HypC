"""Read and validate the MA-HypC configuration."""
import json
from pathlib import Path


def load_config(path):
    config = json.loads(Path(path).read_text())
    validate(config)
    return config


def validate(config):
    expected_top = {'dataset', 'base_algo', 'seed', 'category', 'search', 'representation', 'partition', 'evaluation'}
    if set(config) != expected_top:
        raise ValueError('Unknown or missing top-level configuration fields')
    search = config['search']
    expected_search = {'L', 'T_max', 'B_max', 'E_max', 'scale_steps', 'scale_radii',
                       'max_action_attempts', 'gamma', 'tau', 'eta', 'exploration_noise',
                       'replay_capacity', 'replay_min_size', 'batch_size', 'update_budget_multiplier'}
    if set(search) != expected_search:
        raise ValueError('Unknown or missing search hyperparameters')
    if search['L'] != 3 or len(search['scale_steps']) != 3 or len(search['scale_radii']) != 3:
        raise ValueError('MA-HypC requires exactly three scales')
    if search['E_max'] is not None:
        raise ValueError('MA-HypC has no separate episode cap; E_max must remain null')
    for name in ['T_max', 'B_max', 'max_action_attempts', 'replay_capacity', 'replay_min_size',
                 'batch_size', 'update_budget_multiplier']:
        if not isinstance(search[name], int) or search[name] < 1:
            raise ValueError(f'{name} must be a positive integer')
    if not 1 <= search['B_max'] <= 30:
        raise ValueError('Global evaluation budget must be at most 30')
    if search['replay_min_size'] > search['replay_capacity']:
        raise ValueError('Replay warmup exceeds its capacity')
    if not 0 <= search['gamma'] <= 1 or not 0 <= search['tau'] <= 1:
        raise ValueError('gamma and tau must lie in [0, 1]')
    if search['eta'] <= 0 or search['exploration_noise'] < 0:
        raise ValueError('Invalid learning rate or exploration noise')
    if any(not isinstance(v, int) or v < 1 for v in search['scale_steps'] + search['scale_radii']):
        raise ValueError('Scale steps and radius multipliers must be positive integers')
    # Preprocessing, partitioning and evaluation use fixed default parameters.
    # Reject unsupported settings instead of silently ignoring them.
    fixed = {
        'representation': {'max_dimensions': 64, 'pca_seed': 20261105, 'max_radius': .5},
        'partition': {'k_candidates': [10, 20, 40, 80, 160], 'max_neighbors': 160,
                      'block_size': 128, 'module_size_cleanup': 2, 'group_eps': .3},
        'evaluation': {'support_fraction': .2},
    }
    for section, expected in fixed.items():
        if config[section] != expected:
            raise ValueError(f'{section} differs from the fixed default parameters')
