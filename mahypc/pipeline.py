"""In-memory end-to-end pipeline and optional content-addressed geometry cache."""
import hashlib
import json
from pathlib import Path

import numpy as np
from .config import validate
from .representation import prepare
from .geometry import distances, ac_tree, LINKS
from .partition import partition
from .evaluation import Evaluation
from .search import run_rl
from .metrics import graph_modularity


DATASET_CATEGORIES = {
    'r15': 'Shapes',
    'asymmetric': 'Shapes',
    'spambase': 'Tabular features',
    'bbcsport': 'Multi-view / multimodal',
    'aloi': 'Multi-view / multimodal',
    'digit_product': 'Multi-view / multimodal',
    'yaleface': 'Image clustering',
}


def demo_data(name):
    if name not in DATASET_CATEGORIES:
        raise ValueError('Built-in datasets: ' + ', '.join(DATASET_CATEGORIES))
    path = Path(__file__).resolve().parent.parent / 'data' / f'{name}.npz'
    with np.load(path, allow_pickle=False) as data:
        return data['X'].copy(), data['y'].copy()


def prepare_data(features, truth, name='array', category='Tabular features', cache_dir=None):
    """Build the same distance domain, regional trees, and representation metadata.

    Only the input features and category identify geometry; truth never affects
    reduction, partition selection, grouping, or distance-domain construction.
    """
    features = np.asarray(features, dtype=np.float64)
    truth = np.asarray(truth)
    if features.ndim != 2 or truth.shape != (len(features),) or len(features) < 2:
        raise ValueError('Expected an N x D feature array and N labels, N >= 2')
    identity = hashlib.sha256(features.tobytes() + str(features.shape).encode() + category.encode()).hexdigest()
    cache_path = None if cache_dir is None else Path(cache_dir) / f'{identity}.npz'
    cache_hit = cache_path is not None and cache_path.is_file()
    if cache_hit:
        with np.load(cache_path, allow_pickle=False) as z:
            metadata = json.loads(z['metadata'].item())
            x, d = z['points'].copy(), z['distances'].copy()
            parts = {key: z[key].copy() for key in ['regions', 'modules', 'raw_tree', 'uncertainty', 'groups', 'neighbors']}
            parts.update(k=metadata['k'], scan=metadata['scan'])
            meta, domain = metadata['meta'], metadata['domain']
            trees = {name: {'ids': z[f'{name}__ids'].copy(), **{link: z[f'{name}__{link}'].copy() for link in LINKS}}
                     for name in metadata['tree_names']}
    else:
        x, meta = prepare(features, category)
        d = np.empty((len(x), len(x)), dtype=np.float64)
        for i in range(0, len(x), 256):
            d[i:i + 256] = distances(x[i:i + 256], x)
        np.fill_diagonal(d, 0.)
        parts = partition(x, d)
        nn = parts['neighbors']
        rows = np.arange(len(x))
        near = np.asarray(d[rows, nn[:, min(4, nn.shape[1] - 1)]])
        far = np.asarray(d[rows, nn[:, min(127, nn.shape[1] - 1)]])
        positive = np.r_[near[near > 0], far[far > 0]]
        low = max(float(np.quantile(near, .01)), float(positive.min()) if len(positive) else 1e-12, 1e-12)
        high = max(float(np.quantile(far, .99)), low * 1.000001)
        scale = max(float(np.median(np.asarray(d[rows, nn[:, min(9, nn.shape[1] - 1)]]))), 1e-12)
        domain = dict(eps_low=low, eps_high=high, distance_scale=scale, labels_used=False)
        trees = {}
        for key, ids in [('global', np.arange(len(x)))] + [(f'region_{r}', np.flatnonzero(parts['regions'] == r)) for r in np.unique(parts['regions'])]:
            dd = d if len(ids) == len(x) else np.asarray(d[np.ix_(ids, ids)])
            trees[key] = dict(ids=ids, **{link: ac_tree(dd, link) for link in LINKS})
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {key: parts[key] for key in ['regions', 'modules', 'raw_tree', 'uncertainty', 'groups', 'neighbors']}
            payload.update(points=x, distances=d, metadata=json.dumps(dict(meta=meta, domain=domain, k=parts['k'], scan=parts['scan'], tree_names=list(trees))))
            for key, tree in trees.items():
                for field, value in tree.items(): payload[f'{key}__{field}'] = value
            temp = cache_path.with_suffix('.tmp')
            with temp.open('wb') as stream: np.savez_compressed(stream, **payload)
            temp.replace(cache_path)
    meta.update(points_sha256=hashlib.sha256(x.tobytes()).hexdigest(), labels_sha256=hashlib.sha256(truth.tobytes()).hexdigest())
    adjacency = np.zeros((len(x), len(x)), dtype=bool)
    nn = parts['neighbors'][:, :parts['k']]
    adjacency[np.repeat(np.arange(len(x)), parts['k']), nn.ravel()] = True
    adjacency |= adjacency.T
    np.fill_diagonal(adjacency, False)
    return dict(name=name, x=x, y=truth, d=d, regions=parts['regions'], meta=meta, domain=domain,
                trees=trees, partition=parts, adjacency=adjacency, geometry_cache_hit=cache_hit)


def run(config, features=None, truth=None, cache_dir=None):
    validate(config)
    if features is None:
        features, truth = demo_data(config['dataset'])
    if truth is None:
        raise ValueError('Support-label training requires a truth vector')
    data = prepare_data(features, truth, config['dataset'], config['category'], cache_dir)
    algo = config['base_algo'].upper()
    if algo not in ['DBSCAN', 'AC']:
        raise ValueError('base_algo must be dbscan or ac')
    ev = Evaluation(data, algo, config['seed'], config['search']['B_max'])
    run_rl(ev, ev.bounds, ev.budget, config['seed'], config['search'])
    result = dict(base_algo=algo, dataset=config['dataset'], seed=config['seed'],
                  n_samples=len(data['x']), n_regions=len(ev.spaces), k_star=int(data['partition']['k']),
                  best_round=ev.best_detail['best_round'], n_clusters=ev.best_detail['n_clusters'],
                  noise_ratio=ev.best_detail['noise_ratio'], selection_score=ev.best_obj,
                  heldout_nmi=ev.best_nmi, heldout_ari=ev.best_ari,
                  graph_modularity=graph_modularity(data['adjacency'], ev.best_labels),
                  selected_regions=ev.best_detail['best_params'], global_labels=ev.best_labels.tolist(),
                  support_mask_sha256=ev.mask_hash, support_count=int(ev.mask.sum()),
                  heldout_count=int((~ev.mask).sum()), geometry_cache_hit=data['geometry_cache_hit'],
                  partition_scan=data['partition']['scan'], diagnostics=ev.diagnostics,
                  history=[{k: v for k, v in row.items() if k != 'round_sec'} for row in ev.rows], config=config)
    return result
