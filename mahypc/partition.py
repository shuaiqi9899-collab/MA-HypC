"""Directed weighted k-NN, entropy scale selection, and module grouping."""
import numpy as np
import torch
from sklearn.cluster import DBSCAN
from ._entropy import GraphSparse, Partitioning, OperatorPropagation

def partition(x, d):
    torch.set_num_threads(1)
    n = len(x)
    kmax = min(160, n - 1)
    neigh = np.empty((n, kmax), dtype=np.int32)
    for start in range(0, n, 128):
        stop = min(n, start + 128)
        block = np.asarray(d[start:stop]).copy()
        block[np.arange(stop - start), np.arange(start, stop)] = np.inf
        ids = np.argpartition(block, kmax - 1, axis=1)[:, :kmax]
        order = np.argsort(np.take_along_axis(block, ids, axis=1), axis=1, kind='stable')
        neigh[start:stop] = np.take_along_axis(ids, order, axis=1)
    candidates = sorted(set((min(k, n - 1) for k in [10, 20, 40, 80, 160])))
    records = []
    states = []
    for k in candidates:
        dst = np.repeat(np.arange(n), k)
        src = neigh[:, :k].ravel()
        ew = np.exp2(-np.asarray(d[src, dst]) / max(float(np.asarray(d[src, dst]).mean()), 1e-15))
        edges = torch.tensor(np.c_[src, dst], dtype=torch.long)
        weights = torch.tensor(ew, dtype=torch.float64)
        stationary = torch.bincount(edges[:, 0], weights, minlength=n) + torch.bincount(edges[:, 1], weights, minlength=n)
        stationary /= stationary.sum()
        g = GraphSparse(edges, weights, stationary)
        optim = OperatorPropagation(Partitioning(g, None))
        optim.perform(m_scale=n)
        raw = optim.enc.node_id.numpy().copy()
        entropy = float(optim.enc.structural_entropy(reduction='sum', norm=True) / (k * n))
        records.append(dict(k=k, modules=len(np.unique(raw)), score=entropy))
        states.append((raw, optim))
    local = [i for i in range(1, len(records) - 1) if records[i]['score'] < records[i - 1]['score'] and records[i]['score'] < records[i + 1]['score']]
    if local:
        chosen = min(local, key=lambda i: records[i]['score'])
    else:
        from collections import Counter
        counts = Counter((r['modules'] for r in records))
        modal = max(counts, key=lambda a: (counts[a], -a))
        chosen = next((i for i, r in enumerate(records) if r['modules'] == modal))
    raw, optim = states[chosen]
    modules = raw.copy()
    sizes = np.bincount(modules)
    normal = np.flatnonzero(sizes[modules] > 2)
    if len(normal):
        for j in np.flatnonzero(sizes <= 2):
            ids = np.flatnonzero(modules == j)
            if len(ids):
                modules[ids] = modules[normal[np.argmin(d[np.ix_(ids, normal)], axis=1)]]
    _, modules = np.unique(modules, return_inverse=True)
    optim.enc.node_id = torch.tensor(modules, dtype=torch.long)
    uncertainty = optim.enc.structural_entropy(reduction='module').numpy() / (np.bincount(modules) * records[chosen]['k'])
    groups = DBSCAN(eps=0.3, min_samples=1).fit_predict(uncertainty[:, None])
    regions = groups[modules]
    return dict(regions=regions, modules=modules, raw_tree=raw, uncertainty=uncertainty, groups=groups, neighbors=neigh, k=records[chosen]['k'], scan=records)
