"""Unweighted full-graph modularity, with noise degree retained in 2m."""
import numpy as np

def graph_modularity(adjacency, labels):
    """Unweighted full-graph modularity; noise degree remains in 2m."""
    labels = np.asarray(labels)
    u, v = np.nonzero(np.triu(adjacency, 1))
    m = len(u)
    q = 0.0
    same = (labels[u] == labels[v]) & (labels[u] >= 0)
    if m:
        degree = np.asarray(adjacency.sum(axis=1), float)
        valid = labels >= 0
        if valid.any():
            _, c = np.unique(labels[valid], return_inverse=True)
            k = np.bincount(c, weights=degree[valid])
            q = float(same.sum() / m - np.sum((k / (2 * m)) ** 2))
    return q
