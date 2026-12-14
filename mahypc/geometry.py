"""Poincare geodesics, Frechet states, and Ward.D2(sqrt(d_H))."""
import numpy as np
from scipy.spatial.distance import cdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster

LINKS = ["single", "complete", "average", "ward"]

def distances(x, y):
    a = np.maximum(0.0, cdist(x, y, 'sqeuclidean'))
    den = (1 - np.sum(x * x, axis=1))[:, None] * (1 - np.sum(y * y, axis=1))[None, :]
    return 2 * np.arcsinh(np.sqrt(a / den))

def lorentz(x):
    r = np.sum(x * x, axis=1)
    return np.c_[(1 + r) / (1 - r), 2 * x / (1 - r)[:, None]]

def mobius(x, y):
    xy = np.sum(x * y, axis=-1, keepdims=True)
    xx = np.sum(x * x, axis=-1, keepdims=True)
    yy = np.sum(y * y, axis=-1, keepdims=True)
    return ((1 + 2 * xy + yy) * x + (1 - xx) * y) / (1 + 2 * xy + xx * yy)

def logmap(x, y):
    v = mobius(-x, y)
    r = np.linalg.norm(v, axis=-1, keepdims=True)
    return (1 - np.sum(x * x, axis=-1, keepdims=True)) * np.arctanh(np.minimum(r, 1 - 1e-15)) * v / np.maximum(r, 1e-300)

def expmap(x, v):
    r = np.linalg.norm(v)
    return mobius(x, np.tanh(r / (1 - np.sum(x * x))) * v / max(r, 1e-300))

def mean(x, tol=1e-09, maxiter=128):
    if len(x) == 1:
        return x[0].copy()
    z = lorentz(x).mean(axis=0)
    m = z[1:] / (z[0] + np.sqrt(max(z[0] ** 2 - np.dot(z[1:], z[1:]), 1e-30)))
    value = float(np.mean(distances(m[None], x) ** 2))
    for it in range(maxiter):
        direction = logmap(m, x).mean(axis=0)
        res = 2 * np.linalg.norm(direction) / (1 - np.dot(m, m))
        if res < tol:
            return m
        rate = 1.0
        for _ in range(30):
            proposed = expmap(m, rate * direction)
            new = float(np.mean(distances(proposed[None], x) ** 2))
            if new <= value + 1e-14:
                break
            rate *= 0.5
        if np.linalg.norm(proposed - m) < 1e-13:
            return proposed
        m, value = (proposed, new)
    if res > 1e-06:
        raise ArithmeticError(f'Frechet mean not converged residual={res}')
    return m

def ac_tree(d, kind):
    if len(d) < 2:
        return np.empty((0, 4))
    values = squareform(np.asarray(d), checks=False)
    if kind == 'ward':
        np.sqrt(values, out=values)
    return linkage(values, method=kind, optimal_ordering=False)

def cut(tree, n, t):
    if n < 2:
        return np.zeros(n, dtype=np.int32)
    return fcluster(tree, t=float(t), criterion='distance').astype(np.int32) - 1
