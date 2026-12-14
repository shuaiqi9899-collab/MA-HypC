"""Exact global/indexed DBSCAN traversal; original tie order retained."""
import numpy as np
from numba import njit

@njit(cache=False)
def dbscan_stream(d, eps, minimum):
    n = len(d)
    core = np.zeros(n, np.bool_)
    for i in range(n):
        count = 0
        for j in range(n):
            if d[i, j] <= eps:
                count += 1
        core[i] = count >= minimum
    labels = np.full(n, -1, np.int32)
    cluster = 0
    queue = np.empty(n, np.int64)
    for i in range(n):
        if not core[i] or labels[i] >= 0:
            continue
        labels[i] = cluster
        queue[0] = i
        head = 0
        tail = 1
        while head < tail:
            a = queue[head]
            head += 1
            for j in range(n):
                if labels[j] < 0 and d[a, j] <= eps:
                    labels[j] = cluster
                    if core[j]:
                        queue[tail] = j
                        tail += 1
        cluster += 1
    return labels

@njit(cache=False)
def indexed(d, ids, eps, minimum):
    n = len(ids)
    core = np.zeros(n, np.bool_)
    for i in range(n):
        count = 0
        for j in range(n):
            if d[ids[i], ids[j]] <= eps:
                count += 1
        core[i] = count >= minimum
    labels = np.full(n, -1, np.int32)
    cluster = 0
    queue = np.empty(n, np.int64)
    for i in range(n):
        if not core[i] or labels[i] >= 0:
            continue
        labels[i] = cluster
        queue[0] = i
        head = 0
        tail = 1
        while head < tail:
            a = queue[head]
            head += 1
            for j in range(n):
                if labels[j] < 0 and d[ids[a], ids[j]] <= eps:
                    labels[j] = cluster
                    if core[j]:
                        queue[tail] = j
                        tail += 1
        cluster += 1
    return labels

def run(d, ids, eps, minimum):
    if len(ids) == len(d):
        return dbscan_stream(d, eps, minimum)
    return indexed(d, ids, eps, minimum)
