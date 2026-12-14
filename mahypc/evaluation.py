"""Support-only incumbent selection, held-out scoring, and global labels."""
import hashlib
import time
import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from .geometry import LINKS
from . import geometry as _geometry

T = 30

def stratified_mask(y, seed, fraction=0.2):
    """Per-class deterministic sampling, shared across algorithms and methods.

    Round class quotas, retain >=1 support and >=1 held-out item per class.
    Singleton classes fail loudly instead of silently dropping a class.
    """
    mask = np.zeros(len(y), dtype=bool)
    rng = np.random.default_rng(int(seed))
    for label in np.unique(y):
        ids = np.flatnonzero(y == label)
        if len(ids) < 2:
            raise ValueError(f'Cannot stratify singleton class {label}')
        count = min(len(ids) - 1, max(1, int(np.floor(fraction * len(ids) + 0.5))))
        mask[rng.permutation(ids)[:count]] = True
    return mask

def support_score(truth, labels):
    if len(truth) < 2 or not np.any(labels >= 0):
        return 0.0
    return float(normalized_mutual_info_score(truth, labels))

class ClusterSpace:
    """Two canonical integer coordinates mapping to DBSCAN or AC parameters."""

    def __init__(self, data, algo, region=None):
        self.data, self.algo = (data, algo)
        self.region = None if region is None else int(region)
        self.ids = np.arange(len(data['y'])) if region is None else np.flatnonzero(data['regions'] == region)
        self.n = len(self.ids)
        if not self.n:
            raise ValueError('Empty region')
        self.eps = np.geomspace(data['domain']['eps_low'], data['domain']['eps_high'], 126)
        self.minimum = np.unique(np.rint(np.geomspace(1, max(1, min(128, self.n - 1)), 126))).astype(int)
        if algo not in ['DBSCAN', 'AC']:
            raise ValueError(algo)
        self.bounds = np.array([[0, 125], [0, 3 if algo == 'AC' else len(self.minimum) - 1]])
        self.initial = np.array([63, 2 if algo == 'AC' else np.argmin(abs(self.minimum - 10))])
        self.trees = {}
        if algo == 'AC':
            payload = data['trees']['global' if region is None else f'region_{region}']
            if not np.array_equal(payload['ids'], self.ids):
                raise ValueError('Tree/sample ordering mismatch')
            self.trees = {link: payload[link].copy() for link in LINKS}
            global_trees = data['trees']['global']
            self.upper = np.array([max(float(global_trees[k][-1, 2]), 1e-12) if len(global_trees[k]) else 1.0 for k in LINKS])
            for link, tree in self.trees.items():
                if tree.shape != (self.n - 1, 4) or not np.isfinite(tree).all():
                    raise ValueError(f'Invalid {link} tree')
        self.last_labels = None
        self.last_p = None
        self.best_labels, self.last_score = (None, 0.0)
        self.seen = set()
        self.points = data['x'] if region is None else data['x'][self.ids]
        self.best_score, self.best_p = (-np.inf, self.initial.copy())

    def restore_best(self):
        """Episode reset: restore a known configuration without a new fit."""
        self.last_p, self.last_labels = (self.best_p.copy(), self.best_labels)
        self.last_score = self.best_score

    def canonical(self, p):
        p = np.asarray(p, dtype=float)
        if p.shape != (2,) or not np.isfinite(p).all():
            raise ValueError(f'Expected two finite parameters, got {p}')
        return np.clip(np.rint(p), self.bounds[:, 0], self.bounds[:, 1]).astype(int)

    def physical(self, p):
        p = self.canonical(p)
        if self.algo == 'DBSCAN':
            return dict(eps=float(self.eps[p[0]]), min_samples=int(self.minimum[p[1]]), metric='hyperbolic_geodesic')
        return dict(distance_threshold=float(p[0] / 125 * self.upper[p[1]]), linkage=LINKS[p[1]], threshold_index=int(p[0]), ward_definition='Ward.D2(sqrt(d_H)); pairwise dispersion')

    def fit(self, p):
        p = self.canonical(p)
        if self.algo == 'AC':
            return _geometry.cut(self.trees[LINKS[p[1]]], self.n, self.physical(p)['distance_threshold'])
        from .dbscan import run
        return run(self.data['d'], self.ids, float(self.eps[p[0]]), int(self.minimum[p[1]]))

class Evaluation:

    def __init__(self, data, algo, seed, budget=T):
        self.started = self.tick = time.perf_counter()
        self.data, self.algo, self.method, self.seed = (data, algo, 'MA', int(seed))
        self.mask = stratified_mask(data['y'], seed)
        self.budget = int(budget)
        if not 1 <= self.budget <= T:
            raise ValueError('Budget must be between 1 and 30')
        self.mask_hash = hashlib.sha256(self.mask.tobytes()).hexdigest()
        parts = list(np.unique(data['regions']))
        self.spaces = [ClusterSpace(data, algo, r) for r in parts]
        self.bounds = self.spaces[0].bounds.copy()
        self.rows = []
        self.best_obj = -np.inf
        self.best_nmi = self.best_ari = None
        self.best_labels = self.best_detail = None
        self.states = {}
        self.local_states = {}
        self.diagnostics = dict(fit_calls=0, state_truncations=0, max_state_clusters=0)

    def __call__(self, parameters):
        limit = self.budget
        if len(self.rows) >= limit:
            raise RuntimeError(f'Global clustering budget exhausted ({limit})')
        proposed = parameters
        if len(proposed) != len(self.spaces):
            raise ValueError('One candidate (or stopped-region None) required per region')
        merged = np.full(len(self.data['y']), -1, dtype=np.int32)
        offset, physical = (0, [])
        for space, p in zip(self.spaces, proposed):
            if p is not None:
                space.last_p = space.canonical(p)
                space.last_labels = space.fit(space.last_p)
                self.diagnostics['fit_calls'] += 1
                space.seen.add(tuple(space.last_p))
            if space.last_labels is None:
                raise ValueError('Every region must be initialized in round 1')
            labels = space.last_labels
            local = self.mask[space.ids]
            score = support_score(self.data['y'][space.ids][local], labels[local]) * np.mean(labels >= 0)
            space.last_score = float(score)
            if score > space.best_score:
                space.best_score, space.best_p = (float(score), space.last_p.copy())
                space.best_labels = labels.copy()
            keep = labels >= 0
            _, codes = np.unique(labels[keep], return_inverse=True)
            merged[space.ids[keep]] = codes + offset
            offset += len(np.unique(labels[keep]))
            physical.append(dict(region=space.region, **space.physical(space.last_p)))
        obj = support_score(self.data['y'][self.mask], merged[self.mask]) * np.mean(merged >= 0)
        heldout = ~self.mask
        nmi = float(normalized_mutual_info_score(self.data['y'][heldout], merged[heldout]))
        ari = float(adjusted_rand_score(self.data['y'][heldout], merged[heldout]))
        if obj > self.best_obj:
            self.best_obj, self.best_nmi, self.best_ari = (float(obj), nmi, ari)
            self.best_labels = merged.copy()
            self.best_detail = dict(best_round=len(self.rows) + 1, best_params=physical, n_clusters=offset, noise_ratio=float(np.mean(merged < 0)))
        now = time.perf_counter()
        self.rows.append(dict(algo=self.algo, dataset=self.data['name'], method='MA', seed=self.seed, round=len(self.rows) + 1, obj_score=float(obj), nmi=nmi, ari=ari, best_nmi=self.best_nmi, best_ari=self.best_ari, round_sec=now - self.tick))
        self.tick = now
        return float(obj)

    def state(self, index, p, bounds):
        """Build the 7D parameter-position state and (D+2)D hyperbolic cluster states."""
        space = self.spaces[index]
        labels = space.last_labels
        geo = _geometry
        x = space.points
        if index not in self.states:
            self.states[index] = geo.mean(x)
        center = self.states[index]
        meta = self.data['meta']
        scale = max(float(self.data['domain']['distance_scale']), 1e-12)
        key = (index, hashlib.sha256(labels.tobytes()).hexdigest())
        if key not in self.local_states:
            order = np.argsort(labels, kind='stable')
            groups = np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)
            count = len(groups)
            self.diagnostics['max_state_clusters'] = max(self.diagnostics['max_state_clusters'], count)
            if count > 128:
                self.diagnostics['state_truncations'] += 1
                groups = sorted(groups, key=lambda ids: (-len(ids), int(labels[ids[0]])))[:128]
            local = []
            for ids in groups:
                m = geo.mean(x[ids])
                radius = np.linalg.norm(m)
                chart = m * (np.arctanh(radius) / max(radius, 1e-300) / meta['a']) + np.asarray(meta['center'])
                local.append([float(geo.distances(m[None], center[None])[0, 0]) / scale, len(ids) / 100] + chart.tolist())
            self.local_states[key] = (count, local)
        count, local = self.local_states[key]
        global_state = []
        for j, (value, (low, high)) in enumerate(zip(p, bounds)):
            divisor = max(int(space.bounds[j, 1]), 1)
            global_state.extend([value / divisor, (value - low) / divisor, (high - value) / divisor])
        global_state.append(count / len(labels))
        return [[global_state], local]
