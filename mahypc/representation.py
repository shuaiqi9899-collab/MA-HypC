"""Label-free feature preprocessing and Poincare ball embedding."""
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD


def prepare(x, category='Tabular features'):
    """Impute missing entries, cap dimension at 64, and map points into radius 0.5."""
    n = x.shape[0]
    original_dim = x.shape[1]
    if sparse.issparse(x):
        if x.shape[1] > 64:
            x = TruncatedSVD(n_components=min(64, n - 1), random_state=20261105).fit_transform(x)
        else:
            x = x.toarray()
    else:
        x = np.asarray(x, dtype=np.float64).copy()
        med = np.nanmedian(x, axis=0)
        med = np.nan_to_num(med)
        missing = np.where(~np.isfinite(x))
        x[missing] = med[missing[1]]
        live = np.std(x, axis=0) > 1e-12
        x = x[:, live]
        if category == 'Tabular features':
            x = (x - x.mean(axis=0)) / x.std(axis=0)
        if x.shape[1] > 64:
            x = PCA(n_components=min(64, n - 1), svd_solver='randomized', random_state=20261105).fit_transform(x)
    x = np.asarray(x, dtype=np.float64)
    center = x.mean(axis=0)
    z = x - center
    r = np.linalg.norm(z, axis=1)
    a = float(np.arctanh(.5) / r.max())
    p = z * (np.tanh(a * r) / np.maximum(r, 1e-300))[:, None]
    if not np.all(np.isfinite(p)) or np.max(np.linalg.norm(p, axis=1)) > .5000000001:
        raise ValueError('Invalid Poincare map')
    back = p * (np.arctanh(np.linalg.norm(p, axis=1)) / np.maximum(np.linalg.norm(p, axis=1), 1e-300) / a)[:, None] + center
    error = float(np.max(np.abs(back - x)))
    assert error < 1e-8 * max(1., np.max(np.abs(x)))
    return p, dict(n=n, original_dimension=original_dim, dimension=p.shape[1], curvature=-1,
                   max_radius=.5, a=a, center=center.tolist(), roundtrip_max_abs=error)
