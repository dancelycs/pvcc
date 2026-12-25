"""Independent scoring on withheld sensor points or Replica surface probes."""

from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from resample import NATIVE, D, ct, h

SHIFTS = np.array(list(product([0.0, 10.0], repeat=3)))
dist = ct.CDLL(str(NATIVE / "dist19.so")).capped
dist.argtypes = [ct.c_int] * 3 + [D, D, D]
dist.restype = None


def capped(p, sites):
    p = np.ascontiguousarray(p, dtype="d")
    assert np.max(np.abs(p)) < 1e7 and np.max(np.abs(sites)) < 1e7
    assert (
        sites.ndim == 3
        and sites.shape[2] == 3
        and sites.flags.c_contiguous
        and sites.dtype == np.float64
    )
    d = np.empty((len(sites), len(p)))
    dist(len(p), len(sites), sites.shape[1], p.ravel(), sites.ravel(), d.ravel())
    return d


def aggregate(q, nodes):
    # Integer keys avoid sorting three separate columns. All coordinates in mm.
    key = np.floor(q / 20).astype(np.int64)
    key -= key.min(0)
    id0 = (key[:, 0] * (key[:, 1].max() + 1) + key[:, 1]) * (key[:, 2].max() + 1) + key[:, 2]
    _, i = np.unique(id0, return_inverse=True)
    cnt = np.bincount(i)
    pts = np.column_stack([np.bincount(i, t) for t in q.T]) / cnt[:, None]
    return pts, cnt / nodes


def regions(x, pr):
    side = np.split(x, 2)
    return [cKDTree(side[1 - i]).query(t)[0] > 50 for i, t in enumerate(pr)]


def harmonic(a, b):
    return np.divide(2 * a * b, a + b, where=(a + b) > 0, out=np.zeros_like(a))


def area(d, e, low, high):
    # Each distance triggers a jump. Merge the jumps, allowing zero length
    # intervals for ties. Distances exactly at high need no event.
    u = d[(d > low) & (d < high)]
    v = e[(e > low) & (e < high)]
    x = np.concatenate(([low], u, v, [high]))
    order = np.argsort(x, kind="stable")
    p = np.cumsum(order[:-1] <= len(u)) + int((d <= low).sum()) - 1
    q = np.arange(len(p)) + int((e <= low).sum()) + int((d <= low).sum()) - p
    score = harmonic(p * (100.0 / len(d)), q * (100.0 / len(e)))
    return score @ np.diff(x[order]) / (high - low)


def measurements(row, names, sites, x, refs):
    uid = row.case
    k = sites.shape[1]
    assert (
        sites.shape == (len(names), k, 3)
        and sites.dtype == np.float64
        and sites.flags.c_contiguous
        and np.isfinite(sites).all()
    )
    raw, q = refs
    values = []
    for side in raw:
        banks = [side] + [aggregate(side - shift, 1)[0] + shift for shift in SHIFTS]
        vals = []
        for j in range(0, len(banks), 3):
            group = banks[j : j + 3]
            d = capped(np.vstack(group), sites)
            t = np.cumsum([0] + list(map(len, group)))
            for lo, hi in zip(t[:-1], t[1:]):
                vals.append(h(d[:, lo:hi]).mean(1) * 100)
        values.append(np.stack(vals))
    weak = np.minimum(*values)
    mean = (values[0] + values[1]) / 2
    pr = [aggregate(t, 1)[0] for t in raw]
    mask = regions(x, pr)
    reg = np.full(len(sites), np.nan)
    if all(m.any() for m in mask):
        reg = np.minimum(*[h(capped(p[m], sites)).mean(1) * 100 for m, p in zip(mask, pr)])
    e = capped(q, sites)
    d = cKDTree(q).query(sites.reshape(-1, 3), distance_upper_bound=100.0)[0].reshape(len(names), k)
    result = []
    for i, m in enumerate(names):
        result.append(
            dict(
                case=uid,
                unit=row.unit,
                video=row.video,
                slot=row.slot,
                gap=row.gap,
                method=m,
                unique=len(np.unique(sites[i], axis=0)),
                raw=weak[0, i],
                grid=weak[1, i],
                shift=weak[2:, i].mean(),
                phase=weak[1:, i].mean(),
                span=np.ptp(weak[1:, i]),
                mean=mean[1, i],
                solo=reg[i],
                auc=area(d[i], e[i], 20.0, 100.0),
                precision=100 * h(d[i]).mean(),
                recall=100 * h(e[i]).mean(),
            )
        )
    return result


def surface(names, sites, refs):
    import open3d as o3d

    triangles, origin, probes = refs
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(
        o3d.core.Tensor(triangles.reshape(-1, 3)),
        o3d.core.Tensor(np.arange(3 * len(triangles), dtype=np.uint32).reshape(-1, 3)),
    )
    d = (
        scene.compute_distance(
            o3d.core.Tensor((sites - origin).reshape(-1, 3).astype("f")), nthreads=1
        )
        .numpy()
        .reshape(len(sites), -1)
    )
    assert np.isfinite(d).all() and np.max(np.linalg.norm(sites - origin, axis=2) + d) < 3500
    distances = np.stack([cKDTree(y).query(np.asarray(probes))[0] for y in sites])
    scores = 100 * h(distances).mean(2)
    misses = 100 * (distances > 100).mean((1, 2))
    return [
        dict(method=m, weak=r.min(), miss=miss, dist=dist.mean(), p95=np.quantile(dist, 0.95))
        for m, r, dist, miss in zip(names, scores, d, misses)
    ]
