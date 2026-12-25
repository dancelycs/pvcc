"""Fixed-budget resampling of two aligned XYZ clouds in millimeters."""

import ctypes as ct
from pathlib import Path

import fpsample
import joblib
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
NATIVE = ROOT / "build"
model = joblib.load(ROOT / "weights/gain.joblib")
Q4 = 3.672060748850897
K = 800
arr = D = np.ctypeslib.ndpointer(dtype="d", flags="C_CONTIGUOUS")
I = np.ctypeslib.ndpointer(dtype="i", flags="C_CONTIGUOUS")

compose = ct.CDLL(str(NATIVE / "move15.so")).compose15
compose.argtypes = [ct.c_int] * 4 + [I, I, D, D, I, I, I, D, D, ct.c_int, I, D]
compose.restype = ct.c_int

lib = ct.CDLL(str(NATIVE / "overlap19.so")).overlaps
lib.argtypes = [ct.c_int, D, ct.c_double, D, D]
lib.restype = None

accel = ct.CDLL(str(NATIVE / "accelerate.so")).accelerate23
accel.argtypes = [ct.c_int, ct.c_int, arr, arr, arr]
accel.restype = None


kernel = ct.CDLL(str(NATIVE / "kernel.so")).recover25
kernel.argtypes = [ct.c_int] * 3 + [arr] * 7 + [ct.c_int, arr, ct.c_int, arr]
kernel.restype = ct.c_int

func = ct.CDLL(str(NATIVE / "finish.so")).finish25
func.argtypes = (
    [ct.c_int, ct.c_int, arr, np.ctypeslib.ndpointer(dtype="i", flags="C_CONTIGUOUS")]
    + [arr] * 9
    + [ct.c_int, arr, arr]
)
func.restype = None


line = ct.CDLL(str(NATIVE / "line.so")).line26
line.argtypes = (
    [ct.c_int] * 2
    + [arr, np.ctypeslib.ndpointer(dtype="i", flags="C_CONTIGUOUS")]
    + [arr] * 8
    + [ct.c_int, arr, arr]
)
line.restype = ct.c_int


def lloyd(p, w, c, r):
    loss = []
    for step in range(6):
        d, i = cKDTree(c).query(p)
        t = w * (d <= 2 * r)
        loss.append(np.dot(w, np.minimum(d, 2 * r) ** 2) / w.sum())
        if step == 5:
            break
        s = np.bincount(i, weights=t, minlength=len(c))
        m = np.column_stack([np.bincount(i, weights=t * x, minlength=len(c)) for x in p.T])
        c = np.divide(m, s[:, None], where=s[:, None] > 0, out=c.copy())
    assert np.max(np.diff(loss)) < 1e-7
    return c, loss


def refine(x, z):
    return lloyd(x, np.ones(len(x)), z, 50.0)[0]


def infer_scale(x, k):
    d4 = cKDTree(x).query(x, k=5)[0][:, 4]
    return np.median(d4) * np.sqrt(len(x) / (k * Q4))


def voxel(q):
    _, i = np.unique(np.floor(q / 20).astype(int), axis=0, return_inverse=True)
    i = i.ravel()
    return np.column_stack([np.bincount(i, t) for t in q.T]) / np.bincount(i)[:, None]


def candidates(x, seed, s):
    k = len(seed)
    d, i = cKDTree(seed).query(x)
    mask = d <= 2 * s
    x, i = x[mask], i[mask]

    def centers(a, size):
        n = np.bincount(a, minlength=size)
        return np.column_stack([np.bincount(a, v, minlength=size) for v in x.T]) / np.maximum(
            n[:, None], 1
        ), n > 0

    mu, ok = centers(i, k)
    t = x - mu[i]
    cov = np.stack([np.bincount(i, u * v, minlength=k) for u in t.T for v in t.T], 1).reshape(
        k, 3, 3
    )
    axis = np.linalg.eigh(cov)[1][:, :, -1]
    part = (t * axis[i]).sum(1) > 0.0
    split, valid = centers(i * 2 + part, 2 * k)
    cand = np.vstack([seed, mu[ok], split[valid]])
    parent = np.r_[np.arange(k), np.flatnonzero(ok), np.flatnonzero(valid) // 2]
    _, idx = np.unique(cand, axis=0, return_index=True)
    idx.sort()
    assert np.array_equal(idx[:k], np.arange(k))
    return cand[idx], parent[idx].astype("i")


def h(d):
    return np.clip((100.0 - d) / 80.0, 0.0, 1.0)


def bc(idx, wt, n):
    return np.bincount(idx, wt, minlength=n)


def graph(points, Y):
    z = cKDTree(Y).sparse_distance_matrix(cKDTree(points), 100.0, output_type="coo_matrix").tocsr()
    z.data = h(z.data)
    return z


def mix(views, K=K):
    return np.vstack(views), np.concatenate([np.full(len(t), K * 0.5 / len(t)) for t in views])


def costs(Y, points, weights, r=None, u=None, g=None, K=K):
    # costs contain the removed mass, standalone gain, and recovery
    # of mass that would otherwise be lost by deleting the old site.
    d, ids = cKDTree(Y[:K]).query(points, 2)
    best, second = h(d).T
    owner = ids[:, 0]
    loss = bc(owner, weights * (best - second), K)
    if g is None:
        g = graph(points, Y)
    if r is None:
        inc = np.maximum(0, g.data - best[g.indices]) * weights[g.indices]
        s = np.r_[0.0, np.cumsum(inc)]
        return loss, np.diff(s[g.indptr])
    mat = g[u]
    i = mat.indices
    t = np.repeat(np.arange(len(r), dtype="i"), np.diff(mat.indptr))
    old = best[i]
    val = mat.data
    gain = bc(t, weights[i] * np.maximum(0, val - old), len(r))
    recover = bc(
        t,
        weights[i] * np.where(owner[i] == r[t], np.maximum(0, np.minimum(old, val) - second[i]), 0),
        len(r),
    )
    return np.column_stack([gain + recover - loss[r], gain, loss[r], recover])


def layout(x, seed, s):
    K = len(seed)
    Y, parent = candidates(x, seed, s)
    views = np.split(x, 2)
    v = [voxel(t) for t in views]
    pts, w = mix(v, K)
    g = graph(pts, Y)
    loss, addition = costs(Y, pts, w, g=g, K=K)
    alt = np.arange(K, len(Y), dtype="i")
    src = np.argsort(loss, kind="stable")[: len(alt)]
    dst = alt[np.argsort(-addition[K:], kind="stable")[: len(src)]]
    mask = src != parent[dst]
    r = np.r_[parent[K:], src[mask]].astype("i")
    u = np.r_[alt, dst[mask]].astype("i")
    return Y, r, u, v, pts, w, g


def features(x, seed, s, plan=None):
    K = len(seed)
    Y, r, u, v, pts, w, g = layout(x, seed, s)
    if plan is not None:
        r, u = plan(Y, r, u, pts, w, g)
    base = costs(Y, pts, w, r, u, g, K)
    raw = costs(Y, x, np.full(len(x), K / len(x)), r, u, K=K)
    views = np.split(x, 2)
    feat = [base, raw]
    dense = []
    near = []
    sub = []
    for a, t in enumerate(views):
        tree = cKDTree(t)
        d = tree.query(Y, 9)[0][:, [0, 3, 8]]
        neigh = tree.query_ball_point(Y, s, return_length=True)
        near.append(np.c_[d / s, np.log1p(neigh)])
        d = tree.query_ball_point(t, s / 2, return_length=True)
        dense.append((1.0 / d) * (K / 2) / np.sum(1.0 / d))
        sub.append(costs(Y, v[a], np.full(len(v[a]), K / len(v[a])), r, u, K=K))
    feat.extend([costs(Y, x, np.concatenate(dense), r, u, K=K), np.abs(sub[0] - sub[1])])
    for z in (np.minimum(*near), np.maximum(*near)):
        feat.extend([z[r], z[u], z[u] - z[r]])
    d0 = cKDTree(seed).query(Y, 3)[0]
    feat.extend(
        [
            d0[r, 1:] / s,
            d0[u] / s,
            np.linalg.norm(Y[r] - Y[u], axis=1)[:, None] / s,
            np.full((len(r), 1), s),
            (np.arange(len(r)) >= len(Y) - K)[:, None],
        ]
    )
    X = np.hstack(feat)
    assert np.isfinite(X).all()
    return Y, r, u, X


def apply(Y, r, u, g, w, delta, prior, update=True, K=K):
    order = np.argsort(-prior, kind="stable").astype("i")
    out = np.empty(K, "i")
    diff = np.full(len(r), np.nan)
    n = compose(
        g.shape[1],
        len(Y),
        K,
        len(r),
        g.indptr,
        g.indices,
        g.data,
        w,
        r,
        u,
        order,
        np.ascontiguousarray(delta, dtype="d"),
        np.ascontiguousarray(prior, dtype="d"),
        int(update),
        out,
        diff,
    )
    assert n == np.isfinite(diff).sum() == (out >= K).sum() and len(set(out)) == K
    return Y[out], diff


def gain_exchange(x, seed, s, model, training=False):
    K = len(seed)
    # Retain both within-cell candidates and exchanges between sites in the same view group.
    views = np.split(x, 2)
    d = np.stack([cKDTree(t).query(seed)[0] for t in views])
    group = np.where(np.max(d, axis=0) <= 50, 2, d.argmin(0))
    centers, parent = candidates(x, seed, s)
    cache = {}

    def plan(Y, r, u, pts, w, g):
        np.testing.assert_array_equal(centers, Y)
        loss, gain = costs(Y, pts, w, g=g, K=K)
        alt = np.arange(K, len(Y), dtype="i")
        src = [parent[K:]]
        dst = [alt]
        for label in range(3):
            cand = alt[group[parent[alt]] == label]
            old = np.flatnonzero(group == label)
            old = old[np.argsort(loss[old], kind="stable")[: len(cand)]]
            new = cand[np.argsort(-gain[cand], kind="stable")[: len(old)]]
            valid = old != parent[new]
            src.append(old[valid])
            dst.append(new[valid])
        cache.update(g=g, w=w)
        return np.concatenate(src).astype("i"), np.concatenate(dst).astype("i")

    Y, r, u, X = features(x, seed, s, plan)
    if training:
        return Y, r, u, X
    prior = X[:, 0] if model is None else model.predict(X.astype("f"))
    return apply(Y, r, u, cache["g"], cache["w"], X[:, 0], prior, K=K)[0]


class Resolution:
    @staticmethod
    def trust(X):
        # Fourth nearest neighbor distance, taking the better observed view per
        # endpoint, then the less resolved endpoint of the replacement pair.
        if X.shape[1] != 48:
            raise ValueError("Expected analytic15 feature layout")
        d4 = np.maximum(X[:, 17], X[:, 21]).astype("d") * X[:, -2]
        return (20.0 / np.maximum(20.0, d4)) ** 2

    @classmethod
    def predict(cls, X):
        alpha = cls.trust(X)
        output = X[:, 0].astype("d")
        mask = alpha < 1
        if mask.any():
            output[mask] += (1 - alpha[mask]) * (model.predict(X[mask]) - output[mask])
        return output


def start(c, k, learner):
    seed = refine(c, c[fpsample.bucket_fps_kdline_sampling(c.astype("f"), k, h=6, start_idx=0)])
    return gain_exchange(c, seed, infer_scale(c, k), learner)


def utility(q, y):
    return h(cKDTree(y).query(q, distance_upper_bound=100.0)[0])


def moments(q):
    q = np.ascontiguousarray(q, dtype="d")
    rho = np.empty(len(q))
    mu = np.empty_like(q)
    lib(len(q), q.ravel(), 20.0, rho, mu.ravel())
    assert np.isfinite(mu).all() and rho.min() >= 1.0
    return mu, rho / 4.0


def patch(x):
    d, idx = cKDTree(x).query(x, k=13)
    z = x[idx]
    centers = z.mean(1)
    z -= centers[:, None]
    l, v = np.linalg.eigh(z.transpose(0, 2, 1) @ z)
    dirs = v[:, :, 1:].transpose(0, 2, 1) * (
        np.minimum(d[:, 4], 100.0)[:, None, None] / np.sqrt(2.0)
    )
    q = np.ascontiguousarray(
        np.concatenate([x[:, None] + dirs, x[:, None] - dirs], axis=1).reshape(-1, 3)
    )
    _, rho = moments(q)
    confidence = np.clip(1 - l[:, 0] / np.maximum(l[:, 1], 1.0e-12), 0, 1)
    weight = np.stack(
        [-np.expm1(-rho) / rho, 1 / rho, (1 - (1 - confidence.repeat(4)) * np.exp(-rho)) / rho]
    )
    area = np.clip(d[:, 12], 1.0, 100.0) ** 2 * np.pi / 12.0
    rel = weight[2]
    w_area = area.repeat(4)
    # The normalized geometric mean minimizes the sum of reverse KL divergences.
    weight = np.vstack([weight, np.sqrt(rel * w_area), w_area])
    weight *= 400 / weight.sum(1, keepdims=True)
    # Correct sparse-observation censoring at the smallest tolerance.
    completeness = -np.expm1(-np.pi * 20**2 / area)
    corrected = rel / (1 - confidence.repeat(4) * (1 - completeness.repeat(4)))
    corrected *= 400 / corrected.sum()
    weight = np.vstack([weight, corrected])
    return q, weight, centers, v[:, :, 0], confidence, np.sqrt(np.maximum(l[:, 0], 0) / 13), rho


def geometry(c):
    parts = [patch(side) for side in np.split(c, 2)]
    q = np.vstack([a[0] for a in parts])
    w = np.hstack([a[1] for a in parts])
    u, n, t, noise = [np.concatenate([a[j] for a in parts]) for j in [2, 3, 4, 5]]
    # Only observation-supported initial positions. Half a support radius per cell.
    _, idx = np.unique(np.floor(c / 50).astype("i"), axis=0, return_index=True)
    rho = np.concatenate([a[6] for a in parts])
    mask = np.concatenate(
        [
            cKDTree(x).query(nodes, distance_upper_bound=50.00001)[0] > 50
            for nodes, x in zip(np.split(q, 2), np.split(c, 2)[::-1])
        ]
    )
    hi = mask * w[1]
    lo = hi * (1 - (1 - t.repeat(4)) * np.exp(-rho))
    return q, w, (cKDTree(c), u, n, t, noise), np.ascontiguousarray(c[idx]), lo, hi


def localize(y, pca, threshold=False):
    tree, mu, n, t, noise = pca
    d, i = tree.query(y, k=12)
    diff = mu[i] - y[:, None]
    resid = np.einsum("ijk,ijk->ij", diff, n[i])
    # Local consensus on the normal correction. Anchor each plane to its
    # neighborhood centroid. Discard the component parallel to the surface.
    w = t[i] ** 2 / np.maximum(d, 1.0) ** 2
    if threshold:
        # Only correct the excess beyond the local normal scatter.
        resid = np.sign(resid) * np.maximum(np.abs(resid) - noise[i], 0)
    return y + (n[i] * (resid * w)[:, :, None]).sum(1) / np.maximum(
        w.sum(1, keepdims=True), 1.0e-15
    )


def fast(y, measure):
    q, w = measure
    y = y.copy(order="C")
    wt = np.ascontiguousarray(w * (len(y) / 800))
    accel(len(q), len(y), q, wt, y)
    return y


def exchange(y, q, w, r, lo, hi, cand, policy, check=True, record=False):
    z = y.copy(order="C")
    audit = np.empty(13)
    trace = np.empty((len(y) if record else 1, 10))
    n = kernel(
        len(q), len(y), len(cand), q, w, r, lo, hi, z, cand, policy, audit, int(record), trace
    )
    if check:
        delta = utility(q, z) - utility(q, y)
        for offset, wt in [(0, w), (4, r)]:
            before = audit[offset : offset + 2]
            after = audit[offset + 2 : offset + 4]
            assert np.max(np.abs((delta * wt).reshape(2, -1).sum(1) - (after - before))) < 1.0e-8
            assert after.min() >= before.min() - 1.0e-8 and after.sum() >= before.sum() - 1.0e-8
        worst = (delta * np.where(delta < 0, hi, lo)).reshape(2, -1).sum(1)
        assert np.all(worst >= audit[8:10] - 1.0e-8) and audit[8:10].min() >= -1.0e-8
    return (
        z,
        dict(nswap=n, rescued=audit[10], different=audit[11], overlap=audit[12]),
        trace[:n] if record else None,
    )


def proposals(c, k, g):
    return fast(start(c, k, Resolution), (g[0], g[1][2]))


def certificate(a, b, g):
    x = utility(g[0], a)
    y = utility(g[0], b)
    d = y - x
    vals = []
    for w in (g[1][5], g[1][2]):
        v = (x * w).reshape(2, -1).sum(1)
        t = (y * w).reshape(2, -1).sum(1)
        assert t.sum() >= v.sum() - 1.0e-8 and t.min() >= v.min() - 1.0e-8
        vals.extend(t - v)
    vals.extend((np.where(d < 0, g[5], g[4]) * d).reshape(2, -1).sum(1))
    assert min(vals[4:]) >= -1.0e-8
    return np.array(vals)


def finish_guard(s, g, mode=1, check=True, entry=None):
    q, w, pca, cand, lo, hi = g
    fine = fast(s, (q, w[2]))
    proj = localize(fine, pca, True)
    dist, own = cKDTree(s).query(q, distance_upper_bound=100.0)
    audit = np.empty(8)
    out = np.empty_like(s)
    ref = s if mode != 2 else entry
    base = utility(q, ref) if mode == 2 else np.empty(1)
    func(
        len(q),
        len(s),
        q,
        own.astype("i"),
        dist,
        w[5],
        w[2],
        lo,
        hi,
        s,
        fine,
        proj,
        out,
        mode,
        audit,
        base,
    )
    if check:
        assert np.all(certificate(ref, out, g) >= audit[:6] - 1.0e-8)
    return out, dict(nfine=audit[6], nproj=audit[7])


def refit(rel, g, verify=True):
    q, w, pca, cand, lo, hi = g
    z, stats, _ = exchange(rel, q, w[5], w[2], lo, hi, cand, 2, verify)
    y, extras = finish_guard(z, g, 2, verify, rel)
    stats.update(extras)
    if verify:
        stats["floor"] = certificate(rel, y, g)[4:].min()
    return y, z, stats


def allocation(A, s, motion2):
    # Free steps have no negative component. All other gains are optional.
    free = np.min(A, axis=1) >= 0
    room = np.maximum(s + A[free].sum(0), 0.0)
    loss = np.maximum(-A, 0.0)
    weight = np.maximum(motion2, 1.0e-14)
    t = np.ones(len(A))
    for c, b in zip(loss.T, room):
        if c.sum() <= b:
            continue
        idx = c > 0
        if b == 0:
            t[idx] = 0.0
            continue
        ratio = c[idx] / weight[idx]
        order = np.argsort(ratio)
        mass = c[idx][order]
        z = np.maximum(0.0, np.cumsum(mass) - b) / np.cumsum(mass * ratio[order])
        lam = z.max()
        t[idx] = np.minimum(t[idx], np.maximum(0.0, 1.0 - lam * ratio))
    assert (s + A.T @ t).min() >= -1.0e-8
    return t


def project(entry, src, g, mode=2, check=True, local=True):
    q, w, pca, cand, lo, hi = g
    dest = localize(src, pca, not local)
    dist, idx = cKDTree(src).query(q, distance_upper_bound=100.0)
    base = utility(q, entry)
    audit = np.empty(16)
    t = np.empty((len(src), 8) if mode == 2 else len(src))
    n = line(
        len(q),
        len(src),
        q,
        idx.astype("i"),
        dist,
        base,
        w[5],
        w[2],
        lo,
        hi,
        src,
        dest,
        mode,
        t,
        audit,
    )
    if n < 0:
        raise RuntimeError("infeasible input")
    if mode == 2:
        t = allocation(t, audit[:8], np.sum((src - dest) ** 2, 1))
    out = src + (dest - src) * t[:, None]
    if check:
        certificate(entry, out, g)
    return out, dict(
        fraction=float(t.mean()),
        partial=int(((t > 1.0e-8) & (t < 1.0 - 1.0e-8)).sum()),
        mean_motion=float(np.linalg.norm(out - src, axis=1).mean()),
    )


def predict(x, k=800):
    x = pair(np.asarray(x), k)
    o = x.mean(0)
    c = np.ascontiguousarray(x - o)
    if np.abs(c).max() >= 1.0e7:
        raise ValueError("Coordinate outside range")
    g = geometry(c)
    rel = proposals(c, k, g)
    y = refit(rel, g, False)[0]
    z = project(rel, y, g, 2, False, False)[0] + o
    if not np.isfinite(z).all() or len(np.unique(z, axis=0)) != k:
        raise RuntimeError("Invalid output sites")
    return z


def pair(x, k):
    if (
        x.shape not in [(2, 8192, 3), (16384, 3)]
        or x.dtype.kind not in "fiu"
        or k not in (400, 800, 1600)
    ):
        raise ValueError("Expected two 8192 x 3 inputs and K=400,800,1600")
    x = np.ascontiguousarray(x.reshape(-1, 3), dtype="d")
    if not np.isfinite(x).all() or abs(x).max() >= 1e7:
        raise ValueError("Expected finite coordinates within 10 km in mm")
    if any(len(np.unique(side, axis=0)) < k for side in np.split(x, 2)) or infer_scale(x, k) <= 0:
        raise ValueError("Insufficient distinct points")
    return x


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("-k", type=int, choices=[400, 800, 1600], default=800)
    a = parser.parse_args()
    if a.input.suffix == ".npz":
        with np.load(a.input) as f:
            x = f["x"]
    else:
        x = np.load(a.input, allow_pickle=False)
    if a.output.suffix != ".npy":
        parser.error("Expected a new .npy file")
    y = predict(x, a.k)
    with a.output.open("xb") as f:
        np.save(f, y)
