"""Table I configurations and controlled interventions."""

import hashlib
import importlib.util
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

from report import METHODS
from resample import (
    NATIVE,
    ROOT,
    Resolution,
    arr,
    ct,
    fast,
    finish_guard,
    fpsample,
    gain_exchange,
    geometry,
    h,
    infer_scale,
    localize,
    model,
    project,
    proposals,
    refine,
    refit,
    start,
    utility,
)

sp = subprocess
CACHE = NATIVE
P = NATIVE
cd = arr
lib = ct.CDLL(str(NATIVE / "mass.so"))
lib.mass.argtypes = [ct.c_int, cd, ct.c_double, cd, cd]
lib.mass.restype = ct.c_int
fn = ct.CDLL(str(NATIVE / "eliminate.so")).eliminate
fn.argtypes = [ct.c_int, cd, ct.c_int, ct.c_double, cd]
fn.restype = None
move = ct.CDLL(str(NATIVE / "move.so")).move23
move.argtypes = [ct.c_int] * 3 + [arr] * 5 + [ct.c_int, arr]
move.restype = ct.c_int
guard = ct.CDLL(str(NATIVE / "guard.so")).guarded24
guard.argtypes = [ct.c_int] * 3 + [arr] * 7 + [ct.c_int, arr]
guard.restype = ct.c_int
complete = ct.CDLL(str(NATIVE / "complete.so")).complete
complete.argtypes = [ct.c_int] * 3 + [arr, np.ctypeslib.ndpointer("i", flags="C_CONTIGUOUS")]
complete.restype = None


def masses(p, r):
    full, shared = np.empty(len(p)), np.empty(len(p))
    n = lib.mass(len(p), p, r / 4, full, shared)
    assert n > 0 and abs(full.sum() - n) < 1e-6
    assert (full >= shared).all() and abs(shared.sum() - round(shared.sum())) < 1e-6
    return dict(flat=np.ones(len(p)), full=full, gate=(shared > 0).astype(float), shared=shared)


def wse_only(x, k):
    r = 50.0
    area = masses(x, r)["full"].sum() * (r / 4) ** 3 / r
    y = np.empty((k, 3))
    fn(len(x), x, k, area, y)
    return y


def wlop_k(x, k, uniform=False):
    cmd = [str(NATIVE / "wlop"), str(k)] + (["uniform"] if uniform else [])
    z = subprocess.check_output(cmd, input=x.astype("d").tobytes(), timeout=180)
    return np.frombuffer(z, dtype="d").reshape(k, 3)


def wpd(p, K):
    with TemporaryDirectory(dir=CACHE) as d:
        f, g = Path(d) / "in.ply", Path(d) / "out.ply"
        header = f"ply\nformat ascii 1.0\nelement vertex {len(p)}\nproperty float x\nproperty float y\nproperty float z\nend_header"
        np.savetxt(f, p, fmt="%.10g", header=header, comments="")
        res = sp.run(
            [str(CACHE / "wpd_cli"), str(f), str(g), str(K)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res.returncode:
            raise RuntimeError((res.returncode, res.stdout[-250:], res.stderr[-300:]))
        out = np.loadtxt(g, skiprows=10)
        assert out.shape == (K, 3) and np.isfinite(out).all(), out.shape
        return out


def fusion(x, k):
    args = [str(P / "fusion"), str(k)]
    if len(x) == 8192:
        args.append("view")
    else:
        assert len(x) == 16384
    m = np.ascontiguousarray(x / 1000, dtype=np.float32)
    a = subprocess.run(args, input=m.tobytes(), capture_output=True, timeout=60, check=True)
    y = np.frombuffer(a.stdout, dtype=np.float32).reshape(k, 3)
    dist, idx = cKDTree(m).query(y)
    assert dist.max() == 0
    return x[idx]


def scores(q, w, y):
    d = cKDTree(y).query(q, distance_upper_bound=100.0)[0]
    return (w * h(d)).reshape(2, -1).sum(1)


def reallocate(y, q, w, candidates, dual, verify=True, second=None):
    y = y.copy(order="C")
    a = np.empty(8)
    r = w if second is None else second
    n = move(
        len(q),
        len(y),
        len(candidates),
        q,
        w,
        r,
        y,
        candidates,
        2 if second is not None else int(dual),
        a,
    )
    if verify:
        real = scores(q, w, y)
        assert np.all(real >= a[2:4] - 1e-8), (a, real)
        assert a[2:4].sum() >= a[:2].sum() - 1e-8
        if dual:
            assert a[2:4].min() >= a[:2].min() - 1e-8
        if second is not None:
            assert np.all(scores(q, r, y) >= a[6:] - 1e-8) and a[6:].min() >= a[4:6].min() - 1e-8
    return y, n


def update(rel, geom, priority, verify, point=False):
    q, w, pca, cand, lo, hi = geom
    if point:
        lo = hi
    z = rel.copy(order="C")
    a = np.empty(12)
    n = guard(len(q), len(z), len(cand), q, w[5], w[2], lo, hi, z, cand, int(priority), a)
    if verify:
        diff = utility(q, z) - utility(q, rel)
        actual = np.where(diff > 0, lo, hi) * diff
        assert np.all(actual.reshape(2, -1).sum(1) >= a[10:] - 1e-8)
        assert a[10:].min() >= -1e-8
        for idx, wt in [(0, w[5]), (4, w[2])]:
            lower = a[idx + 2 : idx + 4]
            assert np.all((diff * wt).reshape(2, -1).sum(1) >= lower - a[idx : idx + 2] - 1e-8)
            assert (
                lower.min() >= a[idx : idx + 2].min() - 1e-8
                and lower.sum() >= a[idx : idx + 2].sum() - 1e-8
            )
    return localize(fast(z, (q, w[2])), pca, True), n


def continue_from_seed(c, seed):
    g = geometry(c)
    s = infer_scale(c, len(seed))
    rel = fast(gain_exchange(c, seed, s, Resolution), (g[0], g[1][2]))
    y = refit(rel, g, True)[0]
    return project(rel, y, g, 2, True, False)[0]


def fps(x, k):
    return x[fpsample.bucket_fps_kdline_sampling(x.astype("f"), k, h=6, start_idx=0)]


@lru_cache(maxsize=3)
def network(k):
    import torch

    return torch.load(ROOT / "weights" / f"sample{k}.pt", map_location="cuda", weights_only=True)


def samplenet(x, k):
    """Geometry adaptation of SampleNet, using the source-only checkpoint for K."""
    import torch
    import torch.nn.functional as F

    w = network(k)

    def block(y, layer, bn, op):
        z = op(y, w[layer + ".weight"], w[layer + ".bias"])
        return F.relu(
            F.batch_norm(
                z, *[w[bn + "." + s] for s in ["running_mean", "running_var", "weight", "bias"]]
            )
        )

    centered = x - x.mean(0)
    p = (centered / np.linalg.norm(centered, axis=1).max()).astype("f")
    with torch.inference_mode():
        t = torch.from_numpy(p[None]).cuda()
        y = t.transpose(1, 2)
        for j in range(1, 6):
            y = block(y, f"conv{j}", f"bn{j}", F.conv1d)
        y = y.max(2).values
        for j in range(1, 4):
            y = block(y, f"fc{j}", f"bn_fc{j}", F.linear)
        y = F.linear(y, w["fc4.weight"], w["fc4.bias"]).view(1, 3, k).transpose(1, 2)
        d = torch.cdist(y, t, compute_mode="donot_use_mm_for_euclid_dist")
        ids = d.topk(1, largest=False).indices.cpu().numpy().ravel()
    first = np.sort(np.unique(ids, return_index=True)[1])
    out = np.empty(k, "i")
    out[: len(first)] = ids[first]
    complete(len(x), k, len(first), np.ascontiguousarray(p, dtype="d"), out)
    return x[out]


@lru_cache(maxsize=1)
def lds_module():
    source = Path(os.environ.get("LDS_SOURCE", ROOT / "external/sample_methods_3d.py")).resolve()
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != "87ad5ddd6b27c17fb490685d2791d202fc604ab49b354680531065eed4a30c25"
    ):
        raise ValueError("Unexpected LDS-Hilbert source revision")
    spec = importlib.util.spec_from_file_location("lds_author", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hilbert(x, k):
    module = lds_module()
    cwd = Path.cwd()
    try:
        os.chdir(NATIVE)
        return module.bds_sampling(x, k, sort="Hilbert")
    finally:
        os.chdir(cwd)


def public(x, k, requested):
    results = {}
    origin = x.mean(0)
    measure = None

    def one(m):
        nonlocal measure
        if m in results:
            return results[m]
        if m.endswith("_opt"):
            if measure is None:
                q, w, *_ = geometry(x - origin)
                measure = q, w[0]
            y = fast(one(m[:-4]) - origin, measure) + origin
        elif m in ("base", "wse_lloyd", "samplenet_lloyd", "fusion_L", "lds_L"):
            y = refine(x, one("fps" if m == "base" else m.rsplit("_", 1)[0]))
        elif m in ("wlop", "wlop_uniform"):
            y = wlop_k(x, k, m == "wlop_uniform")
        else:
            y = dict(
                fps=fps, wpd=wpd, wse=wse_only, fusion=fusion, samplenet=samplenet, lds=hilbert
            )[m](x, k)
        results[m] = y
        return y

    return {m: one(m) for m in METHODS if m in requested}


def margins(g, base, cur):
    _, w, _, _, lo, hi = g
    d = cur - base
    ans = []
    for mass in [w[5], w[2]]:
        a, b = [(mass * u).reshape(2, -1).sum(1) for u in (base, cur)]
        ans.extend([b.sum() - a.sum(), b.min() - a.min()])
    ans.extend((np.where(d < 0, hi, lo) * d).reshape(2, -1).sum(1))
    return np.asarray(ans)


def variants(x, k, row):
    origin = x.mean(0)
    c = x - origin
    g = geometry(c)
    q, w, pca, cand, lo, hi = g
    entry = proposals(c, k, g)
    y, z, _ = refit(entry, g)
    final, stats = project(entry, y, g, 2, True, False)
    out = {"final": final}
    base = utility(q, entry)
    stats["regional_floor"] = margins(g, base, utility(q, final))[4:].min()
    if row.dataset in ("tum", "sixth", "ark"):
        out["fixed"] = fast(start(c, k, model), (q, w[0]))

    def finish(s):
        return localize(fast(s, (q, w[2])), pca, True)

    def full(s):
        return project(s, refit(s, g)[0], g, 2, True, False)[0]

    if row.dataset in ("mesh", "holdout"):
        out.update(
            recovered=y,
            binary=project(entry, y, g, 1, True, False)[0],
            unbounded=localize(y, pca, True),
        )
        violations = margins(g, base, utility(q, out["unbounded"])) < -1e-8
        stats.update(
            any_violation=violations.any(),
            global_violation=violations[:4].any(),
            regional_violation=violations[4:].any(),
        )
    if row.dataset == "fresh":
        prev = entry.copy()
        guard(len(q), k, len(cand), q, w[5], w[2], lo, hi, prev, cand, 2, np.empty(12))
        observed = fast(start(c, k, None), (q, w[2]))
        out.update(
            recovered=y,
            unrestricted=finish(z),
            no_recovery=finish_guard(prev, g, 2, True, entry)[0],
            analytic=refit(observed, g)[0],
        )
    if row.dataset == "holdout":
        m = start(c, k, model)
        prior = fast(m, (q, w[2]))
        out.update(
            entry=entry,
            fixed=fast(m, (q, w[0])),
            free=fast(m, (q, w[1])),
            joint=finish(reallocate(prior, q, w[5], cand, True, True, w[2])[0]),
            resolved=update(entry, g, 2, True)[0],
            unblended=full(prior),
            observed=full(fast(start(c, k, None), (q, w[2]))),
            no_exchange=project(
                entry, finish_guard(entry, g, 2, True, entry)[0], g, 2, True, False
            )[0],
        )
        rng = np.random.default_rng([261222, int(row.video), int(row.slot), int(row.gap)])
        ids = rng.permutation(len(x))
        pseudo = c[np.r_[np.sort(ids[:8192]), np.sort(ids[8192:])]]
        out["scrambled"] = continue_from_seed(pseudo, refine(c, fps(c, k)))
        out["wse_seed"] = continue_from_seed(c, refine(x, wse_only(x, k)) - origin)
        for name, method in [("fps", fps), ("wpd", wpd), ("fusion", fusion)]:
            split = np.vstack([method(view, k // 2) for view in np.split(x, 2)])
            out[name + "_split"] = split - origin
            if name == "fps":
                out["fps_split_L"] = refine(x, split) - origin
            else:
                out[name + "_split_opt"] = fast(split - origin, (q, w[0]))
    return {name: value + origin for name, value in out.items()}, stats
