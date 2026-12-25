"""Repeat interleaved timing on the original nine pairs at each budget."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from datasets import load_pair
from methods import public
from report import DATA, ROOT, manifest
from resample import NATIVE, D, I, ct, h, model, moments, predict, start

step = ct.CDLL(str(NATIVE / "accelerate.so")).step18
step.argtypes = [ct.c_int, ct.c_int, D, D, I, D, D, I]
step.restype = ct.c_double


def nodes(x):
    d, i = cKDTree(x).query(x, k=13)
    pts = x[i]
    pts -= pts.mean(1, keepdims=True)
    basis = np.linalg.eigh(pts.transpose(0, 2, 1) @ pts)[1][:, :, 1:].transpose(0, 2, 1)
    dirs = basis * (np.minimum(d[:, 4], 100.0)[:, None, None] / np.sqrt(2.0))
    return np.ascontiguousarray(
        np.concatenate([x[:, None] + dirs, x[:, None] - dirs], axis=1).reshape(-1, 3)
    )


def continuous(seed, measure):
    p, w = measure
    assert p.flags.c_contiguous and w.flags.c_contiguous and np.isclose(w.sum(), len(seed))
    centers = seed.copy(order="C")
    counts = np.zeros(7, "i")
    previous = None
    values = []
    for it in range(6):
        d, owner = cKDTree(centers).query(p, distance_upper_bound=100.000001)
        score = w @ h(d)
        values.append(score)
        if previous is not None:
            assert score >= previous - 1e-8, (score, previous)
        if it == 5:
            break
        delta = step(len(p), len(seed), p.ravel(), w, owner.astype("i"), d, centers.ravel(), counts)
        previous = score + delta
    assert counts.sum() == 5 * len(seed)
    return centers, dict(
        initial=values[0],
        final=values[-1],
        accepted=counts[:5].sum(),
        halved=counts[1:5].sum(),
        rejected=counts[5],
        inactive=counts[6],
        min_step=np.diff(values).min(),
    )


def infer(x, k, m):
    if m == "final":
        return predict(x, k)
    if m == "fixed" or m.endswith("_opt"):
        o = x.mean(0)
        seed = start(x - o, k, model) if m == "fixed" else infer(x, k, m[:-4]) - o
        coords = []
        weights = []
        for side in np.split(x - o, 2):
            q = nodes(side)
            _, rho = moments(q)
            w = -np.expm1(-rho) / rho
            coords.append(q)
            weights.append(w * (400 / w.sum()))
        return continuous(seed, (np.vstack(coords), np.concatenate(weights) * (k / 800)))[0] + o
    return public(x, k, [m])[m]


def benchmark(root, folder):
    torch.set_num_threads(1)
    plan = pd.read_csv(DATA / "timing.csv")
    rows = manifest().set_index("case", drop=False)
    data = {uid: load_pair(root, rows.loc[uid])[0] for uid in plan.case.unique()}
    records = []
    for k, subset in plan.groupby("k"):
        for m in subset.method.unique():
            infer(next(iter(data.values())), k, m)
        torch.cuda.synchronize()
        for uid, group in subset.groupby("case", sort=False):
            x = data[uid]
            for r in group.sort_values("position").itertuples():
                t = perf_counter()
                y = infer(x, k, r.method)
                if r.method.startswith("samplenet"):
                    torch.cuda.synchronize()
                ms = 1000 * (perf_counter() - t)
                assert y.shape == (k, 3) and np.isfinite(y).all()
                records.append(dict(case=uid, k=k, method=r.method, position=r.position, ms=ms))
            print(uid, k, flush=True)
    t = pd.DataFrame(records)
    assert len(t) == 567
    folder.mkdir(exist_ok=True, parents=True)
    t.to_csv(folder / "measurements.csv", index=False)
    t.groupby(["method", "k"]).ms.median().unstack().to_csv(folder / "medians.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "results/timing")
    args = p.parse_args()
    if args.out.resolve().is_relative_to(args.root.resolve()):
        p.error("Keep outputs separate from input data")
    benchmark(args.root, args.out)
