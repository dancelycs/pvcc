"""Fit the 48-feature gain regressor on the 188 training pairs from 3RScan."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from datasets import info, inputs
from resample import ROOT, costs, fpsample, gain_exchange, infer_scale, refine, voxel


def training_pair(root, r):
    with ZipFile(root / "3RScan" / r.unit / "sequence.zip") as f:
        x, raw, _ = inputs(f, info(f), 10000 + r.i, r.slot, r.gap)
    ids = fpsample.bucket_fps_kdline_sampling(x.astype("f"), 800, h=6, start_idx=0)
    seed = refine(x, x[ids])
    sites, source, target, features = gain_exchange(
        x, seed, infer_scale(x, 800), None, training=True
    )
    labels = []
    for view in raw:
        probes = voxel(view)
        weights = np.full(len(probes), 800 / len(probes))
        labels.append(costs(sites, probes, weights, source, target)[:, 0])
    return features.astype("f"), np.mean(labels, axis=0)


def fit(root, dest):
    rows = pd.read_csv(ROOT / "data/train.csv")
    assert len(rows) == 188 and rows.unit.nunique() == 95
    data = [training_pair(root, r) for r in rows.itertuples()]
    x = np.vstack([a for a, b in data])
    y = np.concatenate([b for a, b in data])
    reg = HistGradientBoostingRegressor(
        max_iter=90,
        max_leaf_nodes=15,
        learning_rate=0.1,
        min_samples_leaf=100,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=38119,
    )
    reg.fit(x, y)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("xb") as f:
        joblib.dump(reg, f)
    from resample import model

    error = np.max(abs(reg.predict(x) - model.predict(x)))
    print("Maximum prediction difference from supplied weights:", error)
    np.testing.assert_allclose(error, 0, atol=1e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results/gain.joblib")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.root.resolve()):
        parser.error("Keep outputs separate from input data")
    fit(args.root, args.out)
