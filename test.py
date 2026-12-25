"""Dataset-free checks for inference, coverage constraints, and the score archive."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from metrics import capped, h
from report import DATA, read_scores, report
from resample import certificate, geometry, predict, project, proposals, refit


def synthetic():
    rng = np.random.default_rng(316)
    x = rng.uniform(-550, 550, (2, 8192, 3))
    x[:, :, 0] += np.array([-230, 230])[:, None]
    x[:, :, 2] = np.sin(x[:, :, 0] / 100) * 40 + 0.08 * x[:, :, 1] + rng.normal(size=(2, 8192))
    return x


def test_model():
    x = synthetic()
    origin = x.reshape(-1, 3).mean(0)
    c = x.reshape(-1, 3) - origin
    g = geometry(c)
    for k in (400, 800, 1600):
        y = predict(x, k)
        entry = proposals(c, k, g)
        endpoint = refit(entry, g)[0]
        sites, stats = project(entry, endpoint, g, 2, True, False)
        np.testing.assert_allclose(y, sites + origin, atol=1e-9, rtol=0)
        assert certificate(entry, sites, g)[4:].min() >= -1e-8
        assert len(np.unique(y, axis=0)) == k and 0 <= stats["fraction"] <= 1
    for bad in [x[:, :100], np.zeros_like(x), np.full_like(x, np.nan)]:
        with np.testing.assert_raises(ValueError):
            predict(bad)
    a = np.array([[0, 0, 0], [60, 0, 0], [101, 0, 0]], float)
    np.testing.assert_allclose(h(capped(a, np.zeros((1, 1, 3)))), [[1, 0.5, 0]])


def test_archive():
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)
        scores = read_scores(DATA / "scores.csv.gz")
        assert len(scores) == 187674
        report(scores, dest)
        summary = pd.read_csv(dest / "summary.csv").set_index(["batch", "family", "metric"])
        assert summary.loc["primary", "direct", "shift"].tolist() == [234, 234, 230, 0]
        assert summary.loc["primary", "shared", "shift"].tolist() == [108, 107, 103, 0]
        assert len(pd.read_csv(dest / "aggregate.csv")) == 190
        assert len(pd.read_csv(dest / "contrasts.csv")) == 3534
        a = pd.read_csv(dest / "projection.csv").set_index(["method", "k"])
        np.testing.assert_allclose(
            a.loc[("final", 800), ["weak", "dist"]], [70.861, 2.384], atol=0.0005
        )
        b = pd.read_csv(dest / "ablations.csv").set_index("method")
        np.testing.assert_allclose(b.loc["final"], [78.38, 73.58, 80.73, 70.46], atol=0.005)


if __name__ == "__main__":
    test_model()
    test_archive()
    print("Inference, constraints, metrics and archive checks passed.")
