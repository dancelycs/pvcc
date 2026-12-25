"""Rebuild the numerical comparisons and simultaneous intervals from pair scores."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PRIMARY = ["tum", "sixth", "ark"]
OTHERS = ["rgbd", "seven", "fresh", "holdout"]
COUNTS = dict(tum=271, sixth=324, ark=969, rgbd=82, seven=270, fresh=318, holdout=322, mesh=108)
METHODS = "fps base wse wse_lloyd wpd wlop wlop_uniform samplenet samplenet_lloyd fusion fusion_L wpd_opt wse_lloyd_opt wlop_uniform_opt samplenet_lloyd_opt fusion_opt lds lds_L lds_opt".split()
LABELS = "FPS FPS-L WSE WSE-L WPD WLOP WLOP-U SampleNet-G SampleNet-G-L Fusion Fusion-L WPD+ WSE-L+ WLOP-U+ SampleNet-G-L+ Fusion+ LDS-Hilbert LDS-Hilbert-L LDS-Hilbert+".split()
FAMILIES = {"direct": METHODS[:11] + METHODS[16:18], "shared": METHODS[11:16] + METHODS[18:]}
CODES = dict(zip(METHODS, "ABCDEFGHIJKLMNOPQRS"), final="Proposed")
BUDGETS = [400, 800, 1600]
KEY = ["case", "k", "method"]


def manifest():
    return pd.read_csv(DATA / "cases.csv.gz", dtype={"unit": str, "video": str, "gap": "Int64"})


def read_scores(path):
    return pd.read_csv(path, float_precision="round_trip")


def group(t, ds):
    sub, condition, cols = (
        ("scene", "density", ["weak", "dist", "p95"])
        if ds == "mesh"
        else ("video", "gap", ["shift", "raw", "auc", "solo"])
    )
    g = (
        t.groupby(["method", "k", condition, "unit", sub])[cols]
        .mean()
        .groupby(level=[0, 1, 2, 3])
        .mean()
    )
    g.index.names = ["method", "k", "condition", "unit"]
    return g


def load(scores):
    cases = manifest()
    assert cases.groupby("dataset").size().to_dict() == COUNTS
    assert cases.case.is_unique and not scores.duplicated(KEY).any()
    assert set(scores.case) == set(cases.case) and set(scores.k) == set(BUDGETS)
    t = scores.merge(cases, on="case", validate="m:1")
    groups = {}
    for ds, a in t.groupby("dataset"):
        assert set(CODES) <= set(a.method)
        assert a.groupby(["method", "k"]).size().eq(COUNTS[ds]).all()
        assert len(a) == COUNTS[ds] * 3 * a.method.nunique()
        required = ["weak", "dist", "p95"] if ds == "mesh" else ["shift", "raw", "auc"]
        assert np.isfinite(a[required]).all().all()
        if ds != "mesh":
            assert a.solo.isna().groupby(a.case).nunique().eq(1).all()
        groups[ds] = group(a, ds)
    return groups


def paired(data, metric, controls, family):
    # All methods share each stratified bootstrap draw, preserving within-unit pairing.
    rng = np.random.default_rng(230722)
    maxima = np.zeros(10000)
    rows = []
    for ds, t in data.items():
        a = t[metric].unstack(["method", "k", "condition"])
        ids = rng.integers(len(a), size=(10000, len(a)))
        for m in controls:
            for k, c in a["final"].columns:
                diff = a["final", k, c] - a[m, k, c]
                v = diff.to_numpy()
                mu = diff.mean()
                se = diff.sem()
                assert diff.count() > 1 and np.isfinite(mu)
                if se > 1e-12:
                    boot = np.nanmean(v[ids], axis=1)
                    assert np.isfinite(boot).all()
                    maxima = np.maximum(maxima, np.abs(boot - mu) / se)
                rows.append(
                    dict(
                        dataset=ds,
                        family=family,
                        metric=metric,
                        control=m,
                        k=k,
                        condition=c,
                        n=diff.count(),
                        delta=mu,
                        se=se,
                        better_units=int(
                            (diff < 0 if metric in ("dist", "p95") else diff > 0).sum()
                        ),
                    )
                )
    q = np.quantile(maxima, 0.95)
    z = pd.DataFrame(rows)
    z["critical"] = q
    z["lo"] = z.delta - z.se * q
    z["hi"] = z.delta + z.se * q
    lower = metric in ("dist", "p95")
    z["positive"] = z.delta < 0 if lower else z.delta > 0
    z["clear"] = z.hi < 0 if lower else z.lo > 0
    z["adverse"] = z.lo > 0 if lower else z.hi < 0
    return z


def pool(data, controls, title):
    rng = np.random.default_rng(250525)
    # Shared indices across methods, conditions and both endpoints within a cohort.
    values = {}
    for ds, u in data.items():
        groups = sorted(set(u.index.get_level_values("unit")))
        index = rng.integers(0, len(groups), (10000, len(groups)))
        for metric in ("shift", "solo"):
            table = u[metric].unstack(["method", "k", "condition"]).reindex(groups)
            for m in controls:
                diff = (table["final"] - table[m]).to_numpy()
                assert diff.shape == (len(groups), 6)
                mean = np.nanmean(diff, axis=0).mean()
                boot = np.nanmean(diff[index], axis=1).mean(axis=1)
                assert np.isfinite(boot).all()
                values.setdefault((m, metric), []).append(np.r_[mean, boot])
    dist = np.array([np.mean(v, axis=0) for v in values.values()])
    mean = dist[:, 0]
    boot = dist[:, 1:]
    se = np.std(boot, axis=1, ddof=1)
    assert se.min() > 0
    q = np.quantile(np.max(np.abs((boot - mean[:, None]) / se[:, None]), axis=0), 0.95)
    return pd.DataFrame(
        [
            dict(
                cohort=title,
                control=m,
                metric=metric,
                delta=mu,
                lo=mu - q * s,
                hi=mu + q * s,
                critical=q,
            )
            for (m, metric), mu, s in zip(values, mean, se)
        ]
    )


def report(scores, dest):
    if dest.resolve().is_relative_to(DATA):
        raise ValueError("Choose a separate output directory")
    groups = load(scores)
    dest.mkdir(parents=True, exist_ok=True)
    key = pd.DataFrame(
        {"method": list(CODES), "code": list(CODES.values()), "label": LABELS + ["Proposed"]}
    )
    key.to_csv(dest / "methods.csv", index=False)
    units = pd.concat(groups, names=["dataset"])
    units.to_csv(dest / "units.csv")
    means = units.groupby(level=[0, 1, 2, 3]).mean()
    means.to_csv(dest / "means.csv")
    means.groupby(level=[0, 1]).mean().to_csv(dest / "pooled_means.csv")
    means.loc["mesh"].groupby(level=[0, 1]).mean()[["weak", "dist", "p95"]].to_csv(
        dest / "projection.csv"
    )
    means.loc["holdout"].groupby(level=0).mean()[["shift", "solo", "raw", "auc"]].to_csv(
        dest / "ablations.csv"
    )
    pub = {ds: g.loc[list(CODES)] for ds, g in groups.items()}
    medians = {}
    for ds in PRIMARY + OTHERS:
        per = pub[ds]["shift"].unstack("method")[list(CODES)].groupby(level="unit").mean()
        medians[ds] = per.median()
    pd.DataFrame(medians).rename(index=CODES).to_csv(dest / "medians.csv")
    rows = []
    pooled = []
    for batch in [PRIMARY] + [[ds] for ds in OTHERS + ["mesh"]]:
        tag = "primary" if len(batch) > 1 else batch[0]
        data = {ds: pub[ds] for ds in batch}
        for fam, arms in FAMILIES.items():
            for metric in data[batch[0]]:
                rows.append(paired(data, metric, arms, fam))
            if tag != "mesh":
                pooled.append(pool(data, arms, tag + "_" + fam))
    contrasts = pd.concat(rows, ignore_index=True)
    contrasts.to_csv(dest / "contrasts.csv", index=False)
    pd.concat(pooled, ignore_index=True).to_csv(dest / "aggregate.csv", index=False)
    batch = np.where(
        contrasts.dataset.isin(PRIMARY),
        "primary",
        np.where(contrasts.dataset == "mesh", "mesh", "other"),
    )
    summary = (
        contrasts.assign(batch=batch)
        .groupby(["batch", "family", "metric"])
        .agg(
            n=("delta", "size"),
            better=("positive", "sum"),
            clear=("clear", "sum"),
            adverse=("adverse", "sum"),
        )
    )
    summary.to_csv(dest / "summary.csv")
    b = {"holdout": groups["holdout"]}
    extra = [
        "observed",
        "unblended",
        "fps_split",
        "fps_split_L",
        "wpd_split",
        "wpd_split_opt",
        "fusion_split",
        "fusion_split_opt",
    ]
    internal = [
        "binary",
        "entry",
        "fixed",
        "free",
        "joint",
        "no_exchange",
        "observed",
        "recovered",
        "resolved",
        "unbounded",
    ]
    a = {
        "fresh": groups["fresh"]
        .drop("final", level="method")
        .rename(index={"recovered": "final"}, level="method")
    }
    pd.concat(
        [
            pool(b, internal, "holdout_internal"),
            pool(b, extra, "paired"),
            pool(b, ["wse_seed", "scrambled"], "initialization"),
            pool(a, ["no_recovery", "unrestricted", "analytic"], "fresh_ablation"),
        ]
    ).to_csv(dest / "ablation_effects.csv", index=False)
    # These are original wall times and motion diagnostics, separate from recomputed scores.
    time = pd.read_csv(DATA / "timing.csv")
    assert len(time) == 567 and not time.duplicated(KEY).any()
    time.groupby(["method", "k"]).ms.median().unstack().to_csv(dest / "timing.csv")
    diagnostic = (
        scores.query("method=='final'")
        if "fraction" in scores
        else pd.read_csv(DATA / "motion.csv.gz")
    )
    m = diagnostic.merge(manifest()[["case", "dataset"]], on="case", validate="m:1")
    main = means.loc[PRIMARY].groupby(level=["method", "k"]).mean()["shift"].unstack()
    main.loc[list(CODES) + ["fixed"]].rename(index=CODES).to_csv(dest / "cost_recall.csv")
    examples = pd.read_csv(DATA / "examples.csv", index_col="method")
    sample = scores.query("k==800").set_index(["case", "method"])
    for col in examples:
        uid = col.removesuffix("_miss").removesuffix("_recall")
        metric = (
            "miss" if col.endswith("_miss") else ("weak" if col.endswith("_recall") else "shift")
        )
        if metric in sample:
            examples[col] = sample.loc[uid, metric].reindex(examples.index)
    examples.rename(index=CODES).to_csv(dest / "examples.csv")
    assert (
        not m.duplicated(["case", "k"]).any() and len(m) == 7992 and m.regional_floor.min() >= -1e-8
    )
    m["partial_pct"] = 100 * m.partial / m.k
    m.groupby(["dataset", "k"])[
        [
            "fraction",
            "partial_pct",
            "mean_motion",
            "any_violation",
            "global_violation",
            "regional_violation",
        ]
    ].mean().to_csv(dest / "motion.csv")
    m[m.dataset.isin(["holdout", "mesh"])].groupby(["dataset", "k"]).any_violation.agg(
        ["sum", "size"]
    ).to_csv(dest / "violation_counts.csv")
    print(summary.loc[summary.index.get_level_values("metric").isin(["shift", "weak"])])
    print("Wrote", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=DATA / "scores.csv.gz")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    report(read_scores(args.scores), args.out)
