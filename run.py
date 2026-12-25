"""Evaluate a retained pair, a cohort, or the full benchmark from original data."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from datasets import load_pair
from methods import public, variants
from metrics import measurements, surface
from report import BUDGETS, CODES, COUNTS, DATA, KEY, ROOT, manifest, read_scores
from resample import pair, predict


def evaluate(r, x, ref, k, selected, ablate):
    x = pair(np.asarray(x), k)
    start = perf_counter()
    pred = public(x, k, selected)
    if ablate:
        additional, stats = variants(x, k, r)
        pred.update(additional)
    elif "final" in selected:
        pred["final"] = predict(x, k)
    elapsed = perf_counter() - start
    sites = np.ascontiguousarray(list(pred.values()), dtype="d")
    assert sites.shape == (len(pred), k, 3) and np.isfinite(sites).all()
    if r.dataset == "mesh":
        scores = surface(list(pred), sites, ref)
    else:
        scores = measurements(r, list(pred), sites, x, ref)
    fields = ["weak", "dist", "p95"] if r.dataset == "mesh" else ["shift", "raw", "auc", "solo"]
    frame = pd.DataFrame(scores)[["method", *fields]].assign(case=r.case, k=k)
    if ablate:
        for name, value in stats.items():
            frame[name] = np.where(frame.method == "final", float(value), np.nan)
    if r.dataset == "mesh":
        frame["miss"] = [s["miss"] for s in scores]
    print(r.case, k, len(pred), "methods, %.2f s before scoring" % elapsed, flush=True)
    return frame, pred


def check(t, ref):
    keys = t.set_index(KEY).sort_index()
    if "fraction" in t:
        a = t[t.method == "final"].set_index(["case", "k"])
        b = read_scores(DATA / "motion.csv.gz").set_index(["case", "k"]).loc[a.index]
        np.testing.assert_allclose(
            a[b.columns].astype(float), b.astype(float), atol=1e-7, rtol=0, equal_nan=True
        )
    if "miss" in t:
        examples = pd.read_csv(DATA / "examples.csv", index_col="method")
        for row in t[t.k == 800].itertuples():
            name = row.case + "_miss"
            if name in examples and row.method in examples.index:
                np.testing.assert_allclose(row.miss, examples.loc[row.method, name], atol=1e-8)
    diff = []
    for cols, tolerance in [
        (["shift", "raw", "auc", "solo"], 1e-7),
        (["weak", "dist", "p95"], 1e-5),
    ]:
        if cols[0] not in keys:
            continue
        a = keys[cols].dropna(how="all")
        if not len(a):
            continue
        b = ref.loc[a.index, cols]
        d = abs(a - b)
        print("Max. absolute errors:", d.max().to_dict())
        diff.append((d > tolerance) | (a.isna() != b.isna()))
    for mismatch in diff:
        if mismatch.any().any():
            raise ValueError(
                "Scores differ from the archive. See saved CSV. "
                + str(mismatch[mismatch.any(axis=1)].head(12))
            )


def main(args):
    codes = {v: k for k, v in CODES.items()}
    codes["Z"] = "final"
    selected = list(CODES) if args.methods == "all" else [codes[c] for c in args.methods]
    rows = manifest()
    if args.dataset:
        rows = rows[rows.dataset == args.dataset]
    if args.case:
        rows = rows[rows.case == args.case]
    if args.limit:
        rows = rows.head(args.limit)
    if rows.empty:
        raise ValueError("No cases match the selection")
    out = args.out.resolve()
    if out.is_relative_to(args.root.resolve()) or out.is_relative_to(DATA):
        raise ValueError("Keep outputs separate from input data")
    folder = out / "pairs"
    folder.mkdir(parents=True, exist_ok=True)
    saved = read_scores(DATA / "scores.csv.gz").set_index(KEY) if args.check else None
    tables = []
    for r in rows.itertuples(index=False):
        x = None
        for k in args.k:
            dest = (
                folder / f"{r.case}_{k}_{args.methods}{'_variants' if args.ablations else ''}.csv"
            )
            if args.resume and dest.exists() and not args.save_sites:
                frame = read_scores(dest)
                assert (
                    (frame.case == r.case).all()
                    and (frame.k == k).all()
                    and set(selected) <= set(frame.method)
                )
            else:
                if x is None:
                    x, ref = load_pair(args.root, r)
                frame, sites = evaluate(r, x, ref, k, selected, args.ablations)
                if args.save_sites:
                    np.savez_compressed(dest.with_suffix(".npz"), **sites)
                temp = dest.with_suffix(".tmp")
                frame.to_csv(temp, index=False)
                os.replace(temp, dest)
            tables.append(frame)
    scores = pd.concat(tables, ignore_index=True)
    assert not scores.duplicated(KEY).any()
    scores.to_csv(out / "scores.csv.gz", index=False)
    print("Saved", len(scores), "scores to", out)
    if args.check:
        check(scores, saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Parent directory of the datasets")
    p.add_argument("--dataset", choices=COUNTS)
    p.add_argument("--case", help="One ID from data/cases.csv.gz")
    p.add_argument("--limit", type=int)
    p.add_argument("-k", type=int, choices=BUDGETS, nargs="+", default=BUDGETS)
    p.add_argument(
        "--methods", default="Z", help="Concatenated Table I letters, Z for proposed, or all"
    )
    p.add_argument(
        "--ablations", action="store_true", help="Include all reported variants for this cohort"
    )
    p.add_argument("--check", action="store_true", help="Compare to archived scores")
    p.add_argument(
        "--resume", action="store_true", help="Reuse completed case CSVs in this output folder"
    )
    p.add_argument("--save-sites", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT / "rerun")
    args = p.parse_args()
    if args.methods != "all" and (
        not args.methods or set(args.methods) - set("ABCDEFGHIJKLMNOPQRSZ")
    ):
        p.error("Expected A through S, Z, or all")
    main(args)
