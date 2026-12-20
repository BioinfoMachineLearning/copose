"""Within-target Spearman correlation between pair_iptm and true lDDT-PLI on all 227 CASP16 targets.

Replaces the n=4 CASP17 claim in main.tex with a full per-method measurement across
the 227 CASP16 targets (the same r1r2 200-pose pools used throughout the paper).
Reuses selector_vs_selfconf.py for verified index mapping and score loading.

Nothing is written under outputs/.
Outputs:
  tests/casp17_retro_gates/casp16_iptm_within_method.csv
  tests/casp17_retro_gates/casp16_iptm_within_method_summary.csv

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/casp16_iptm_within_method.py --workers 16
"""
import argparse
import concurrent.futures as cf
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from casp17.scripts import selector_vs_selfconf as svs  # noqa: E402

OUT = os.path.join(ROOT, "tests/casp17_retro_gates")


def one_target(job):
    dataset, target, dirmap = job
    tdir = os.path.join("outputs/ensemble_r1r2", dataset, "targets", target)
    pool, truth = svs.pool_of(tdir), svs.truth_of(tdir)
    if not truth:
        return []
    rows = []
    for method in svs.METHODS:
        idxs = pool.get(method)
        dirs = dirmap.get(f"{dataset}|{method}")
        if not idxs or not dirs:
            continue
        ij = svs.input_dir(dataset, method)
        ipath = os.path.join(ij, f"{target}.json") if ij else ""
        if ipath and not os.path.isfile(ipath):
            ipath = ""
        try:
            sc = svs.scores_from_siblings("pair_iptm", method, target, dirs, ipath)
        except Exception:
            continue
        xs, ys = [], []
        for i in idxs:
            key = f"{method}_model{i}"
            if i in sc and key in truth and not np.isnan(sc[i]) and not np.isnan(truth[key]):
                xs.append(float(sc[i]))
                ys.append(float(truth[key]))
        if len(xs) >= 3:
            if np.std(xs) == 0 or np.std(ys) == 0:
                rho, pval = np.nan, np.nan
            else:
                res = stats.spearmanr(xs, ys)
                rho, pval = float(res.statistic), float(res.pvalue)
        else:
            rho, pval = np.nan, np.nan
        rows.append(dict(
            dataset=dataset, target=target, method=method,
            n_poses=len(xs), n_unique_iptm=len(set(xs)),
            spearman_rho=rho, spearman_p=pval,
            mean_iptm=float(np.mean(xs)) if xs else np.nan,
            mean_lddt=float(np.mean(ys)) if ys else np.nan,
        ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    # Reuse pooled_confidence_baseline's exact job list discovery
    from casp17.scripts import pooled_confidence_baseline as pcb
    # Build dirmap and jobs exactly as pooled_confidence_baseline does
    dirmap = svs.load_dirmap() if hasattr(svs, "load_dirmap") else None
    if dirmap is None:
        # Read directly from pooled_confidence_baseline
        import inspect
        src = inspect.getsource(pcb.main)
        raise RuntimeError(f"Check dirmap builder in pcb.main:\n{src[:500]}")

    jobs = []
    for ds in svs.DATASETS:
        troot = os.path.join("outputs/ensemble_r1r2", ds, "targets")
        if not os.path.isdir(troot):
            continue
        for t in sorted(os.listdir(troot)):
            if os.path.isdir(os.path.join(troot, t)):
                jobs.append((ds, t, dirmap))

    all_rows = []
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(one_target, jobs):
            all_rows.extend(r)

    df = pd.DataFrame(all_rows)
    out_raw = os.path.join(OUT, "casp16_iptm_within_method.csv")
    df.to_csv(out_raw, index=False)

    srows = []
    for m, sub in df.groupby("method"):
        valid = sub["spearman_rho"].dropna()
        srows.append(dict(
            method=m,
            n_targets=len(sub),
            n_valid_rho=len(valid),
            n_const_or_nan=len(sub) - len(valid),
            mean_rho=float(valid.mean()),
            median_rho=float(valid.median()),
            iqr_lo=float(valid.quantile(0.25)),
            iqr_hi=float(valid.quantile(0.75)),
            frac_neg=float((valid < 0).mean()),
            frac_pos=float((valid > 0).mean()),
            pct_neg=round(float(100.0 * (valid < 0).mean()), 1),
            pct_pos=round(float(100.0 * (valid > 0).mean()), 1),
        ))
    # Overall pooled across method-target pairs
    valid_all = df["spearman_rho"].dropna()
    srows.append(dict(
        method="ALL_PAIRS",
        n_targets=len(df),
        n_valid_rho=len(valid_all),
        n_const_or_nan=len(df) - len(valid_all),
        mean_rho=float(valid_all.mean()),
        median_rho=float(valid_all.median()),
        iqr_lo=float(valid_all.quantile(0.25)),
        iqr_hi=float(valid_all.quantile(0.75)),
        frac_neg=float((valid_all < 0).mean()),
        frac_pos=float((valid_all > 0).mean()),
        pct_neg=round(float(100.0 * (valid_all < 0).mean()), 1),
        pct_pos=round(float(100.0 * (valid_all > 0).mean()), 1),
    ))
    sdf = pd.DataFrame(srows)
    out_sum = os.path.join(OUT, "casp16_iptm_within_method_summary.csv")
    sdf.to_csv(out_sum, index=False)
    print(sdf.to_string(index=False))


if __name__ == "__main__":
    main()
