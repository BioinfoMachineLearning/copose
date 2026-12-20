"""Paired tests for the 2026-12-08 audit of the Runs N' Poses main result.

Reads the main pool table written by `rnp_pipeline_eval.py run --cross --methods af3
boltz2 --prefilter 0.5 --tag audit_af3_boltz2` (production-faithful cluster ordering, plus
the clean no-clustering ablation and ranking_score baselines) and answers, with McNemar
on the identical systems:

  1. does the pipeline beat each method's own confidence (ipTM and ranking_score)?
  2. does it beat merging the two methods WITHOUT structural consensus? Two label-free
     merges and one calibrated merge (5-fold CV over systems) pick between AF3's and
     Boltz-2's own top-1. This is the control the old write-up lacked: AF3 ipTM top-1 vs
     a two-method pool conflates "more poses" with "consensus".
  3. what clustering adds on top of the same SuCOS consensus (top-1 and top-5)
  4. all of the above with the systems whose two methods cached different ligands removed

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_audit_compare.py [--tag audit_af3_boltz2_pf50]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rnp_core_score import OUT, PRED_CSV  # noqa: E402
from rnp_pipeline_eval import load_labels  # noqa: E402

IPT = "prot_lig_chain_iptm_average_lddt_pli"


def mcnemar(a, b):
    m = a.notna() & b.notna()
    a, b = a[m].astype(bool), b[m].astype(bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return n10, n01, p, int(m.sum())


def top1_table(systems, lab):
    """Per system and method: the own-confidence top-1's score and whether it is right."""
    out = {}
    for m in ["af3", "boltz2"]:
        d = pd.read_csv(os.path.join(PRED_CSV, f"{m}.csv"), low_memory=False,
                        usecols=["target", "seed", "sample", "ranking_score", IPT])
        d = d[d.target.isin(systems)].drop_duplicates(["target", "seed", "sample"])
        d["pose"] = "seed-" + d.seed.astype(str) + "_sample-" + d["sample"].astype(str)

        def ok(t, p):
            r = lab.get((m, t, p))
            if r is None or pd.isna(r["rmsd"]) or pd.isna(r["lddt_pli"]):
                return np.nan
            return float(r["rmsd"] < 2 and r["lddt_pli"] > 0.8)
        d["ok"] = [ok(t, p) for t, p in zip(d.target, d.pose)]
        d = d[d.ok.notna()]
        for col, nm in [(IPT, "iptm"), ("ranking_score", "rs")]:
            top = d.loc[d.groupby("target")[col].idxmax()].set_index("target")
            out[(m, nm)] = top[[col, "ok"]].rename(columns={col: "score"})
    return out


def merges(top):
    """Three ways to choose between AF3's and Boltz-2's own top-1 without consensus."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold
    res = {}
    for nm in ["iptm", "rs"]:
        j = top[("af3", nm)].join(top[("boltz2", nm)], lsuffix="_a", rsuffix="_b",
                                  how="inner")
        # label-free 1: raw score (meaningful only if the scales are comparable)
        res[f"merge_raw_{nm}"] = pd.Series(
            np.where(j.score_a >= j.score_b, j.ok_a, j.ok_b), index=j.index)
        # label-free 2: each top-1's percentile among that method's top-1s
        pa, pb = j.score_a.rank(pct=True), j.score_b.rank(pct=True)
        res[f"merge_pct_{nm}"] = pd.Series(np.where(pa >= pb, j.ok_a, j.ok_b), index=j.index)
        # calibrated: per-method logistic P(correct | score), fitted out-of-fold
        pred = pd.Series(np.nan, index=j.index)
        X = np.arange(len(j))
        for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
            la = LogisticRegression().fit(j[["score_a"]].values[tr], j.ok_a.values[tr])
            lb = LogisticRegression().fit(j[["score_b"]].values[tr], j.ok_b.values[tr])
            qa = la.predict_proba(j[["score_a"]].values[te])[:, 1]
            qb = lb.predict_proba(j[["score_b"]].values[te])[:, 1]
            pred.iloc[te] = np.where(qa >= qb, j.ok_a.values[te], j.ok_b.values[te])
        res[f"merge_cal_{nm}"] = pred
        res[f"either_top1_{nm}"] = pd.Series(np.maximum(j.ok_a, j.ok_b), index=j.index)
    return pd.DataFrame(res)


def report(d, title):
    print(f"\n=== {title}  (n={len(d)}) ===")
    cols = ["model1", "nocl_top1", "pbench_top1", "core_top1", "iptm_top1_af3", "rs_top1_af3",
            "iptm_top1_boltz2", "rs_top1_boltz2", "merge_raw_iptm", "merge_pct_iptm",
            "merge_cal_iptm", "merge_pct_rs", "merge_cal_rs", "either_top1_iptm",
            "best_of_5", "nocl_best_of_5", "pbench_best_of_5", "core_best_of_5",
            "iptm_rr5", "oracle"]
    for c in cols:
        if c in d:
            v = d[c].dropna().astype(float)
            print(f"  {c:20s} {v.mean()*100:5.1f}%  (n={len(v)})")
    print("  paired (McNemar, exact binomial on discordant pairs):")
    pairs = [("model1", "iptm_top1_af3"), ("model1", "rs_top1_af3"),
             ("model1", "merge_pct_iptm"), ("model1", "merge_cal_iptm"),
             ("model1", "merge_cal_rs"),
             ("nocl_top1", "iptm_top1_af3"), ("nocl_top1", "merge_cal_iptm"),
             ("model1", "nocl_top1"), ("model1", "core_top1"),
             ("model1", "pbench_top1"), ("best_of_5", "pbench_best_of_5"),
             ("best_of_5", "nocl_best_of_5"), ("best_of_5", "core_best_of_5"),
             ("best_of_5", "iptm_rr5")]
    for a, b in pairs:
        if a in d and b in d:
            n10, n01, p, n = mcnemar(d[a], d[b])
            print(f"    {a:15s} vs {b:16s} {n10:3d}/{n01:3d}  net {n10-n01:+4d}  p={p:.2g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="audit_af3_boltz2_pf50")
    args = ap.parse_args()
    d = pd.read_csv(os.path.join(OUT, f"pipeline_{args.tag}.csv")).set_index("system")
    lab = load_labels(["af3", "boltz2"])
    d = d.join(merges(top1_table(set(d.index), lab)), how="left")
    report(d, "AF3 + Boltz-2, all systems")
    if "lig_mismatch" in d:
        report(d[~d.lig_mismatch.fillna(False).astype(bool)],
               "excluding systems whose two methods cached different ligands")


if __name__ == "__main__":
    main()
