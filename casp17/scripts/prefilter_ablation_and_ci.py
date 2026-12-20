"""Prefilter on/off ablation, plus bootstrap 95% CIs for every paired comparison.

Two jobs.

(1) PREFILTER ABLATION. Both CASP16 pools hold 200 poses per target from the same four
    co-folding methods, and differ only in how those 200 were chosen:

      no prefilter : each method generated  50, all  50 kept   (outputs/ensemble/)
      prefilter    : each method generated 100, best 50 kept   (outputs/ensemble_r1r2/)

    Same pool size, same methods, same downstream pipeline. The paired difference is
    therefore the value of spending twice the inference budget and letting a confidence
    measure pick which half to keep, rather than generating half as much and keeping it
    all. That is the decision a user of this pipeline actually faces.

    Caveat to state in the paper: the two pools are not the same 200 poses with a filter
    applied and removed -- the unfiltered pool was never generated at 100 per method.
    So this measures "generate 2x and filter" against "generate 1x and keep all" at
    matched pool size, not "filter" against "no filter" on one fixed pool.

(2) BOOTSTRAP 95% CIs. Nature Portfolio reporting standards require an effect size with
    an uncertainty interval, not a P value alone. Every paired comparison the paper makes
    gets a percentile bootstrap CI on the mean paired difference (10,000 resamples of
    targets), alongside the median difference, sign counts and exact Wilcoxon P.

Nothing is written under outputs/.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/prefilter_ablation_and_ci.py --workers 32
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import casp17_ligand.analysis.evaluate_topn_clusters as etc  # noqa: E402

OUT = os.path.join(ROOT, "tests/casp17_retro_gates")
MAXCLUST = {"type": "maxclust", "start": 0.80, "max_clusters": 60, "step": 0.05, "floor": 0.30}

POOLS = {
    "no_prefilter": ("outputs/ensemble",
                     ["casp16_l1000", "casp16_l2000_struct", "casp16_l3000_struct",
                      "casp16_l4000"]),
    "prefilter":    ("outputs/ensemble_r1r2",
                     ["casp16_l1000_r1r2", "casp16_l2000_r1r2", "casp16_l3000_r1r2",
                      "casp16_l4000_r1r2"]),
}
RNG = np.random.default_rng(20261210)


# ---------------------------------------------------------------- statistics

def as_scalar(s):
    """Some result columns store the five submitted models as 'a|b|c|d|e'; take the max."""
    out = []
    for v in s:
        if isinstance(v, str) and "|" in v:
            vals = [float(x) for x in v.split("|") if x not in ("", "nan")]
            out.append(max(vals) if vals else np.nan)
        else:
            try:
                out.append(float(v))
            except (TypeError, ValueError):
                out.append(np.nan)
    return np.asarray(out, float)


def paired(a, b, label, n_boot=10000):
    """Paired summary of a - b with a percentile bootstrap CI on the mean difference."""
    d = as_scalar(a) - as_scalar(b)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 3:
        return dict(comparison=label, n=n)
    idx = RNG.integers(0, n, size=(n_boot, n))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    try:
        p = stats.wilcoxon(d).pvalue
    except ValueError:                    # all differences zero
        p = 1.0
    return dict(
        comparison=label, n=n,
        mean_diff=float(d.mean()), ci_lo=float(lo), ci_hi=float(hi),
        median_diff=float(np.median(d)),
        win=int((d > 1e-9).sum()), lose=int((d < -1e-9).sum()),
        tie=int((np.abs(d) <= 1e-9).sum()),
        wilcoxon_p=float(p),
    )


def show(rows, title):
    print(f"\n=== {title} ===")
    print(f"  {'对比':<46s} {'n':>4s} {'均值差':>9s} {'95% CI':>19s} "
          f"{'中位差':>8s} {'赢/输/平':>13s} {'p':>10s}")
    for r in rows:
        if "mean_diff" not in r:
            print(f"  {r['comparison']:<46s} {r['n']:>4d}  (样本不足)")
            continue
        ci = f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"
        wlt = f"{r['win']}/{r['lose']}/{r['tie']}"
        print(f"  {r['comparison']:<46s} {r['n']:>4d} {r['mean_diff']:>+9.4f} {ci:>19s} "
              f"{r['median_diff']:>+8.4f} {wlt:>13s} {r['wilcoxon_p']:>10.3g}")


# ---------------------------------------------------------- (1) prefilter arm

def run_one(args):
    pool_key, target_dir = args
    target = os.path.basename(target_dir)
    sc = os.path.join(target_dir, "score_cache_docker.json")
    if not os.path.exists(sc):
        return None
    with open(sc) as f:
        raw = json.load(f)
    truth = {k: v["lddt_pli"] for k, v in raw.items()
             if isinstance(v, dict) and v.get("lddt_pli") is not None}
    if not truth:
        return None
    try:
        res = etc.process_target((target_dir, pool_key, MAXCLUST, "consensus_pb"))
    except Exception as e:                                           # noqa: BLE001
        return dict(pool=pool_key, target=target, error=str(e)[:160])
    if res is None:
        return None
    reps = [r for r in res["top5_reps"].split(";") if r]
    scored = [truth[r] for r in reps if r in truth]
    return dict(
        pool=pool_key, target=target,
        n_models=res["num_models"], n_clusters=res["num_clusters"],
        top1=reps[0] if reps else "",
        top1_lddt=truth.get(reps[0]) if reps else None,
        top5_best=max(scored) if scored else None,
        pool_ceiling=max(truth.values()),
        pool_mean=float(np.mean(list(truth.values()))),
        n_rep_methods=len({r.split("_model")[0] for r in reps}),
    )


def prefilter_ablation(workers):
    jobs = []
    for key, (base, datasets) in POOLS.items():
        for ds in datasets:
            for td in sorted(glob.glob(os.path.join(ROOT, base, ds, "targets", "*"))):
                jobs.append((key, td))
    print(f"预筛消融：{len(jobs)} 个 (池子, 靶点) 组合")

    rows = []
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(run_one, jobs), 1):
            if r:
                rows.append(r)
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)

    d = pd.DataFrame(rows)
    p = os.path.join(OUT, "prefilter_ablation.csv")
    d.to_csv(p, index=False)
    print(f"写出 {p}")

    ok = d[d.get("error").isna()] if "error" in d else d
    piv = {k: ok[ok.pool == k].set_index("target") for k in POOLS}

    print("\n=== 两个池子各自的成绩 ===")
    print(f"  {'池子':<16s} {'靶点':>5s} {'MODEL 1':>9s} {'交五个最好':>11s} "
          f"{'池内上限':>9s} {'池内平均':>9s} {'簇数':>6s} {'五代表来自几个方法':>18s}")
    for k, g in piv.items():
        lab = {"no_prefilter": "生成50全留", "prefilter": "生成100留50"}[k]
        print(f"  {lab:<16s} {len(g):>5d} {g.top1_lddt.mean():>9.4f} "
              f"{g.top5_best.mean():>11.4f} {g.pool_ceiling.mean():>9.4f} "
              f"{g.pool_mean.mean():>9.4f} {g.n_clusters.mean():>6.1f} "
              f"{g.n_rep_methods.mean():>18.2f}")

    common = sorted(set(piv["prefilter"].index) & set(piv["no_prefilter"].index))
    A, B = piv["prefilter"].loc[common], piv["no_prefilter"].loc[common]
    rows_ci = [
        paired(A.top1_lddt, B.top1_lddt, "MODEL 1：有预筛 − 无预筛"),
        paired(A.top5_best, B.top5_best, "交五个最好：有预筛 − 无预筛"),
        paired(A.pool_ceiling, B.pool_ceiling, "池内上限：有预筛 − 无预筛"),
        paired(A.pool_mean, B.pool_mean, "池内平均：有预筛 − 无预筛"),
    ]
    show(rows_ci, f"预筛消融，配对到同一靶点（n={len(common)}）")
    return rows_ci


# ------------------------------------------------- (2) CIs for the main table

def main_table_cis():
    rows = []

    f = os.path.join(OUT, "arm_d_multicom_baseline_r1r2.csv")
    g = os.path.join(OUT, "casp16_rmsd_atomorder_fixed_r1r2.csv")
    h = os.path.join(ROOT, "outputs/ensemble_r1r2",
                     "cluster_experiment_detail_latest_r1r2_mc60.csv")

    mc = pd.read_csv(f) if os.path.exists(f) else None
    rm = pd.read_csv(g) if os.path.exists(g) else None
    cl = pd.read_csv(h) if os.path.exists(h) else None

    if mc is not None and rm is not None:
        mc1 = mc.dropna(subset=["model1_nopb_lddt_pli"]).drop_duplicates("target")
        mcf = mc.dropna(subset=["model1_lddt_pli"]).drop_duplicates("target")
        j = pd.merge(mc1[["target", "model1_nopb_lddt_pli"]],
                     mcf[["target", "model1_lddt_pli"]], on="target")
        rows.append(paired(j.model1_lddt_pli, j.model1_nopb_lddt_pli,
                           "前作完整导出路径 − 其核心规则"))

    if rm is not None:
        r = rm.dropna(subset=["rmsd_fixed_lddt", "rmsd_cached_lddt"]).drop_duplicates("target")
        rows.append(paired(r.rmsd_fixed_lddt, r.rmsd_cached_lddt,
                           "RMSD 对称校正后 − 校正前（基线补强）"))

    if cl is not None and rm is not None:
        c = cl.dropna(subset=["top1_lddt"]).drop_duplicates("target")
        j = pd.merge(c[["target", "top1_lddt", "top5_best_lddt"]],
                     rm[["target", "rmsd_fixed_lddt", "rmsd_cached_lddt"]].drop_duplicates("target"),
                     on="target")
        rows.append(paired(j.top1_lddt, j.rmsd_cached_lddt,
                           "我们 − 前作发表规则（MODEL 1）"))
        rows.append(paired(j.top1_lddt, j.rmsd_fixed_lddt,
                           "我们 − 补强后的基线（MODEL 1）"))
    if cl is not None and mc is not None:
        c = cl.dropna(subset=["top5_best_lddt"]).drop_duplicates("target")
        m5 = mc.dropna(subset=["top5_lddt_pli"]).drop_duplicates("target")
        j = pd.merge(c[["target", "top5_best_lddt"]], m5[["target", "top5_lddt_pli"]],
                     on="target")
        rows.append(paired(j.top5_best_lddt, j.top5_lddt_pli,
                           "我们 − 前作发表规则（交五个最好）"))

    show(rows, "主表配对比较，带 bootstrap 95% CI")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()

    allrows = []
    if not args.skip_ablation:
        allrows += prefilter_ablation(args.workers)
    allrows += main_table_cis()

    p = os.path.join(OUT, "paired_comparisons_with_ci.csv")
    pd.DataFrame(allrows).to_csv(p, index=False)
    print(f"\n写出 {p}")


if __name__ == "__main__":
    main()
