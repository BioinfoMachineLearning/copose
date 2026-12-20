"""Clustering-threshold policy comparison. Measures what the policy exists to do.

HISTORY, BECAUSE IT EXPLAINS A DOCUMENTATION BUG
    main.tex carried a four-row threshold ablation whose every number was invented while
    drafting (memory: feedback_never_fill_numbers_while_drafting). Tracing it surfaced a
    second, older problem that is not the manuscript's:

      AGENTS.md:1386 states "目前的聚类管线已内置自适应聚类阈值计算" and documents the
      size-adaptive rule (0.80 at <=20 heavy atoms, falling linearly to 0.60 at >=70).
      The code does contain that rule, in evaluate_topn_clusters.compute_threshold_from_config.
      It is called from exactly one place, the `else` branch of process_target, which is
      reached only when the config is not of type "maxclust".

      Every run that produced a submitted model or a reported number used maxclust. The
      config column of every cluster_experiment_detail_latest_*.csv reads
      "maxclust: start=0.80 -> <=60 clusters, step=0.05, floor=0.3" (the CASP17 L stage-2
      run used the <=50 / floor 0.25 variant). So the size-adaptive rule was implemented,
      measured, and documented, then superseded by maxclust without the documentation
      being updated. The pipeline is not wrong; the description of it is.

WHAT THIS MEASURES, AND WHY IT CHANGED
    The first version of this script scored each policy on the Spearman correlation
    between cluster count and ligand heavy-atom count. That is not the objective. The
    threshold policy exists so that cluster sizes stay comparatively balanced, so that
    taking one representative from each of the five largest clusters does not throw away
    the pool's best pose. The quantity to report is therefore how much of the pool
    ceiling the five submitted models retain, plus a direct measure of size balance:

      best5_gap        pool ceiling minus best of five. Lower is better; this is the
                       ceiling the five models actually lose.
      ceiling_hit      fraction of targets where best-of-five comes within 0.01 lDDT of
                       the pool ceiling, i.e. the five models did not lose it at all.
      largest_share    share of the pool sitting in the single largest cluster. A policy
                       that puts 90% of poses in one cluster has not partitioned anything,
                       so the other four representatives come from near-empty clusters.
      top5_share       share of the pool covered by the five largest clusters.
      top5_gini        Gini coefficient of the five cluster sizes. 0 is perfectly even,
                       1 is one cluster holding everything. This is "balance" directly.
      size_rho         Spearman(cluster count, heavy atoms). Kept because it is what
                       AGENTS.md reports (~0.51) and it is the artefact the size-adaptive
                       rule was built to remove, but it is a diagnostic, not the goal.

    Run on CASP15 as well as CASP16, since both informed the production choice.

Nothing is written under outputs/.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/threshold_policy_scan.py --workers 32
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
RNG = np.random.default_rng(20261210)
CEILING_EPS = 0.01

BENCH = {
    "CASP16": [("outputs/ensemble_r1r2", d) for d in
               ("casp16_l1000_r1r2", "casp16_l2000_r1r2",
                "casp16_l3000_r1r2", "casp16_l4000_r1r2")],
    "CASP15": [("outputs/ensemble", "casp15")],
}

POLICIES = [
    ("shipped", "Cluster-count cap (shipped): 0.80, lower to $\\le$60 clusters",
     {"type": "maxclust", "start": 0.80, "max_clusters": 60,
      "step": 0.05, "floor": 0.30}),
    ("maxclust50", "Cluster-count cap, $\\le$50 clusters, floor 0.25",
     {"type": "maxclust", "start": 0.80, "max_clusters": 50,
      "step": 0.05, "floor": 0.25}),
    ("fixed_090", "Fixed 0.90",
     {"type": "fixed", "value": 0.90}),
    ("fixed_080", "Fixed 0.80",
     {"type": "fixed", "value": 0.80}),
    ("adapt_40", "Size-adaptive, 0.80 at 20 HA to 0.70 at 40 HA",
     {"type": "adaptive", "start": 0.80, "ha_start": 20,
      "ha_target": 40, "end": 0.70, "floor": 0.70}),
    ("adapt_70", "Size-adaptive, 0.80 at 20 HA to 0.60 at 70 HA (AGENTS.md)",
     {"type": "adaptive", "start": 0.80, "ha_start": 20,
      "ha_target": 70, "end": 0.60, "floor": 0.60}),
]


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return np.nan
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def run_one(job):
    bench, key, label, cfg, tdir = job
    target = os.path.basename(tdir)
    sc = os.path.join(tdir, "score_cache_docker.json")
    if not os.path.exists(sc):
        sc = os.path.join(tdir, "score_cache.json")
    try:
        truth = {k: v["lddt_pli"] for k, v in json.load(open(sc)).items()
                 if isinstance(v, dict) and v.get("lddt_pli") is not None}
    except Exception:
        return None
    if not truth:
        return None
    try:
        r = etc.process_target((tdir, label, cfg, "consensus_pb"))
    except Exception as e:                                       # noqa: BLE001
        return dict(bench=bench, policy=key, target=target, error=str(e)[:140])
    if r is None:
        return None

    sizes = [int(s) for s in str(r.get("top5_sizes", "")).split(",") if s.strip().isdigit()]
    n_models = r.get("num_models") or 0
    ceiling = max(truth.values())
    best5 = r.get("top5_best_lddt")
    return dict(
        bench=bench, policy=key, target=target,
        max_ha=r.get("max_ha"), threshold=r.get("threshold"),
        n_models=n_models, n_clusters=r.get("num_clusters"),
        model1=r.get("top1_lddt"), best5=best5, ceiling=ceiling,
        best5_gap=(ceiling - best5) if best5 is not None else None,
        ceiling_hit=(best5 is not None and ceiling - best5 <= CEILING_EPS),
        largest_share=(r.get("largest_size") / n_models) if n_models else None,
        top5_share=(sum(sizes) / n_models) if (n_models and sizes) else None,
        top5_gini=gini(sizes) if len(sizes) >= 2 else None,
    )


def paired(a, b, label, n_boot=10000):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 3:
        return dict(comparison=label, n=n)
    boot = d[RNG.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    try:
        p = stats.wilcoxon(d).pvalue
    except ValueError:
        p = 1.0
    return dict(comparison=label, n=n, mean_diff=float(d.mean()),
                ci_lo=float(lo), ci_hi=float(hi), median_diff=float(np.median(d)),
                win=int((d > 1e-9).sum()), lose=int((d < -1e-9).sum()),
                tie=int((np.abs(d) <= 1e-9).sum()), wilcoxon_p=float(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    jobs = []
    for bench, dirs in BENCH.items():
        tds = []
        for base, ds in dirs:
            tds += sorted(glob.glob(os.path.join(base, ds, "targets", "*")))
        print(f"{bench}: {len(tds)} 个靶点")
        jobs += [(bench, k, lab, cfg, td) for k, lab, cfg in POLICIES for td in tds]
    print(f"合计 {len(jobs)} 次聚类")

    rows = []
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(run_one, jobs), 1):
            if r:
                rows.append(r)
            if i % 300 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "threshold_policy_scan_long.csv"), index=False)
    ok = d[d.get("error").isna()] if "error" in d else d

    summary, cis = [], []
    for bench in BENCH:
        g0 = ok[ok.bench == bench]
        cnt = g0.groupby("target").policy.nunique()
        common = set(cnt[cnt == len(POLICIES)].index)
        g0 = g0[g0.target.isin(common)]
        piv = {k: g.set_index("target").loc[sorted(common)]
               for k, g in g0.groupby("policy")}
        if "shipped" not in piv:
            continue

        print(f"\n{'='*104}\n{bench}：{len(common)} 个靶点，同一批位姿，只换聚类阈值策略\n{'='*104}")
        print(f"  {'策略':<50s} {'MODEL 1':>8s} {'前五最好':>8s} {'丢掉的上限':>10s} "
              f"{'前五够到上限':>12s} {'最大簇占比':>10s} {'前五覆盖':>9s} {'前五Gini':>9s} {'簇数':>6s} {'尺寸rho':>8s}")
        for key, label, _ in POLICIES:
            g = piv[key]
            rho, _p = stats.spearmanr(g.n_clusters, g.max_ha, nan_policy="omit")
            row = dict(bench=bench, policy=key, label=label, n=len(g),
                       model1=round(g.model1.mean(), 4),
                       best5=round(g.best5.mean(), 4),
                       best5_gap=round(g.best5_gap.mean(), 4),
                       ceiling_hit=round(100 * g.ceiling_hit.mean(), 1),
                       largest_share=round(g.largest_share.mean(), 3),
                       top5_share=round(g.top5_share.mean(), 3),
                       top5_gini=round(g.top5_gini.mean(), 3),
                       n_clusters=round(g.n_clusters.mean(), 1),
                       threshold=round(g.threshold.mean(), 3),
                       size_rho=round(float(rho), 3))
            summary.append(row)
            star = "  <- 上线" if key == "shipped" else ""
            print(f"  {label[:50]:<50s} {row['model1']:>8.4f} {row['best5']:>8.4f} "
                  f"{row['best5_gap']:>10.4f} {row['ceiling_hit']:>11.1f}% "
                  f"{row['largest_share']:>10.3f} {row['top5_share']:>9.3f} "
                  f"{row['top5_gini']:>9.3f} {row['n_clusters']:>6.1f} "
                  f"{row['size_rho']:>+8.3f}{star}")

        base = piv["shipped"]
        print(f"\n  相对上线策略的配对差（{bench}）")
        print(f"  {'对比':<44s} {'均值差':>9s} {'95% CI':>19s} {'中位差':>9s} {'赢/输/平':>14s} {'p':>10s}")
        for key, _lab, _ in POLICIES:
            if key == "shipped":
                continue
            for col, nm, sign in (("best5", "前五最好", +1), ("best5_gap", "丢掉的上限", -1)):
                r = paired(base[col], piv[key][col], f"{bench} {nm}: 上线 − {key}")
                r["bench"], r["policy"] = bench, key
                cis.append(r)
                ci = f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"
                wlt = f"{r['win']}/{r['lose']}/{r['tie']}"
                print(f"  {r['comparison']:<44s} {r['mean_diff']:>+9.4f} {ci:>19s} "
                      f"{r['median_diff']:>+9.4f} {wlt:>14s} {r['wilcoxon_p']:>10.3g}")

    pd.DataFrame(summary).to_csv(
        os.path.join(OUT, "threshold_policy_summary.csv"), index=False)
    pd.DataFrame(cis).to_csv(
        os.path.join(OUT, "threshold_policy_paired.csv"), index=False)
    print("\n写出 threshold_policy_{scan_long,summary,paired}.csv")


if __name__ == "__main__":
    main()
