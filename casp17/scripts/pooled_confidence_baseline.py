"""The two arms three reviewers independently asked for, on the CASP16 r1r2 pools.

ARM 1 -- POOLED CONFIDENCE BASELINE
    Every comparator in the paper's main table is a variant of our own consensus
    rule or a random floor. The baseline a practitioner would actually reach for
    is missing: take the same 200 poses and rank them by confidence. That arm
    separates "agreement beats confidence" from "four methods beat one", which
    the current table confounds.

    Only pair_iptm is pooled. Each method's own overall score (AF3/Protenix
    ranking_score, Boltz-2/SeedFold confidence_score) is on its own scale, so
    pooling by it would compare numbers that are not the same quantity; that is
    a property of the baseline, not evidence for us, and is reported as such.

ARM 2 -- ALL-OR-NOTHING RATE, COMPUTED COMPARABLY
    The paper contrasts our 28.3% "mixed across the four methods" against the
    74.6% all-or-nothing rate reported by CORE Score. The two are not the same
    quantity: CORE's is per-pose inside ONE method's 25-pose ensemble, ours is a
    method-level verdict over four methods where a method counts as succeeding if
    any one of its poses clears the bar. Here the single-method quantity is
    recomputed on our own data under our own threshold, so the comparison is
    between like and like.

Both arms reuse selector_vs_selfconf.py, including its physically recovered and
re-verified index mapping; nothing about pose identity is re-derived here.

Nothing is written under outputs/.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/pooled_confidence_baseline.py --workers 32
"""
import argparse
import concurrent.futures as cf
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
from casp17.scripts import selector_vs_selfconf as svs  # noqa: E402

OUT = os.path.join(ROOT, "tests/casp17_retro_gates")
SUCCESS = 0.8          # lDDT-PLI counting as a usable pose, as elsewhere in the paper
RNG = np.random.default_rng(20261210)


def paired(a, b, label, n_boot=10000):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 3:
        return dict(comparison=label, n=n)
    boot = d[RNG.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    try:
        p = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue
    except ValueError:
        p = 1.0
    return dict(comparison=label, n=n, mean_diff=float(d.mean()),
                ci_lo=float(lo), ci_hi=float(hi), median_diff=float(np.median(d)),
                win=int((d > 1e-9).sum()), lose=int((d < -1e-9).sum()),
                tie=int((np.abs(d) <= 1e-9).sum()), wilcoxon_p=float(p))


def one_target(job):
    """Pooled-confidence arm and the per-method all-or-nothing arm for one target."""
    dataset, target, dirmap = job
    tdir = os.path.join("outputs/ensemble_r1r2", dataset, "targets", target)
    pool, truth = svs.pool_of(tdir), svs.truth_of(tdir)
    if not truth:
        return None

    pooled = {}          # "{method}_model{i}" -> pair_iptm, over the whole pool
    allnone = {}         # per-method all-or-nothing verdict
    for method in svs.METHODS:
        idxs = pool.get(method)
        dirs = dirmap.get(f"{dataset}|{method}")
        if not idxs or not dirs:
            continue
        ij = svs.input_dir(dataset, method)
        ipath = os.path.join(ij, f"{target}.json") if ij else ""
        if ipath and not os.path.isfile(ipath):
            ipath = ""

        lddt = [truth[f"{method}_model{i}"] for i in idxs
                if f"{method}_model{i}" in truth]
        if lddt:
            hit = sum(1 for v in lddt if v > SUCCESS)
            allnone[method] = dict(n_poses=len(lddt), n_hit=hit,
                                   verdict=("all" if hit == len(lddt)
                                            else "none" if hit == 0 else "mixed"))
        try:
            sc = svs.scores_from_siblings("pair_iptm", method, target, dirs, ipath)
        except Exception:
            continue
        for i in idxs:
            key = f"{method}_model{i}"
            if i in sc and key in truth:
                pooled[key] = sc[i]

    if not pooled:
        return None

    order = sorted(pooled, key=lambda k: (-pooled[k], k))
    vals = [truth[k] for k in order]
    verdicts = [v["verdict"] for v in allnone.values()]

    return dict(
        dataset=dataset, target=target,
        n_pooled_scored=len(pooled), n_truth=len(truth),
        # arm 1
        conf_top1=vals[0], conf_best5=max(vals[:5]),
        conf_top1_model=order[0],
        conf_top1_method=order[0].split("_model")[0],
        pool_ceiling=max(truth.values()),
        pool_mean=float(np.mean(list(truth.values()))),
        # arm 2
        n_methods=len(allnone),
        n_method_all=verdicts.count("all"),
        n_method_none=verdicts.count("none"),
        n_method_mixed=verdicts.count("mixed"),
        per_method=json.dumps(allnone),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", default="pooled_confidence_baseline.csv")
    args = ap.parse_args()

    dirmap = svs.load_dirmap()
    jobs = []
    for ds in svs.DATASETS:
        for td in sorted(__import__("glob").glob(
                os.path.join("outputs/ensemble_r1r2", ds, "targets", "*"))):
            jobs.append((ds, os.path.basename(td), dirmap))
    print(f"{len(jobs)} 个靶点")

    rows = []
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(one_target, jobs), 1):
            if r:
                rows.append(r)
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)

    d = pd.DataFrame(rows)
    p = os.path.join(OUT, args.out)
    d.to_csv(p, index=False)
    print(f"写出 {p}  ({len(d)} 个靶点)")
    report(d)


def report(d):
    # ---------------- ARM 1: pooled confidence vs our selector ----------------
    cl = pd.read_csv(os.path.join(
        ROOT, "outputs/ensemble_r1r2",
        "cluster_experiment_detail_latest_r1r2_mc60.csv")).drop_duplicates("target")

    def as_scalar(s):
        out = []
        for v in s:
            if isinstance(v, str) and "|" in v:
                xs = [float(x) for x in v.split("|") if x not in ("", "nan")]
                out.append(max(xs) if xs else np.nan)
            else:
                try:
                    out.append(float(v))
                except (TypeError, ValueError):
                    out.append(np.nan)
        return out

    cl = cl.assign(ours_top1=as_scalar(cl.top1_lddt),
                   ours_best5=as_scalar(cl.top5_best_lddt))
    j = pd.merge(d, cl[["target", "ours_top1", "ours_best5"]], on="target")
    j = j.dropna(subset=["conf_top1", "ours_top1"])

    print(f"\n{'='*74}\nARM 1  整池 200 个位姿按 pair_iptm 排 vs 我们的选择器"
          f"（配对 n={len(j)}）\n{'='*74}")
    print(f"  {'臂':<34s} {'MODEL 1':>9s} {'五个里最好':>11s}")
    print(f"  {'整池按 pair_iptm 排':<34s} {j.conf_top1.mean():>9.4f} {j.conf_best5.mean():>11.4f}")
    print(f"  {'我们（一致性＋聚类）':<34s} {j.ours_top1.mean():>9.4f} {j.ours_best5.mean():>11.4f}")
    print(f"  {'池内上限（oracle）':<34s} {j.pool_ceiling.mean():>9.4f} {'—':>11s}")
    print(f"  {'池内平均（随机下限）':<34s} {j.pool_mean.mean():>9.4f} {'—':>11s}")

    rows = [paired(j.ours_top1, j.conf_top1, "MODEL 1：我们 − 整池按置信度"),
            paired(j.ours_best5, j.conf_best5, "五个里最好：我们 − 整池按置信度")]
    print(f"\n  {'对比':<34s} {'均值差':>9s} {'95% CI':>19s} {'中位差':>9s} "
          f"{'赢/输/平':>13s} {'p':>10s}")
    for r in rows:
        ci = f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"
        print(f"  {r['comparison']:<34s} {r['mean_diff']:>+9.4f} {ci:>19s} "
              f"{r['median_diff']:>+9.4f} "
              f"{r['win']}/{r['lose']}/{r['tie']:<9d} {r['wilcoxon_p']:>10.3g}")

    pick = j.conf_top1_method.value_counts()
    print("\n  整池按置信度排时，第一名来自哪个方法：")
    for m, c in pick.items():
        print(f"    {m:<12s} {c:>4d}  ({100*c/len(j):>5.1f}%)")

    # ---------------- ARM 2: all-or-nothing, like for like -------------------
    print(f"\n{'='*74}\nARM 2  全对/全错率，按可比口径重算"
          f"（lDDT-PLI > {SUCCESS}）\n{'='*74}")
    per = {}
    for _, r in d.iterrows():
        for m, v in json.loads(r.per_method).items():
            per.setdefault(m, []).append(v["verdict"])
    print("  单方法口径（CORE 的 74.6% 是这个量）：一个方法自己那 50 个位姿，")
    print("  整个靶点要么全部过线、要么全部不过线的比例\n")
    print(f"  {'方法':<12s} {'靶点数':>6s} {'全对':>6s} {'全错':>6s} "
          f"{'全对或全错':>11s} {'混合':>8s}")
    for m, vs in sorted(per.items()):
        n = len(vs)
        a, no = vs.count("all"), vs.count("none")
        print(f"  {m:<12s} {n:>6d} {100*a/n:>5.1f}% {100*no/n:>5.1f}% "
              f"{100*(a+no)/n:>10.1f}% {100*vs.count('mixed')/n:>7.1f}%")

    agg = []
    for m, vs in sorted(per.items()):
        n = len(vs)
        a, no = vs.count("all"), vs.count("none")
        agg.append(dict(scope=m, n=n, pct_all=round(100*a/n, 1),
                        pct_none=round(100*no/n, 1),
                        pct_all_or_none=round(100*(a+no)/n, 1),
                        pct_mixed=round(100*vs.count("mixed")/n, 1)))

    allv = [v for vs in per.values() for v in vs]
    n = len(allv)
    a, no = allv.count("all"), allv.count("none")
    agg.append(dict(scope="four_methods_pooled_pairs", n=n,
                    pct_all=round(100*a/n, 1), pct_none=round(100*no/n, 1),
                    pct_all_or_none=round(100*(a+no)/n, 1),
                    pct_mixed=round(100*allv.count("mixed")/n, 1)))
    print(f"\n  四个方法合在一起（方法×靶点 = {n}）："
          f"全对或全错 {100*(a+no)/n:.1f}%")

    # cross-method verdict: a method succeeds if ANY of its poses clears the bar,
    # which is the definition the 28.3% in the paper uses
    dd = d[d.n_methods == 4]
    nsucc = [sum(1 for v in json.loads(r.per_method).values() if v["n_hit"] > 0)
             for _, r in dd.iterrows()]
    k = len(nsucc)
    n_all = sum(1 for x in nsucc if x == 4)
    n_none = sum(1 for x in nsucc if x == 0)
    agg.append(dict(scope="cross_method_same_verdict", n=k,
                    pct_all=round(100*n_all/k, 1), pct_none=round(100*n_none/k, 1),
                    pct_all_or_none=round(100*(n_all+n_none)/k, 1),
                    pct_mixed=round(100*(k-n_all-n_none)/k, 1)))
    print(f"\n  跨方法口径（论文里的 28.3% 是这个量，n={k} 个四方法齐全的靶点）：")
    print(f"    四个方法判定一致（全成或全败）  {100*(n_all+n_none)/k:>5.1f}%")
    print(f"    四个方法判定不一致            {100*(k-n_all-n_none)/k:>5.1f}%")

    pd.DataFrame(rows).to_csv(
        os.path.join(OUT, "pooled_confidence_paired.csv"), index=False)
    pd.DataFrame(agg).to_csv(
        os.path.join(OUT, "allornothing_rates.csv"), index=False)
    pd.DataFrame([dict(
        arm="pooled_confidence", n=len(j),
        model1=round(j.conf_top1.mean(), 4), best5=round(j.conf_best5.mean(), 4)),
        dict(arm="ours", n=len(j), model1=round(j.ours_top1.mean(), 4),
             best5=round(j.ours_best5.mean(), 4)),
        dict(arm="pool_ceiling", n=len(j), model1=round(j.pool_ceiling.mean(), 4),
             best5=None),
        dict(arm="pool_mean", n=len(j), model1=round(j.pool_mean.mean(), 4),
             best5=None)]).to_csv(
        os.path.join(OUT, "pooled_confidence_arms.csv"), index=False)


if __name__ == "__main__":
    main()
