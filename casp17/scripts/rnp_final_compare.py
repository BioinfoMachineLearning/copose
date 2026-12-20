"""Compare the pool settings on identical systems, with McNemar tests.

Each run covers a different system set: AF3+Boltz-2 only exists where Boltz-2 was run
(868 systems, all released after its 2023-06-01 cutoff), the five-method pool covers
2041, the single-method pools 3280. Comparing their headline numbers side by side mixes
a pool effect with a system-difficulty effect, so everything here is restricted to the
systems a given comparison has in common and tested pairwise.

Success criteria are reported separately: `rnp` is RMSD < 2 A and lDDT-PLI > 0.8;
`casp` is RMSD <= 2.5 A, what CASP17 actually ranked on. Neither includes PoseBusters —
PB enters only inside our picker, where the competition pipeline puts it.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_final_compare.py
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "tests/rnp")


def load(tag):
    p = os.path.join(OUT, f"pipeline_{tag}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def mcnemar(a, b, label):
    """a, b: aligned boolean Series. Reports discordant pairs."""
    m = a.notna() & b.notna()
    a, b = a[m].astype(bool), b[m].astype(bool)
    n10 = int((a & ~b).sum())
    n01 = int((~a & b).sum())
    if n10 + n01 == 0:
        print(f"    {label}: 无分歧")
        return
    p = stats.binomtest(n10, n10 + n01, 0.5).pvalue
    print(f"    {label}: 我们对/他错 {n10}，我们错/他对 {n01}，净 {n10-n01:+d}，"
          f"McNemar p={p:.3g}  (n={m.sum()})")


def best_single(d, crit, meths):
    """The strongest single-method ipTM baseline available in this frame."""
    cols = [f"{crit}iptm_top1_{m}" for m in meths if f"{crit}iptm_top1_{m}" in d]
    if not cols:
        return None, None
    means = {c: d[c].dropna().mean() for c in cols if d[c].notna().any()}
    if not means:
        return None, None
    best = max(means, key=means.get)
    return best, means[best]


def section(d, title, crit):
    meths = sorted({m for s in d.methods for m in str(s).split("+")})
    p = "" if crit == "rnp" else "casp_"
    bs, bsv = best_single(d, p, meths)
    print(f"\n  {title}  n={len(d)}")
    print(f"    MODEL 1 {d[p+'model1'].dropna().mean()*100:5.1f}%   "
          f"best-of-5 {d[p+'best_of_5'].dropna().mean()*100:5.1f}%   "
          f"轮流取5 {d[p+'iptm_rr5'].dropna().mean()*100:5.1f}%   "
          f"最强单方法({bs.split('_')[-1] if bs else '-'}) {bsv*100 if bsv else float('nan'):5.1f}%   "
          f"oracle {d[p+'oracle'].dropna().mean()*100:5.1f}%   "
          f"随机 {d[p+'random_expect'].dropna().mean()*100:5.1f}%")
    return bs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="main_af3_boltz2_pf50")
    ap.add_argument("--weak", default="weak5_pf50")
    ap.add_argument("--single", default="single_af3_boltz2_pf50")
    args = ap.parse_args()

    main_d, weak_d, sing_d = load(args.main), load(args.weak), load(args.single)
    if main_d is None:
        print("main run not found")
        return

    for crit, cname in [("rnp", "Runs N' Poses 口径 (RMSD<2 且 lDDT-PLI>0.8)"),
                        ("casp", "CASP 口径 (RMSD<=2.5)")]:
        p = "" if crit == "rnp" else "casp_"
        print(f"\n{'='*78}\n{cname}\n{'='*78}")

        print("\n[1] 主结果：AF3 + Boltz-2 跨方法池")
        bs = section(main_d, "全部 868 个体系", crit)
        print("    配对检验：")
        mcnemar(main_d[p+"model1"], main_d[bs], "MODEL 1 vs 最强单方法 ipTM top-1")
        mcnemar(main_d[p+"best_of_5"], main_d[p+"iptm_rr5"], "best-of-5 vs 各方法轮流取 5 个")

        if sing_d is not None:
            print("\n[2] 同一批体系上，单方法池 vs 跨方法池")
            shared = set(main_d.system)
            for m in ["af3", "boltz2"]:
                g = sing_d[(sing_d.kind == m) & (sing_d.system.isin(shared))]
                if len(g) < 50:
                    continue
                j = g[["system", p+"model1"]].merge(
                    main_d[["system", p+"model1"]], on="system", suffixes=("_single", "_cross"))
                a, b = j[p+"model1_cross"], j[p+"model1_single"]
                print(f"    只有 {m}：单方法流程 {b.dropna().mean()*100:5.1f}%  ->  "
                      f"合并成跨方法池 {a.dropna().mean()*100:5.1f}%   (n={len(j)})")
                mcnemar(a, b, f"      扩池效果（{m}）")

        if weak_d is not None:
            print("\n[3] 混入较弱模型的代价（AF3+Boltz-2 vs AF3+Protenix+Boltz-1+Boltz-1x+Chai-1）")
            shared = sorted(set(main_d.system) & set(weak_d.system))
            print(f"    两组共同覆盖 {len(shared)} 个体系")
            if len(shared) > 50:
                a = main_d[main_d.system.isin(shared)].set_index("system").sort_index()
                b = weak_d[weak_d.system.isin(shared)].set_index("system").sort_index()
                for lab, df in [("AF3+Boltz-2（强）", a), ("5 方法（含弱）", b)]:
                    bs2, bsv2 = best_single(df.reset_index(), p,
                                            sorted({m for s in df.methods for m in str(s).split("+")}))
                    print(f"      {lab:20s} MODEL 1 {df[p+'model1'].dropna().mean()*100:5.1f}%  "
                          f"best-of-5 {df[p+'best_of_5'].dropna().mean()*100:5.1f}%  "
                          f"oracle {df[p+'oracle'].dropna().mean()*100:5.1f}%  "
                          f"最强单方法 {bsv2*100 if bsv2 else float('nan'):5.1f}%")
                mcnemar(a[p+"model1"].reset_index(drop=True),
                        b[p+"model1"].reset_index(drop=True), "      强池 MODEL 1 vs 弱池 MODEL 1")

        print("\n[4] 收益来自哪里：按池是否同质分层（主结果）")
        d = main_d.copy()
        d["kindof"] = np.where(d[p+"random_expect"] == 0, "全错",
                               np.where(d[p+"random_expect"] == 1, "全对", "混合"))
        for k in ["全对", "混合", "全错"]:
            g = d[d.kindof == k]
            if not len(g):
                continue
            bs3, bsv3 = best_single(g, p, ["af3", "boltz2"])
            print(f"    {k:4s} n={len(g):4d} ({len(g)/len(d)*100:4.1f}%)  "
                  f"MODEL 1 {g[p+'model1'].dropna().mean()*100:5.1f}%  "
                  f"最强单方法 {bsv3*100 if bsv3 else float('nan'):5.1f}%  "
                  f"best-of-5 {g[p+'best_of_5'].dropna().mean()*100:5.1f}%  "
                  f"轮流取5 {g[p+'iptm_rr5'].dropna().mean()*100:5.1f}%")
        mx = d[d.kindof == "混合"]
        if len(mx):
            print("    只看混合池的配对检验：")
            bs4, _ = best_single(mx, p, ["af3", "boltz2"])
            mcnemar(mx[p+"model1"], mx[bs4], "      MODEL 1 vs 最强单方法")
            mcnemar(mx[p+"best_of_5"], mx[p+"iptm_rr5"], "      best-of-5 vs 轮流取 5 个")

    print(f"\n{'='*78}\n聚类阈值（流程未改，只是记录它被推到哪里）\n{'='*78}")
    for tag, d in [("AF3+Boltz-2 预筛后约 26 个姿势", main_d),
                   ("5 方法预筛后约 63 个姿势", weak_d),
                   ("单方法预筛后约 13 个姿势", sing_d)]:
        if d is None:
            continue
        t = d.threshold
        print(f"  {tag:32s} 中位 {t.median():.2f}  守住 0.80 的池 {(t<=0.8001).mean()*100:4.0f}%  "
              f"被顶到 >0.85 {(t>0.85).mean()*100:4.0f}%  聚类数中位 {d.n_clusters.median():.0f}")


if __name__ == "__main__":
    main()
