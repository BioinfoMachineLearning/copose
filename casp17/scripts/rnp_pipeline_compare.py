"""Paired comparison of our pipeline across pool settings, on identical systems.

pipeline_within.csv covers every system each method predicted (~12k pools), while
pipeline_cross.csv only covers systems all five methods predicted (~2k pools). Comparing
their headline numbers directly mixes a pool-size effect with a system-difficulty effect,
so restrict both to the cross-method systems and compare there.

Also splits the gain by whether the pool was homogeneous: in an all-correct or all-wrong
pool no picker can change the outcome, so any real gain has to come from the mixed pools.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_pipeline_compare.py [--suffix _full]
"""
import argparse
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "tests/rnp")
ROWS = [("model1", "我们流程 MODEL 1"), ("best_of_5", "我们流程 MODEL 1-5 最好"),
        ("iptm_top1", "最高 ipTM 的姿势"), ("oracle", "池内 oracle"),
        ("random_expect", "随机抽一个（期望）")]


def pct(s):
    s = s.dropna()
    return f"{s.mean()*100:5.1f}%" if len(s) else "    -"


def summarise(d, title):
    print(f"\n--- {title}  n={len(d)} ---")
    print(f"    每池姿势数中位 {d.n_poses.median():.0f}，聚类数中位 {d.n_clusters.median():.0f}，"
          f"最大簇占池 {d.top_cluster_frac.median()*100:.0f}%，"
          f"Butina 阈值中位 {d.threshold.median():.2f}")
    for col, name in ROWS:
        print(f"    {name:24s} {pct(d[col])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="", help='e.g. "_full" for the complete-label runs')
    args = ap.parse_args()

    w = pd.read_csv(os.path.join(OUT, f"pipeline_within{args.suffix}.csv"))
    c = pd.read_csv(os.path.join(OUT, f"pipeline_cross{args.suffix}.csv"))
    print(f"读入 within {len(w)} 池 / cross {len(c)} 池")

    shared = set(c.system)
    ws = w[w.system.isin(shared)]
    summarise(w, "单方法池，全部体系")
    summarise(ws, "单方法池，限制到跨方法实验覆盖的体系")
    summarise(c, "跨方法池（5 方法 × 25）")

    # the same systems, per method, against the cross-method pool built from those methods
    print("\n--- 同一批体系上，各单方法池 vs 跨方法池 ---")
    cm = c.set_index("system")
    for m, g in ws.groupby("kind"):
        j = g.set_index("system").join(cm[["model1", "iptm_top1", "oracle"]],
                                       rsuffix="_cross", how="inner")
        if len(j) < 50:
            continue
        print(f"  {m:9s} n={len(j):5d}  单方法 MODEL 1 {pct(j.model1)} -> 跨方法 {pct(j.model1_cross)}"
              f"   | 单方法 oracle {pct(j.oracle)} -> 跨方法 {pct(j.oracle_cross)}")

    # where does the gain live: mixed pools are the only place a picker can act
    print("\n--- 按池是否同质分层（跨方法池）---")
    c = c.copy()
    c["kindof"] = np.where(c.random_expect == 0, "全错",
                           np.where(c.random_expect == 1, "全对", "混合"))
    for k, g in c.groupby("kindof"):
        print(f"  {k:4s} n={len(g):5d} ({len(g)/len(c)*100:4.1f}%)  "
              f"MODEL 1 {pct(g.model1)}  ipTM {pct(g.iptm_top1)}  "
              f"best-of-5 {pct(g.best_of_5)}  oracle {pct(g.oracle)}")
    mixed = c[c.kindof == "混合"]
    if len(mixed):
        d1 = mixed.model1.astype(float) - mixed.iptm_top1.astype(float)
        print(f"\n  混合池里 MODEL 1 比最高 ipTM 多对 {(d1 > 0).sum()} 个、少对 {(d1 < 0).sum()} 个，"
              f"净 {d1.sum():+.0f} / {len(mixed)} 池")

    # paired significance on the systems both settings cover
    from scipy import stats
    print("\n--- 配对检验（同一批体系）---")
    for a_df, a_col, b_df, b_col, label in [
            (c, "model1", c, "iptm_top1", "跨方法池：MODEL 1 vs 最高 ipTM"),
            (c, "best_of_5", c, "iptm_top1", "跨方法池：best-of-5 vs 最高 ipTM")]:
        j = a_df[["system", a_col]].merge(b_df[["system", b_col]], on="system").dropna()
        a, b = j[a_col].astype(int), j[b_col].astype(int)
        n01 = int(((a == 0) & (b == 1)).sum())
        n10 = int(((a == 1) & (b == 0)).sum())
        if n01 + n10 > 0:
            p = stats.binomtest(n10, n10 + n01, 0.5).pvalue
            print(f"  {label}: 我们对他错 {n10}，我们错他对 {n01}，"
                  f"净 {n10-n01:+d}，McNemar p={p:.3g}")

    j = ws[["system", "kind", "model1"]].merge(c[["system", "model1"]], on="system",
                                               suffixes=("_within", "_cross")).dropna()
    a, b = j.model1_cross.astype(int), j.model1_within.astype(int)
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    p = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else float("nan")
    print(f"  扩池效果（跨方法 MODEL 1 vs 同体系的单方法 MODEL 1，每个方法各一条配对）："
          f"扩池后对 {n10}，扩池后错 {n01}，净 {n10-n01:+d}，McNemar p={p:.3g}")


if __name__ == "__main__":
    main()
