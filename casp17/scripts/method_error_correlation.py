"""Two numbers a reviewer will ask for, given the published objection to consensus.

The objection: co-folding methods share error modes, so agreement among them may carry
no information beyond one method's own confidence. The SARS-CoV-2 Mac1 study reports
per-target error correlations of r=0.72 (AF3 vs Chai-1), 0.52 (AF3 vs Boltz-2) and
0.45 (AF3 vs DOCK) -- i.e. the correlation falls as the two methods' architectures
diverge. If our pool sat at 0.72 throughout, cross-method agreement would be close to
single-method agreement and our premise would be weak.

(a) Error correlation matrix over our own pool. Per target and method we take the
    method's best pose and its mean pose, then correlate each method pair across
    targets (Pearson and Spearman). Comparable in construction to the Mac1 figure.

(b) How often the methods disagree about whether the target is solved at all. CORE
    Score reports that 74.6% of single-model ensembles are all-correct or all-wrong,
    which is the headroom a single model's internal agreement cannot reach. The
    cross-method analogue is the fraction of targets where at least one method has an
    acceptable pose but not every method does -- those are the targets a cross-method
    pool can win and a single-method pool cannot.

"Acceptable" is lDDT-PLI > 0.8, the threshold the Runs N' Poses benchmark uses. The
0.5 and 0.7 thresholds are reported too so the conclusion does not rest on one cut.

Nothing is written under outputs/.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/method_error_correlation.py
"""
import glob
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

OUT = os.path.join(ROOT, "tests/casp17_retro_gates")
DATASETS = ["casp16_l1000_r1r2", "casp16_l2000_r1r2", "casp16_l3000_r1r2", "casp16_l4000_r1r2"]
METHODS = ["af3", "boltz2", "protenix", "seedfold"]


def method_of(model_name):
    for m in METHODS:
        if model_name.startswith(m + "_model"):
            return m
    return None


def collect():
    rows = []
    for ds in DATASETS:
        for td in sorted(glob.glob(os.path.join(ROOT, "outputs/ensemble_r1r2", ds,
                                                "targets", "*"))):
            sc = os.path.join(td, "score_cache_docker.json")
            if not os.path.exists(sc):
                continue
            with open(sc) as f:
                raw = json.load(f)
            per_method = {m: [] for m in METHODS}
            for k, v in raw.items():
                if not isinstance(v, dict) or v.get("lddt_pli") is None:
                    continue
                m = method_of(k)
                if m:
                    per_method[m].append(float(v["lddt_pli"]))
            if not any(per_method.values()):
                continue
            row = {"dataset": ds, "target": os.path.basename(td)}
            for m in METHODS:
                vals = per_method[m]
                row[f"{m}_n"] = len(vals)
                row[f"{m}_best"] = max(vals) if vals else np.nan
                row[f"{m}_mean"] = float(np.mean(vals)) if vals else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def corr_matrix(d, suffix, label):
    print(f"\n=== (a) 方法间{label}的相关性（跨靶点，n = 两方法都有分的靶点数）===")
    print("    每格是 Pearson r / Spearman rho / n")
    hdr = "              " + "".join(f"{m:>22s}" for m in METHODS)
    print(hdr)
    for a in METHODS:
        line = f"  {a:<12s}"
        for b in METHODS:
            if a == b:
                line += f"{'—':>22s}"
                continue
            j = d[[f"{a}_{suffix}", f"{b}_{suffix}"]].dropna()
            if len(j) < 3:
                line += f"{'n/a':>22s}"
                continue
            r = stats.pearsonr(j.iloc[:, 0], j.iloc[:, 1])[0]
            rho = stats.spearmanr(j.iloc[:, 0], j.iloc[:, 1])[0]
            line += f"{f'{r:.2f}/{rho:.2f}/{len(j)}':>22s}"
        print(line)
    pairs = []
    for a, b in itertools.combinations(METHODS, 2):
        j = d[[f"{a}_{suffix}", f"{b}_{suffix}"]].dropna()
        if len(j) >= 3:
            pairs.append(stats.pearsonr(j.iloc[:, 0], j.iloc[:, 1])[0])
    if pairs:
        print(f"\n  六个方法对的 Pearson r：最小 {min(pairs):.2f}，中位 {np.median(pairs):.2f}，"
              f"最大 {max(pairs):.2f}")
        print(f"  对标 Mac1 研究：AF3-Chai1 r=0.72、AF3-Boltz2 r=0.52、AF3-DOCK r=0.45")


def disagreement(d, thresholds=(0.5, 0.7, 0.8)):
    print("\n=== (b) 方法之间对「这个靶点解没解出来」的分歧 ===")
    print("    判准：该方法自己的位姿里至少有一个 lDDT-PLI 超过阈值")
    full = d.dropna(subset=[f"{m}_best" for m in METHODS])
    print(f"    只统计四个方法都有分的 {len(full)} 个靶点（全部 {len(d)} 个）")
    print(f"\n  {'阈值':>6s} {'全部四个都行':>14s} {'一个都不行':>12s} "
          f"{'有的行有的不行':>16s} {'只有一个方法行':>16s}")
    for t in thresholds:
        ok = np.column_stack([(full[f"{m}_best"] > t).values for m in METHODS])
        k = ok.sum(axis=1)
        n = len(full)
        print(f"  {t:>6.1f} {f'{(k==4).sum()} ({100*(k==4).mean():.1f}%)':>14s} "
              f"{f'{(k==0).sum()} ({100*(k==0).mean():.1f}%)':>12s} "
              f"{f'{((k>0)&(k<4)).sum()} ({100*((k>0)&(k<4)).mean():.1f}%)':>16s} "
              f"{f'{(k==1).sum()} ({100*(k==1).mean():.1f}%)':>16s}")
    t = 0.8
    ok = np.column_stack([(full[f"{m}_best"] > t).values for m in METHODS])
    k = ok.sum(axis=1)
    print(f"\n  阈值 {t}：方法间一致（全对或全错）占 {100*((k==0)|(k==4)).mean():.1f}%，"
          f"对标 CORE Score 单模型内部的 74.6%")
    print(f"  「至少一个方法行、但不是全部都行」= {100*((k>0)&(k<4)).mean():.1f}% 的靶点 "
          f"—— 这是跨方法池能赢、单方法池赢不了的那一批")
    return full


def main():
    d = collect()
    p = os.path.join(OUT, "method_error_correlation.csv")
    d.to_csv(p, index=False)
    print(f"{len(d)} 个靶点，产物 {p}")
    corr_matrix(d, "best", "最好位姿准确度")
    corr_matrix(d, "mean", "平均位姿准确度")
    disagreement(d)


if __name__ == "__main__":
    main()
