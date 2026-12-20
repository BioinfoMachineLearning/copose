"""把"池子更大"和"选得更准"两种收益分开。

一个常见的质疑是：共识流程看着好，是不是只因为它把四个方法的位姿堆到一起，
池子里本来就更可能有正确答案 —— 换句话说赢在采样不在选择。

分开的办法：在同一套流程下，只改池子里允许哪些方法，记三个量。

  oracle     池子里真值最高的那个位姿（只随池子变，与选择无关）
  top1       流程实际挑出来的第一名
  realised   top1 / oracle，流程把池子里可得的质量实现了多少

如果提升全靠采样，realised 会随方法数增加而持平或下降；
如果选择也在变好，realised 会上升。

一切其它环节（Butina 阈值、簇排序、PoseBusters/sp³ 门控选代表、补满五个）
都直接调用 `evaluate_topn_clusters.process_target`，用它自带的 `exclude_methods` 参数
来限制池子，所以每一臂都是比赛那套流程，只换池子成分。

不写 outputs/ 下任何文件。

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/pool_vs_selection.py --workers 24
"""
import argparse
import concurrent.futures as cf
import glob
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import casp17_ligand.analysis.evaluate_topn_clusters as etc  # noqa: E402

OUT = os.path.join(ROOT, "tests/casp17_retro_gates")
MAXCLUST = {"type": "maxclust", "start": 0.80, "max_clusters": 60, "step": 0.05, "floor": 0.30}
DATASETS = ["casp16_l1000_r1r2", "casp16_l2000_r1r2", "casp16_l3000_r1r2", "casp16_l4000_r1r2"]
ALL_METHODS = ["af3", "boltz2", "protenix", "seedfold"]

# build_geom_ok parses one SDF per pose; it does not depend on which methods are kept,
# so recomputing it for all 15 subsets would dominate the runtime.
_geom_cache = {}
_orig_geom = etc.build_geom_ok


def _geom_memo(target_dir, ranking_info):
    if target_dir not in _geom_cache:
        _geom_cache[target_dir] = _orig_geom(target_dir, ranking_info)
    full = _geom_cache[target_dir]
    return {k: v for k, v in full.items() if k in ranking_info}


def subsets():
    out = []
    for n in (1, 2, 3, 4):
        for c in itertools.combinations(ALL_METHODS, n):
            out.append(list(c))
    return out


def run_target(target_dir):
    etc.build_geom_ok = _geom_memo
    target = os.path.basename(target_dir)
    sc = os.path.join(target_dir, "score_cache_docker.json")
    if not os.path.exists(sc):
        return []
    with open(sc) as f:
        raw = json.load(f)
    truth = {k: v["lddt_pli"] for k, v in raw.items()
             if isinstance(v, dict) and v.get("lddt_pli") is not None}
    if not truth:
        return []

    rows = []
    for keep in subsets():
        excl = [m for m in ALL_METHODS if m not in keep]
        try:
            res = etc.process_target((target_dir, "+".join(keep), MAXCLUST,
                                      "consensus_pb", excl))
        except Exception as e:                                        # noqa: BLE001
            rows.append(dict(target=target, methods="+".join(keep), n_methods=len(keep),
                             error=str(e)[:160]))
            continue
        if res is None:
            continue
        reps = [r for r in res["top5_reps"].split(";") if r]
        in_pool = [v for k, v in truth.items()
                   if any(k.startswith(m + "_model") for m in keep)]
        scored = [truth[r] for r in reps if r in truth]
        rows.append(dict(
            target=target, methods="+".join(keep), n_methods=len(keep),
            n_models=res["num_models"], n_clusters=res["num_clusters"],
            top1=reps[0] if reps else "",
            top1_lddt=truth.get(reps[0]) if reps else None,
            top5_best=max(scored) if scored else None,
            oracle=max(in_pool) if in_pool else None,
            pool_mean=float(np.mean(in_pool)) if in_pool else None,
        ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--tag", default="pool_vs_selection")
    args = ap.parse_args()

    dirs = []
    for ds in DATASETS:
        dirs += sorted(glob.glob(os.path.join(ROOT, "outputs/ensemble_r1r2", ds, "targets", "*")))
    print(f"{len(dirs)} targets x {len(subsets())} subsets")

    rows = []
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(run_target, dirs), 1):
            rows += r
            if i % 25 == 0:
                print(f"  {i}/{len(dirs)}", flush=True)

    d = pd.DataFrame(rows)
    p = os.path.join(OUT, f"{args.tag}.csv")
    d.to_csv(p, index=False)
    print(f"\nwrote {p}")

    ok = d.dropna(subset=["top1_lddt", "oracle"])
    ok = ok[ok.oracle > 0]
    ok = ok.assign(realised=ok.top1_lddt / ok.oracle,
                   realised5=ok.top5_best / ok.oracle)
    print("\n=== 按池子里的方法数 ===")
    g = ok.groupby("n_methods").agg(
        靶点次数=("target", "size"), 池内上限=("oracle", "mean"),
        池内平均=("pool_mean", "mean"), 第一名=("top1_lddt", "mean"),
        五个里最好=("top5_best", "mean"), 实现率=("realised", "mean"),
        五个实现率=("realised5", "mean"))
    print(g.to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n=== 单方法各自 ===")
    s1 = ok[ok.n_methods == 1].groupby("methods").agg(
        池内上限=("oracle", "mean"), 第一名=("top1_lddt", "mean"),
        五个里最好=("top5_best", "mean"), 实现率=("realised", "mean"))
    print(s1.to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n=== 四方法 vs 每个单方法（只在同时有两条记录的靶点上配对）===")
    from scipy import stats
    full = ok[ok.methods == "+".join(ALL_METHODS)].set_index("target")
    for m in ALL_METHODS:
        one = ok[ok.methods == m].set_index("target")
        j = full[["top1_lddt", "oracle"]].join(
            one[["top1_lddt", "oracle"]], lsuffix="_full", rsuffix="_one", how="inner").dropna()
        dt = j.top1_lddt_full - j.top1_lddt_one
        do = j.oracle_full - j.oracle_one
        print(f"  对 {m:9s} n={len(j):3d}  第一名 {dt.mean():+.4f} (p={stats.wilcoxon(dt).pvalue:.3g})  "
              f"池内上限 {do.mean():+.4f}  第一名增量占上限增量的 {100*dt.mean()/do.mean() if do.mean() else float('nan'):.0f}%")


if __name__ == "__main__":
    main()
