"""Pooled-confidence baseline on Runs N' Poses: the arm the 3-method table is missing.

THE GAP
    rnp_3method_compare.py puts our 75-pose 3-method pipeline against each method's own
    25-pose ipTM ranking. Every comparator therefore draws from a third as many poses as
    the test arm, so the margin mixes two things: selecting by cross-method agreement
    instead of by confidence, and having 75 candidates instead of 25. This script adds
    the arm that holds pose count fixed -- the same 75 poses, ranked by the published
    overall ipTM -- so the two effects separate.

WHICH CONFIDENCE
    The only confidence available for all three methods in the release is the overall
    ipTM (rnp_3method_compare.overall_iptm). Our own pipeline pre-filters on the
    protein-ligand chain-pair ipTM, which the release does not publish for every method,
    so a pooled baseline can only be built on the overall value. That is a limit of the
    baseline, not a point in our favour, and it is stated in the output.

TIES
    AlphaFold3 publishes ipTM to two decimals, so a pooled argmax is frequently a tie,
    and most ties are across methods rather than within one. Both resolutions are
    reported:
      top1      first pose in sorted (method, pose) order among those tied at the max.
                One pose per system, so it enters McNemar.
      top1_exp  mean outcome over the tied poses, i.e. an unbiased tie-break. Fractional,
                so it needs the paired bootstrap.

Poses that Runs N' Poses never scored and we backfilled carry no published ipTM. They
are excluded from this baseline's candidate set, exactly as load_labels documents: a user
ranking by ipTM would have no score for them either.

Nothing is written under outputs/.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_pooled_confidence.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.chdir(ROOT)

import rnp_3method_compare as r3  # noqa: E402
from rnp_pipeline_eval import load_labels  # noqa: E402

METHODS = ["af3", "boltz2", "protenix_v1"]
OUT = "/bml/Lyuwei/runs_n_poses/compare3"


def pooled(iptm, lab, systems):
    """Per system: the 75-pose pool ranked by published overall ipTM."""
    by_sys = {}
    for (m, s, p), rec in lab.items():
        if m not in METHODS or s not in systems:
            continue
        if rec["rmsd"] is None or pd.isna(rec["rmsd"]) or pd.isna(rec["lddt_pli"]):
            continue
        v = iptm.get((m, s, p))
        if v is None or pd.isna(v):
            continue                       # no published ipTM -> not a candidate
        ok = (float(rec["rmsd"]) < 2.0) and (float(rec["lddt_pli"]) > 0.8)
        by_sys.setdefault(s, []).append((m, p, ok, float(rec["lddt_pli"]), float(v)))

    rows = []
    for s, poses in by_sys.items():
        poses.sort(key=lambda x: (-x[4], x[0], x[1]))      # desc ipTM, then stable
        best = poses[0][4]
        tied = [x for x in poses if x[4] == best]
        top5 = poses[:5]
        rows.append(dict(
            system=s, n_cand=len(poses), n_methods=len({x[0] for x in poses}),
            n_tied_at_max=len(tied),
            n_methods_tied=len({x[0] for x in tied}),
            top1=tied[0][2],
            top1_exp=float(np.mean([x[2] for x in tied])),
            top1_lddt=tied[0][3],
            top1_lddt_exp=float(np.mean([x[3] for x in tied])),
            top1_method=tied[0][0],
            best5=bool(any(x[2] for x in top5)),
            best5_lddt=max(x[3] for x in top5),
            oracle=bool(any(x[2] for x in poses)),
        ))
    return pd.DataFrame(rows).set_index("system")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="pooled_confidence.csv")
    args = ap.parse_args()

    per = pd.read_csv(os.path.join(OUT, "per_system.csv"), index_col=0)
    systems = set(per.index)
    print(f"{len(systems)} 个体系（三方法都齐的那批）")

    lab = load_labels(METHODS)
    iptm = r3.overall_iptm(METHODS)
    pool = pooled(iptm, lab, systems)
    print(f"整池臂覆盖 {len(pool)} 个体系，"
          f"每体系候选位姿中位数 {pool.n_cand.median():.0f}（有发表 ipTM 的）")

    j = per.join(pool, how="inner", rsuffix="_pool")
    j.to_csv(os.path.join(OUT, args.out))

    def rate(x):
        return 100 * np.asarray(x, float).mean()

    print(f"\n{'='*78}\n整池按发表 ipTM 排 vs 我们的三方法流程"
          f"（配对 n={len(j)}）\n{'='*78}")
    print(f"  {'臂':<40s} {'候选位姿':>8s} {'MODEL 1':>9s} {'前五':>8s} {'上限':>8s}")
    print(f"  {'整池 75 个按 ipTM 排（首个并列）':<40s} {j.n_cand.mean():>8.1f} "
          f"{rate(j.top1):>8.1f}% {rate(j.best5):>7.1f}% {rate(j.oracle):>7.1f}%")
    print(f"  {'整池 75 个按 ipTM 排（并列平均）':<40s} {j.n_cand.mean():>8.1f} "
          f"{rate(j.top1_exp):>8.1f}% {'—':>8s} {'—':>8s}")
    print(f"  {'我们（一致性＋聚类，同一批位姿）':<40s} {j.n_cand.mean():>8.1f} "
          f"{rate(j.ours3_model1):>8.1f}% {rate(j.ours3_best5):>7.1f}% "
          f"{rate(j.ours3_oracle):>7.1f}%")
    for m, col in [("af3", "af3_top1_exp"), ("boltz2", "boltz2_top1_exp"),
                   ("protenix_v1", "protenix_v1_top1_exp")]:
        print(f"  {m + ' 自己那 25 个（并列平均）':<40s} {25.0:>8.1f} "
              f"{rate(j[col]):>8.1f}% {'—':>8s} {'—':>8s}")

    print("\n  统计检验")
    for r in [r3.mcnemar(j.ours3_model1.astype(bool), j.top1.astype(bool),
                         "我们 vs 整池按 ipTM：两边都二元 → McNemar 精确"),
              r3.paired_bootstrap(j.ours3_model1.astype(float),
                                  j.top1_exp.astype(float),
                                  "我们 vs 整池按 ipTM：并列平均 → 配对 bootstrap"),
              r3.paired_bootstrap(j.top1_exp.astype(float),
                                  j.af3_top1_exp.astype(float),
                                  "整池按 ipTM vs af3 自己 25 个：纯池深效应")]:
        print("    " + "; ".join(f"{k}={v}" for k, v in r.items()))

    print("\n  整池按 ipTM 排时，第一名来自哪个方法")
    vc = j.top1_method.value_counts()
    for m, c in vc.items():
        print(f"    {m:<14s} {c:>4d}  ({100*c/len(j):>5.1f}%)")
    print(f"\n  并列情况：平均 {j.n_tied_at_max.mean():.1f} 个位姿并列最高分，"
          f"其中跨方法并列的体系占 "
          f"{100*(j.n_methods_tied > 1).mean():.1f}%")
    print(f"  写出 {os.path.join(OUT, args.out)}")


if __name__ == "__main__":
    main()
