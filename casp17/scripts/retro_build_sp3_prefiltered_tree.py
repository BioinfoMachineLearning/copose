"""RETRO: build a CASP16 pool tree with sp3-collapsed poses removed *from the pool*.

The rep-stage sp3 gate only stops a collapsed pose from being a cluster's representative;
on CASP16 that changed MODEL 1 on 0/227 targets. T2455's large gain came from the other
placement — the prefilter — where the pose is dropped before clustering, so it neither
votes for consensus nor shapes the clusters. This script reproduces that placement on
CASP16 so the two can be compared on 227 targets instead of one.

For each target it writes outputs/ensemble_retro/casp16_sp3pre/<dataset>/targets/<T>/ with
the pairwise caches filtered and ranking_sucos/ holding symlinks to the surviving SDFs.
Targets with no collapsed pose are symlinked wholesale. Read-only w.r.t. outputs/ensemble_r1r2.

Usage:
  PYTHONPATH=$PWD python casp17/scripts/retro_build_sp3_prefiltered_tree.py
"""
import json
import os
import shutil
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "outputs/ensemble_r1r2")
DST = os.path.join(ROOT, "outputs/ensemble_retro/casp16_sp3pre")
SCAN = os.path.join(ROOT, "tests/casp17_retro_gates/casp16_sp3_scan.csv")
DATASETS = ["casp16_l1000_r1r2", "casp16_l2000_r1r2", "casp16_l3000_r1r2", "casp16_l4000_r1r2"]
CACHES = ["pairwise_sucos_cache.json", "pairwise_rmsd_cache.json",
          "pairwise_rmsd_6a_cache.json", "pairwise_rmsd_8a_cache.json", "pairwise_rmsd_10a_cache.json"]


def main():
    scan = pd.read_csv(SCAN)
    bad_by_target = {t: set(g[~g.sp3_ok].model) for t, g in scan.groupby("target")}
    if os.path.exists(DST):
        shutil.rmtree(DST)
    n_filt = n_link = 0
    for ds in DATASETS:
        src_ds = os.path.join(SRC, ds, "targets")
        if not os.path.isdir(src_ds):
            continue
        dst_ds = os.path.join(DST, ds, "targets")
        os.makedirs(dst_ds, exist_ok=True)
        for t in sorted(os.listdir(src_ds)):
            s = os.path.join(src_ds, t)
            if not os.path.isdir(s):
                continue
            bad = bad_by_target.get(t, set())
            d = os.path.join(dst_ds, t)
            if not bad:
                os.symlink(s, d)          # untouched target: share the original
                n_link += 1
                continue
            os.makedirs(d, exist_ok=True)
            for c in CACHES:
                p = os.path.join(s, c)
                if not os.path.exists(p):
                    continue
                cache = json.load(open(p))
                cache = {k: {k2: v2 for k2, v2 in v.items() if k2 not in bad}
                         for k, v in cache.items() if k not in bad}
                json.dump(cache, open(os.path.join(d, c), "w"))
            for extra in ["score_cache_docker.json", "score_cache.json"]:
                p = os.path.join(s, extra)
                if os.path.exists(p):
                    os.symlink(p, os.path.join(d, extra))
            rs_src, rs_dst = os.path.join(s, "ranking_sucos"), os.path.join(d, "ranking_sucos")
            os.makedirs(rs_dst, exist_ok=True)
            for f in os.listdir(rs_src):
                model = f.split("_rank")[0]
                if model in bad:
                    continue
                os.symlink(os.path.join(rs_src, f), os.path.join(rs_dst, f))
            n_filt += 1
            print(f"  {t}: dropped {len(bad)} collapsed pose(s)")
    print(f"\nfiltered {n_filt} target(s), symlinked {n_link} unchanged -> {DST}")


if __name__ == "__main__":
    main()
