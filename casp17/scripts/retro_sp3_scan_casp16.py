"""RETRO: does the sp3 gate ever fire on the CASP16 benchmark?

The sp3 gate only ever caught anything on ONE CASP17 target (T2455), so it cannot be
validated beyond n=1 there. CASP16 has 226 ligand targets with per-pose ground-truth
lDDT already cached, so it is the only place a real ablation is possible.

This script is the prerequisite: a read-only scan of every pose in every CASP16
ranking_sucos pool with the production check (evaluate_topn_clusters.check_sp3_geometry),
reporting which targets have sp3-collapsed poses and whether those poses are good or bad
by ground truth. Nothing is written except the output CSV.

Output: tests/casp17_retro_gates/casp16_sp3_scan.csv

Usage:
  PYTHONPATH=$PWD python casp17/scripts/retro_sp3_scan_casp16.py --workers 12
"""
import argparse
import concurrent.futures
import glob
import json
import os
import re
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "tests/casp17_retro_gates")
DATASETS = ["casp16_l1000_r1r2", "casp16_l2000_r1r2", "casp16_l3000_r1r2", "casp16_l4000_r1r2"]
NAME_RE = re.compile(r"^(.+?)_rank\d+_orig\d+_sucos[\d.]+_pb=(True|False)\.sdf$")


def scan_target(target_dir):
    from casp17_ligand.analysis.evaluate_topn_clusters import check_sp3_geometry
    target = os.path.basename(target_dir)
    ranking = os.path.join(target_dir, "ranking_sucos")
    if not os.path.isdir(ranking):
        return []
    # per-pose ground-truth lDDT, keyed by the sdf basename, from evaluate_ensemble.py
    cache = {}
    cpath = os.path.join(target_dir, "score_cache_docker.json")
    if os.path.exists(cpath):
        try:
            raw = json.load(open(cpath))
            for k, v in raw.items():          # keys are model names, e.g. "af3_model73"
                cache[k] = v.get("lddt_pli") if isinstance(v, dict) else v
        except Exception:
            pass
    rows = []
    for sdf in sorted(glob.glob(os.path.join(ranking, "*.sdf"))):
        m = NAME_RE.match(os.path.basename(sdf))
        if not m:
            continue
        ok, worst = check_sp3_geometry(sdf)
        rows.append(dict(target=target, model=m[1], method=m[1].split("_model")[0],
                         pb=m[2] == "True", sp3_ok=ok, worst_angle=worst,
                         lddt=cache.get(m[1])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    args = ap.parse_args()
    dirs = []
    for ds in args.datasets:
        dirs += sorted(glob.glob(os.path.join(ROOT, "outputs/ensemble_r1r2", ds, "targets", "*")))
    dirs = [d for d in dirs if os.path.isdir(d)]
    print(f"scanning {len(dirs)} target pools")
    with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
        rows = [r for res in ex.map(scan_target, dirs, chunksize=4) for r in res]
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "casp16_sp3_scan.csv"), index=False)

    bad = df[~df.sp3_ok]
    print(f"\nposes scanned {len(df)}, sp3-collapsed {len(bad)} ({100*len(bad)/max(1,len(df)):.2f}%)")
    print(f"targets with >=1 collapsed pose: {bad.target.nunique()} / {df.target.nunique()}")
    if len(bad):
        g = bad.groupby("target").agg(n_bad=("model", "size"), methods=("method", lambda s: ",".join(sorted(set(s)))),
                                      mean_lddt_bad=("lddt", "mean")).sort_values("n_bad", ascending=False)
        g["pool"] = [len(df[df.target == t]) for t in g.index]
        g["mean_lddt_clean"] = [df[(df.target == t) & df.sp3_ok].lddt.mean() for t in g.index]
        pd.set_option("display.width", 200)
        print(g.head(25).round(3).to_string())
    print(f"\nwrote {os.path.join(OUT, 'casp16_sp3_scan.csv')}")


if __name__ == "__main__":
    main()
