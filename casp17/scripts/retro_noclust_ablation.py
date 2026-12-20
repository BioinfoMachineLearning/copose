"""RETRO: what does the clustering step (the "first SuCOS vote") actually buy?

The production picker votes with SuCOS twice: cluster poses by pairwise SuCOS and order
clusters by size (vote 1), then inside a cluster take the pose with the highest global
mean SuCOS that also passes PoseBusters (vote 2). Vote 2 is already ablated in
experiments.md §9c (+0.006..+0.012 over taking the Butina centre). Vote 1 was not.

This script supplies the missing control: drop clustering entirely and rank poses by
global mean SuCOS alone, taking the top 5 (optionally PB-filtered). Compares against the
production maxclust configuration on the CASP16 benchmark, where per-pose ground-truth
lDDT is cached. Read-only w.r.t. outputs/ensemble_r1r2.

Output: tests/casp17_retro_gates/casp16_noclust_ablation.csv

Usage:
  PYTHONPATH=$PWD python casp17/scripts/retro_noclust_ablation.py --workers 12
"""
import argparse
import concurrent.futures
import glob
import json
import os
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "tests/casp17_retro_gates")
DATASETS = ["casp16_l1000_r1r2", "casp16_l2000_r1r2", "casp16_l3000_r1r2", "casp16_l4000_r1r2"]


def run_target(target_dir):
    """Rank by global mean SuCOS, no clustering. Returns top-1 / top-5-best ground-truth lDDT."""
    from casp17_ligand.analysis.evaluate_topn_clusters import parse_ranking_sucos
    t = os.path.basename(target_dir)
    info = parse_ranking_sucos(target_dir)          # {model: (global mean SuCOS, pb_valid)}
    if not info:
        return None
    sp = os.path.join(target_dir, "score_cache_docker.json")
    if not os.path.exists(sp):
        sp = os.path.join(target_dir, "score_cache.json")
    if not os.path.exists(sp):
        return None
    raw = json.load(open(sp))
    lddt = {k: (v.get("lddt_pli") if isinstance(v, dict) else v) for k, v in raw.items()}

    def pick(require_pb):
        cand = [(s, m) for m, (s, pb) in info.items() if (pb or not require_pb)]
        cand.sort(key=lambda x: (-x[0], x[1]))       # deterministic tie-break
        return [m for _, m in cand[:5]]
    out = {"target": t}
    for lab, req in [("noclust_pb", True), ("noclust_any", False)]:
        reps = pick(req)
        vals = [lddt.get(m) for m in reps if lddt.get(m) is not None]
        out[f"{lab}_top1"] = lddt.get(reps[0]) if reps else None
        out[f"{lab}_top5"] = max(vals) if vals else None
        out[f"{lab}_rep1"] = reps[0] if reps else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--prod-csv", default=os.path.join(
        ROOT, "outputs/ensemble_retro/casp16_ro/cluster_experiment_detail_latest_sp3off.csv"),
        help="production maxclust run on the same pools")
    args = ap.parse_args()
    dirs = []
    for ds in DATASETS:
        dirs += sorted(glob.glob(os.path.join(ROOT, "outputs/ensemble_r1r2", ds, "targets", "*")))
    dirs = [d for d in dirs if os.path.isdir(d)]
    with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
        rows = [r for r in ex.map(run_target, dirs, chunksize=4) if r]
    nc = pd.DataFrame(rows).set_index("target")

    prod = pd.read_csv(args.prod_csv).set_index("target")[["top1_lddt", "top5_best_lddt", "top1_rep"]]
    prod.columns = ["clust_top1", "clust_top5", "clust_rep1"]
    d = prod.join(nc, how="inner")
    os.makedirs(OUT, exist_ok=True)
    d.to_csv(os.path.join(OUT, "casp16_noclust_ablation.csv"))

    from scipy import stats
    pd.set_option("display.width", 200)
    print(f"CASP16, {len(d)} targets — ground-truth lDDT-PLI\n")
    for col, lab in [("top1", "Top-1"), ("top5", "Top-5 best")]:
        a, b = d[f"clust_{col}"], d[f"noclust_pb_{col}"]
        ok = a.notna() & b.notna()
        diff = (a - b)[ok]
        nz = diff[diff.abs() > 1e-9]
        p = stats.wilcoxon(nz).pvalue if len(nz) > 5 else float("nan")
        print(f"{lab:11s} clustering {a[ok].mean():.4f}  vs  no-clustering {b[ok].mean():.4f}   "
              f"diff {diff.mean():+.4f}  changed {len(nz)}/{ok.sum()}  p={p:.4g}")
    same = (d.clust_rep1 == d.noclust_pb_rep1).sum()
    print(f"\nMODEL 1 identical with and without clustering: {same}/{len(d)}")


if __name__ == "__main__":
    main()
