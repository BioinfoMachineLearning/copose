"""How many neighbours should the consensus score average over?

Production averages each pose's SuCOS similarity against *every* other pose in the pool
(`avg_sucos`, baked into the `ranking_sucos/` filenames). CORE Score (arXiv 2611.27058)
instead averages only the k=3 nearest neighbours, with the distance capped at the success
threshold. On Runs N' Poses' own triage task our k=all beats their k=3 when both are fed
SuCOS (0.8406 vs 0.8378 equal-model mean ROC AUC), which says k is doing real work and is
worth tuning rather than inheriting.

k is the only thing this script changes. Clustering, cluster ordering, the PoseBusters +
sp3 representative gate and the five-rep fill all come from
`evaluate_topn_clusters.process_target` unchanged -- we reach in through the same
`parse_ranking_sucos` seam `retro_stage3.py` uses, so every arm is the competition
pipeline with one number swapped.

Development sets: CASP15 (19 targets) + CASP16 (~227). Held-out: CASP17 T+R.
Runs N' Poses is scored separately by `rnp_core_score.py score-mat` (different pose cache).

Nothing is written under outputs/; results go to tests/casp17_retro_gates/.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/consensus_knn_scan.py --datasets casp15 casp16
  PYTHONPATH=$PWD python -I casp17/scripts/consensus_knn_scan.py --datasets casp17 --workers 8
"""
import argparse
import concurrent.futures as cf
import functools
import glob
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

# Competition Stage 3 config: Butina at 0.80, lower by 0.05 until <=60 clusters, floor 0.30.
MAXCLUST = {"type": "maxclust", "start": 0.80, "max_clusters": 60, "step": 0.05, "floor": 0.30}

# Ground truth for the CASP17 pool: every pose already scored against the released
# answers (casp17.md section 22). CASP15/16 keep their per-target score_cache_docker.json.
CASP17_SCORES = os.path.join(OUT, "casp17_pool_scored.csv")

DATASETS = {
    "casp15": dict(base="outputs/ensemble", dirs=["casp15"]),
    "casp16": dict(base="outputs/ensemble",
                   dirs=["casp16_l1000", "casp16_l2000_struct",
                         "casp16_l3000_struct", "casp16_l4000"]),
    "casp17": dict(base="outputs/ensemble_r1r2",
                   dirs=["casp17_T_r1r2", "casp17_R_r1r2"]),
}

# T2413/T2413v1 and T2451 have no released answer; R2328 is an apo structure; R2387 never
# got a pairwise SuCOS cache (only an _earlystop variant). M2415 is the hybrid target and
# is excluded here because the user scoped this experiment to T and R.
CASP17_KEEP = {
    "T2383", "T2409", "T2410", "T2411", "T2412", "T2414v1", "T2455",
    "R2314", "R2317", "R2318", "R2326", "R2327", "R2329", "R2330", "R2365", "R2390",
}


# ── the one thing we vary ────────────────────────────────────────────────────

def knn_consensus(pairwise, k, floor):
    """{model: mean SuCOS over its k most-similar neighbours}.

    k=0 means every neighbour, which reproduces production's `avg_sucos`.
    floor>0 mirrors CORE's capped penalty: a neighbour further away than the cap cannot
    drag the score down any further, so a pose is judged by its supporters, not by how
    bad the rest of the pool is. In similarity terms that is max(sucos, floor).
    """
    out = {}
    for m, row in pairwise.items():
        vals = np.array([v for mb, v in row.items() if mb != m and v is not None], dtype=float)
        vals = vals[~np.isnan(vals)]
        if vals.size == 0:
            out[m] = 0.0
            continue
        if floor > 0:
            vals = np.maximum(vals, floor)
        vals = np.sort(vals)[::-1]
        out[m] = float(vals[:k].mean() if 0 < k < vals.size else vals.mean())
    return out


# ── memoised versions of the expensive production helpers ────────────────────
# Neither depends on k, so recomputing them for every setting would dominate the runtime:
# build_geom_ok parses one SDF per pose (200 per target).

_geom_cache, _ha_cache = {}, {}
_orig_geom, _orig_ha = etc.build_geom_ok, etc.get_max_heavy_atoms


def _geom_ok_memo(target_dir, ranking_info):
    if target_dir not in _geom_cache:
        _geom_cache[target_dir] = _orig_geom(target_dir, ranking_info)
    return dict(_geom_cache[target_dir])


def _ha_memo(target_id):
    if target_id not in _ha_cache:
        _ha_cache[target_id] = _orig_ha(target_id)
    return _ha_cache[target_id]


# ── ground truth ─────────────────────────────────────────────────────────────

@functools.lru_cache(maxsize=None)
def casp17_lddt():
    """{(target, model_name): lddt_pli} for the whole CASP17 pool."""
    d = pd.read_csv(CASP17_SCORES)
    return {(t, f"{m}_model{i}"): v
            for t, m, i, v in zip(d.target, d.method, d.idx, d.lddt_pli)}


def lddt_lookup(dataset, target_id, target_dir):
    if dataset == "casp17":
        tbl = casp17_lddt()
        return {mn: v for (t, mn), v in tbl.items() if t == target_id}
    for name in ("score_cache_docker.json", "score_cache.json"):
        p = os.path.join(target_dir, name)
        if os.path.exists(p):
            with open(p) as f:
                raw = json.load(f)
            return {k: v["lddt_pli"] for k, v in raw.items()
                    if isinstance(v, dict) and v.get("lddt_pli") is not None}
    return {}


# ── one (target, setting) cell ───────────────────────────────────────────────

def run_target(job):
    dataset, target_id, target_dir, settings = job
    etc.build_geom_ok = _geom_ok_memo
    etc.get_max_heavy_atoms = _ha_memo

    pw_path = os.path.join(target_dir, "pairwise_sucos_cache.json")
    if not os.path.exists(pw_path):
        return []
    with open(pw_path) as f:
        pairwise = json.load(f)
    base_info = etc.parse_ranking_sucos(target_dir)  # for the PoseBusters flags only
    if not base_info:
        return []
    truth = lddt_lookup(dataset, target_id, target_dir)

    rows = []
    for k, floor in settings:
        cons = knn_consensus(pairwise, k, floor)
        patched = {m: (cons.get(m, 0.0), pb) for m, (_, pb) in base_info.items()}
        etc.parse_ranking_sucos = lambda _td, _p=patched: dict(_p)
        try:
            res = etc.process_target((target_dir, f"k{k}_f{floor}", MAXCLUST, "consensus_pb"))
        except Exception as e:                                    # noqa: BLE001
            rows.append(dict(dataset=dataset, target=target_id, k=k, floor=floor,
                             error=str(e)[:200]))
            continue
        if res is None:
            continue
        reps = [r for r in res["top5_reps"].split(";") if r]
        scored = [truth[r] for r in reps if r in truth]
        rows.append(dict(
            dataset=dataset, target=target_id, k=k, floor=floor,
            n_models=res["num_models"], n_clusters=res["num_clusters"],
            threshold=res["threshold"], max_ha=res["max_ha"],
            top1_rep=reps[0] if reps else "",
            top1_lddt=truth.get(reps[0]) if reps else None,
            top5_best=max(scored) if scored else None,
            n_reps=len(reps), n_reps_scored=len(scored),
            oracle=max(truth.values()) if truth else None,
            error="",
        ))
    return rows


def collect(dataset):
    cfg = DATASETS[dataset]
    found = {}
    for d in cfg["dirs"]:
        for p in sorted(glob.glob(os.path.join(ROOT, cfg["base"], d, "targets", "*"))):
            if not os.path.isdir(p):
                continue
            t = os.path.basename(p)
            if dataset == "casp17" and t not in CASP17_KEEP:
                continue
            if os.path.exists(os.path.join(p, "pairwise_sucos_cache.json")):
                found[t] = p            # later dataset dirs win, same as collect_targets
    if dataset != "casp17":
        from casp17_ligand.data.components.target_data import BLACKLISTED_TARGETS
        found = {t: p for t, p in found.items() if t not in BLACKLISTED_TARGETS}
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["casp15", "casp16", "casp17"],
                    choices=list(DATASETS))
    ap.add_argument("--k", nargs="+", type=int, default=[3, 5, 10, 20, 50, 0],
                    help="neighbours to average; 0 = all (production)")
    ap.add_argument("--floor", nargs="+", type=float, default=[0.0, 0.6],
                    help="similarity floor, CORE's cap in similarity units; 0 = no cap")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tag", default="knn_scan")
    args = ap.parse_args()

    settings = [(k, f) for k in args.k for f in args.floor]
    os.makedirs(OUT, exist_ok=True)
    all_rows = []
    for ds in args.datasets:
        targets = collect(ds)
        print(f"{ds}: {len(targets)} targets x {len(settings)} settings", flush=True)
        jobs = [(ds, t, p, settings) for t, p in sorted(targets.items())]
        with cf.ProcessPoolExecutor(args.workers) as ex:
            for i, rows in enumerate(ex.map(run_target, jobs), 1):
                all_rows += rows
                if i % 25 == 0 or i == len(jobs):
                    print(f"  {ds} {i}/{len(jobs)}", flush=True)

    d = pd.DataFrame(all_rows)
    long_path = os.path.join(OUT, f"{args.tag}_long.csv")
    d.to_csv(long_path, index=False)
    print(f"\nwrote {long_path}  ({len(d)} rows)")

    if "error" in d:
        bad = d[d.error.fillna("").astype(str).str.strip().str.len() > 0]
        if len(bad):
            print(f"\n{len(bad)} cells errored, e.g. {bad.iloc[0].to_dict()}")

    ok = d[d.top1_lddt.notna()] if "top1_lddt" in d else d.iloc[:0]
    if not len(ok):
        return
    # Only compare settings on targets where every setting produced a score, otherwise
    # a setting that silently drops hard targets looks better than it is.
    rows = []
    for ds, g in ok.groupby("dataset"):
        n_set = g.groupby(["k", "floor"]).ngroups
        full = g.groupby("target").filter(lambda x: len(x) == n_set)
        for (k, fl), gg in full.groupby(["k", "floor"]):
            rows.append(dict(dataset=ds, k=k, floor=fl, n=len(gg),
                             top1=gg.top1_lddt.mean(), top5=gg.top5_best.mean(),
                             oracle=gg.oracle.mean()))
    s = pd.DataFrame(rows).sort_values(["dataset", "floor", "k"])
    s.to_csv(os.path.join(OUT, f"{args.tag}_summary.csv"), index=False)
    print("\n=== mean lDDT-PLI of the submitted MODEL 1 / best of the 5 submitted ===")
    print("(k=0 means average over every pose, i.e. what we ran at the competition)\n")
    for ds, g in s.groupby("dataset"):
        print(f"-- {ds} (n={int(g.n.iloc[0])} targets, oracle {g.oracle.iloc[0]:.4f}) --")
        print("  floor   k    MODEL 1   best-of-5")
        for _, r in g.iterrows():
            star = "  <- production" if (r.k == 0 and r.floor == 0) else ""
            print(f"  {r.floor:<5.1f} {int(r.k):>3}   {r.top1:.4f}     {r.top5:.4f}{star}")
        print()


if __name__ == "__main__":
    main()
