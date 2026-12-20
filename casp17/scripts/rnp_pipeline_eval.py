"""Run OUR ACTUAL submission pipeline on Runs N' Poses and score MODEL 1 / MODEL 1-5.

Everything before this script compared components (CORE's formula with the distance
swapped). That answers a narrow question and does not test the pipeline. This runs the
real thing by importing the production functions rather than reimplementing them:

  pairwise SuCOS  ->  butina_cluster(..., maxclust: start 0.80, <=60 clusters, step 0.05,
                      floor 0.30; raise back up while fewer than 5 clusters)
                  ->  clusters ordered by member count
                  ->  pick_consensus_pb_rep per cluster (highest global-mean SuCOS member
                      that is PoseBusters-valid; whole-cluster fallback if none is)
                  ->  MODEL 1 = representative of the largest cluster

Two pool settings:
  --within   one method's own 25 poses. No ipTM pre-filter: the pool is far too small to
             throw half of it away, and 25 poses often cannot even yield 5 clusters.
  --cross    all methods' poses for the same system (4 x 25 = 100). This is what the
             pipeline was built for and where the homogeneity gap says the room is.

Baselines scored on the identical pools: highest-ipTM pose, a random pose (expectation),
and the pool oracle. Success is Runs N' Poses' definition, BiSyRMSD < 2 A and
lDDT-PLI > 0.8; --require-pb additionally demands PoseBusters validity.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_pipeline_eval.py matrix --workers 32
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_pipeline_eval.py run --within
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_pipeline_eval.py run --cross
"""
import argparse
import glob
import math
import os
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from casp17_ligand.analysis.evaluate_topn_clusters import check_sp3_geometry  # noqa: E402
from rnp_core_score import (CACHE, METHODS_MAIN, OUT, PRED_CSV, RNP,  # noqa: E402
                            cif_dir, pair_rmsd, pair_sucos)  # noqa: E402

MAT = os.path.join(RNP, "sucos_matrix")
MAT_RMSD = os.path.join(RNP, "rmsd_matrix")
# the configuration actually submitted for CASP17 (casp17.md, stage 3)
MAXCLUST = dict(start=0.80, max_clusters=60, step=0.05, floor=0.30, min_clusters=5)


# ------------------------------------------------------------------ stage: matrix

def matrix_one(arg):
    """Pairwise distance matrix for one cached pool -> npz of {models, matrix}. Resumable.

    metric="sucos" gives the quantity our picker ranks on (pocket_IoU x L_SuCOS);
    metric="rmsd" gives binding-site superposed, symmetry-corrected ligand RMSD, which is
    what CORE Score uses, so the two can be compared inside the same selection pipeline.
    """
    path, metric = arg if isinstance(arg, tuple) else (arg, "sucos")
    method = os.path.basename(os.path.dirname(path))
    system = os.path.basename(path)[:-4]
    out = os.path.join(MAT if metric == "sucos" else MAT_RMSD, method, f"{system}.npz")
    if os.path.exists(out):
        return method, system, "cached"
    try:
        with open(path, "rb") as fh:
            d = pickle.load(fh)
    except Exception:
        return method, system, "unreadable"
    poses = d["poses"]
    names = sorted(poses)
    n = len(names)
    if n < 2:
        return method, system, "too small"
    m = np.zeros((n, n)) if metric == "sucos" else np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            if metric == "sucos":
                m[i, j] = m[j, i] = pair_sucos(poses[names[i]], poses[names[j]])
            else:
                v = pair_rmsd(poses[names[i]], poses[names[j]])
                if v is not None:
                    m[i, j] = m[j, i] = v
    ha = max((f.GetNumHeavyAtoms() for f in [poses[names[0]]["mol"]]), default=0)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, models=np.array(names), matrix=m, max_ha=ha)
    return method, system, "ok"


def cmd_matrix(args):
    import concurrent.futures
    paths = []
    for m in args.methods:
        paths += sorted(glob.glob(os.path.join(CACHE, m, "*.pkl")))
    if args.limit:
        paths = paths[:args.limit]
    paths = [(p, args.metric) for p in paths]
    print(f"{len(paths)} pools, metric={args.metric}")
    counts = {}
    with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
        for i, (_, _, note) in enumerate(ex.map(matrix_one, paths, chunksize=4), 1):
            counts[note] = counts.get(note, 0) + 1
            if i % 500 == 0 or i == len(paths):
                print(f"  {i}/{len(paths)}  " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())),
                      flush=True)
    print("done:", counts)


# --------------------------------------------------------------------- stage: run

def load_pb():
    """{(method, system, pose): bool} from our own per-pose PoseBusters run."""
    pb = {}
    for f in sorted(glob.glob(os.path.join(RNP, "pb", "*.csv"))):
        t = pd.read_csv(f)
        t = t[t.pb_valid.notna()]
        for m, s, p, v in zip(t.method, t.system, t.pose, t.pb_valid.astype(bool)):
            pb[(m, s, p)] = v
    return pb


def load_labels(methods, with_filled=True):
    """{(method, system, pose): dict(rmsd, lddt_pli, iptm, src)}.

    Published scores first, then the ones we computed ourselves for the 8% of poses Runs
    N' Poses never scored (rnp_fill_labels.py; validated against published scores at
    100% success-label agreement, see rnp_fill_validate.py). ipTM for a filled pose comes
    from nowhere -- the prediction tables are the only source -- so those poses can vote
    and be clustered but cannot be chosen by an ipTM baseline, which is the honest
    treatment since a real user running ipTM would also not have a score for them.
    """
    lab = {}
    for m in methods:
        p = os.path.join(PRED_CSV, f"{m}.csv")
        # a method we ran ourselves (protenix_v1) has no published table at all, so every
        # one of its poses is a backfilled one -- fall through to the filled/ block
        if os.path.exists(p):
            cols = pd.read_csv(p, nrows=0).columns
            ipt = "prot_lig_chain_iptm_average_lddt_pli"
            use = ["target", "ligand_is_proper", "rmsd", "lddt_pli", "seed", "sample",
                   "model_ligand_chain_lddt_pli", "ranking_score"] + \
                  ([ipt] if ipt in cols else [])
            d = pd.read_csv(p, usecols=[c for c in use if c in cols], low_memory=False)
            d["ligand_is_proper"] = d.ligand_is_proper.astype(str).str.lower().eq("true")
            d = d[d.ligand_is_proper]
            keep = d.groupby("target").model_ligand_chain_lddt_pli.transform(
                lambda s: s == s.value_counts().index[0])
            d = d[keep]
            pose = "seed-" + d.seed.astype(str) + "_sample-" + d["sample"].astype(str)
            nan = [np.nan] * len(d)
            for t, ps, r, l, it, rs in zip(d.target, pose, d.rmsd, d.lddt_pli,
                                           d[ipt] if ipt in d else nan,
                                           d["ranking_score"] if "ranking_score" in d else nan):
                lab[(m, t, ps)] = dict(rmsd=r, lddt_pli=l, iptm=it, rs=rs, src="published")
        if with_filled:
            f = os.path.join(RNP, "filled", f"{m}.csv")
            if os.path.exists(f):
                t2 = pd.read_csv(f)
                t2 = t2[t2.rmsd.notna() & t2.lddt_pli.notna()]
                n0 = len(lab)
                for sy, ps, r, l in zip(t2.system, t2.pose, t2.rmsd, t2.lddt_pli):
                    lab.setdefault((m, sy, ps),
                                   dict(rmsd=r, lddt_pli=l, iptm=np.nan, rs=np.nan,
                                        src="filled"))
                print(f"  [{m}] {len(lab)-n0} poses added from backfill")
        # A method we ran ourselves has no published row, so the loop above left its
        # confidence empty -- and an empty ipTM is not a neutral choice here: it makes the
        # pre-filter keep an arbitrary half of that method's poses while AF3's and
        # Boltz-2's halves are chosen by confidence, and it turns its ipTM baseline into
        # "whichever pose sorts first". We do have the numbers, from Protenix's own
        # summary JSONs (rnp_protenix_v1_report.py). pair_iptm matches the published
        # methods' iptm column; ranking_score matches their ranking_score.
        cf = os.path.join(cif_dir(m), "confidence.csv")
        if os.path.exists(cf):
            c = pd.read_csv(cf)
            n0 = 0
            for sy, ps, pi, rs in zip(c.system, c.pose,
                                      c.pair_iptm if "pair_iptm" in c else c.iptm,
                                      c.ranking_score):
                k = (m, sy, ps)
                if k in lab and pd.isna(lab[k]["iptm"]):
                    lab[k].update(iptm=pi, rs=rs)
                    n0 += 1
            print(f"  [{m}] confidence filled in for {n0} poses from {os.path.basename(cf)}")
    return lab


def cluster_and_pick(models, pairwise, ranking_info, max_ha, geom_ok=None):
    """The production stage-3 ranking, calling the real functions.

    Ordering follows evaluate_topn_clusters.process_target (maxclust + consensus_pb):
    clusters sorted by (size, best member consensus), then walked until five clusters
    have a PB- and sp3-valid representative; clusters with no valid member are appended
    after those. Returns (reps, n_clusters, threshold, legacy_reps).

    legacy_reps is what this script did before the 2026-12-08 audit: size-only order
    (ties fell to whichever Butina centre was found first, i.e. alphabetically af3 over
    boltz2) and the first five clusters taken as-is, so a PB-invalid representative could
    become MODEL 1. Kept only so the audit can report how much the fix moved.
    """
    from casp17_ligand.analysis.evaluate_topn_clusters import (
        butina_cluster, pick_consensus_pb_rep)

    thr = MAXCLUST["start"]
    clusters = butina_cluster(models, pairwise, thr, mode="similarity")
    while len(clusters) > MAXCLUST["max_clusters"] and thr > MAXCLUST["floor"]:
        thr = max(thr - MAXCLUST["step"], MAXCLUST["floor"])
        clusters = butina_cluster(models, pairwise, thr, mode="similarity")
    while len(clusters) < MAXCLUST["min_clusters"] and thr < 0.99:
        thr = min(thr + 0.05, 0.90) if thr < 0.90 else min(thr + 0.01, 0.99)
        clusters = butina_cluster(models, pairwise, thr, mode="similarity")

    legacy = []
    for c in clusters[:5]:
        r, _ = pick_consensus_pb_rep(c["members"], ranking_info, geom_ok=geom_ok)
        if r is not None:
            legacy.append((r, len(c["members"])))

    def best_consensus(c):
        return max((ranking_info[m][0] for m in c["members"] if m in ranking_info),
                   default=-1.0)

    clusters = sorted(clusters, key=lambda c: (len(c["members"]), best_consensus(c)),
                      reverse=True)
    reps, skipped = [], []
    for c in clusters:
        if len(reps) >= 5:
            break
        r, ok = pick_consensus_pb_rep(c["members"], ranking_info, geom_ok=geom_ok)
        if r is not None:
            (reps if ok else skipped).append((r, len(c["members"])))
    for s in skipped:
        if len(reps) >= 5:
            break
        reps.append(s)
    return reps, len(clusters), thr, legacy


def _correct(d, crit):
    """Success definitions. `rnp` is Runs N' Poses / CORE Score; `casp` is what CASP17
    actually ranked on. PoseBusters is deliberately absent from both: CASP does not
    require it, so folding it into the label would impose our pipeline's internal check
    on every baseline as well."""
    if d is None or pd.isna(d["rmsd"]) or pd.isna(d["lddt_pli"]):
        return None
    if crit == "casp":
        return bool(d["rmsd"] <= 2.5)
    return bool((d["rmsd"] < 2.0) and (d["lddt_pli"] > 0.8))


def run_pool(models, mat, owners, system, pb, lab, max_ha, prefilter_frac=None,
             mols=None, rmsd_mat=None, prefilter_metric="pair_iptm", pplddt=None):
    n = len(models)
    keys = [(owners[i], system, models[i].split("::")[-1]) for i in range(n)]
    recs = [lab.get(k) for k in keys]
    meths = sorted(set(owners))

    # Within-method ipTM ranking. Never compared across methods: Protenix's ipTM averages
    # 0.905 and Chai-1's 0.355, so a pooled ranking is a scale artefact, not a judgement.
    by_meth = {}
    for mm in meths:
        idx = [i for i in range(n) if owners[i] == mm]
        idx.sort(key=lambda i: -(recs[i]["iptm"] if recs[i] and not pd.isna(recs[i]["iptm"])
                                 else -np.inf))
        by_meth[mm] = idx

    # The pre-filter metric is separate from the ipTM ordering used by the baselines.
    # CASP16 (experiments.md section 6) picked pocket_plddt_4.5 + Top-10 over pair_iptm,
    # so that is what the submission used and what we should reproduce here.
    if prefilter_metric != "pair_iptm" and pplddt is not None:
        pf_rank = {}
        for mm in meths:
            idx = [i for i in range(n) if owners[i] == mm]
            idx.sort(key=lambda i: -(pplddt.get(keys[i], -np.inf)))
            pf_rank[mm] = idx
    else:
        pf_rank = by_meth

    sel = list(range(n))
    if prefilter_frac:
        # round half up: 50% of 25 poses is 13, not the 12 Python's banker's rounding gives
        sel = sorted(j for mm in meths
                     for j in pf_rank[mm][:max(1, math.ceil(len(pf_rank[mm]) * prefilter_frac))])
    if len(sel) < 4:
        return None

    out = dict(system=system, n_poses=n, n_after_prefilter=len(sel),
               n_methods=len(meths), methods="+".join(meths))

    sub = [models[i] for i in sel]
    pairwise = {models[i]: {models[j]: float(mat[i, j]) for j in sel if j != i} for i in sel}
    gmean = {models[i]: float(np.sum(mat[i, sel]) / (len(sel) - 1)) for i in sel}
    ranking_info = {models[i]: (gmean[models[i]], bool(pb.get(keys[i], True))) for i in sel}
    # sp3 gate, the same one the submission used: a linearised sp3 centre cannot be a
    # cluster's face, but it still votes. Reading it off the cached Mol instead of an SDF
    # gives the identical verdict (angles agree to 5 decimal places).
    geom_ok = {}
    for i in sel:
        try:
            m = mols[i] if mols else None
            geom_ok[models[i]] = True if m is None else check_sp3_geometry(m)[0]
        except Exception:
            geom_ok[models[i]] = True
    out["n_sp3_bad"] = sum(1 for v in geom_ok.values() if not v)
    reps, n_clust, thr, legacy = cluster_and_pick(sub, pairwise, ranking_info, max_ha,
                                                  geom_ok=geom_ok)
    if not reps:
        return None
    out.update(n_clusters=n_clust, threshold=thr, top_cluster_frac=reps[0][1] / len(sel),
               n_reps=len(reps))
    idx_of = {m: i for i, m in enumerate(models)}
    rep_idx = [idx_of[r] for r, _ in reps]
    legacy_idx = [idx_of[r] for r, _ in legacy]
    out["model1_changed_vs_legacy"] = bool(legacy_idx[:1] != rep_idx[:1])

    # Clean no-clustering ablation: the same SuCOS matrix, the same global-mean consensus
    # and the same PB/sp3 preference, only the Butina step removed. This isolates what
    # clustering adds. (The CORE selector below changes the distance as well, so it
    # cannot answer that question on its own.)
    def _valid(i):
        return ranking_info[models[i]][1] and geom_ok.get(models[i], True)
    by_cons = sorted(sel, key=lambda i: -gmean[models[i]])
    nocl_idx = [i for i in by_cons if _valid(i)] + [i for i in by_cons if not _valid(i)]

    # PoseBench's published consensus ranking (Morehead et al., posebench/models/
    # ensemble_generation.py::consensus_rank_ensemble_predictions): rank every pose by its
    # mean pairwise ligand RMSD to the rest of the pool, lowest wins. Prior art from the
    # same group and the baseline our SuCOS consensus is really measured against, so it
    # belongs in the table. Their calculate_rmsd is index-wise with no graph match, which
    # is harmless here (Runs N' Poses re-wrote every method's ligand through one
    # OpenStructure pipeline, so atom order agrees across methods in 297/300 sampled
    # systems) but not on our own CASP16 outputs -- see audit_casp16_rmsd_atomorder.py.
    pb_rmsd_order = None
    if rmsd_mat is not None:
        mean_r = {}
        for i in sel:
            row = np.array([rmsd_mat[i, j] for j in sel if j != i], dtype=float)
            row = row[~np.isnan(row)]
            if row.size:
                mean_r[i] = float(row.mean())
        if len(mean_r) >= 5:
            pb_rmsd_order = sorted(mean_r, key=mean_r.get)

    # each method's own recommended ranking score (AF3 ranking_score, Boltz confidence)
    by_meth_rs = {}
    for mm in meths:
        idx = [i for i in range(n) if owners[i] == mm]
        idx.sort(key=lambda i: -(recs[i]["rs"] if recs[i] and not pd.isna(recs[i].get("rs"))
                                 else -np.inf))
        by_meth_rs[mm] = idx

    # Baselines that never compare ipTM across methods:
    #   each method's own best pose (one per method), and a round-robin over the
    #   within-method rankings to fill five slots.
    rr = []
    for rank in range(n):
        for mm in meths:
            if rank < len(by_meth[mm]):
                rr.append(by_meth[mm][rank])
        if len(rr) >= 5:
            break
    rr = rr[:5]

    # what the round-robin baseline actually drew, e.g. "af3:3+boltz2:2"
    comp = {}
    for i in rr:
        comp[owners[i]] = comp.get(owners[i], 0) + 1
    out["rr_composition"] = "+".join(f"{k}:{v}" for k, v in sorted(comp.items()))

    # continuous scores: a success rate alone hides whether a pick was 0.81 or 0.98
    def _lddt(i):
        r = recs[i]
        return None if r is None or pd.isna(r["lddt_pli"]) else float(r["lddt_pli"])

    def _rmsd(i):
        r = recs[i]
        return None if r is None or pd.isna(r["rmsd"]) else float(r["rmsd"])

    m1 = rep_idx[0]
    out["lddt_model1"] = _lddt(m1)
    out["rmsd_model1"] = _rmsd(m1)
    vals = [v for v in (_lddt(i) for i in rep_idx) if v is not None]
    out["lddt_best_of_5"] = max(vals) if vals else None
    vals = [v for v in (_lddt(i) for i in rr) if v is not None]
    out["lddt_iptm_rr5"] = max(vals) if vals else None
    allv = [v for v in (_lddt(i) for i in range(n)) if v is not None]
    out["lddt_oracle"] = max(allv) if allv else None
    out["lddt_mean_pool"] = float(np.mean(allv)) if allv else None
    for mm in meths:
        b = by_meth[mm][0] if by_meth[mm] else None
        out[f"lddt_iptm_top1_{mm}"] = _lddt(b) if b is not None else None
        # best of that method's own top-5, the single-method equivalent of best-of-5
        v5 = [v for v in (_lddt(i) for i in by_meth[mm][:5]) if v is not None]
        out[f"lddt_top5_{mm}"] = max(v5) if v5 else None

    # CORE Score as a *selector*. The paper only uses it to triage a whole ensemble and
    # always picks top-1 by ipTM, so this ranking is our construction of the most natural
    # per-pose version of their score: a pose's penalty is the capped mean distance to its
    # three nearest neighbours, so the best-supported pose wins. Same inputs as our picker
    # (post-prefilter subset), only the distance and the aggregation differ.
    core_order = None
    if rmsd_mat is not None:
        pen = {}
        for i in sel:
            row = np.array([rmsd_mat[i, j] for j in sel if j != i], dtype=float)
            row = row[~np.isnan(row)]
            if row.size >= 3:
                pen[i] = float(np.minimum(np.sort(row)[:3], 2.0).sum() / (3 * 2.0))
        if len(pen) >= 5:
            core_order = sorted(pen, key=pen.get)

    for crit in ["rnp", "casp"]:
        ok = [_correct(r, crit) for r in recs]
        scored = [i for i in range(n) if ok[i] is not None]
        if len(scored) < 4:
            continue
        p = "" if crit == "rnp" else "casp_"
        out[f"{p}model1"] = ok[rep_idx[0]]
        rl = [ok[i] for i in rep_idx if ok[i] is not None]
        out[f"{p}best_of_5"] = bool(any(rl)) if rl else None
        out[f"{p}oracle"] = bool(any(ok[i] for i in scored))
        out[f"{p}oracle_after_prefilter"] = bool(any(ok[i] for i in sel if ok[i]))
        out[f"{p}random_expect"] = float(np.mean([ok[i] for i in scored]))
        rr_ok = [ok[i] for i in rr if ok[i] is not None]
        out[f"{p}iptm_rr5"] = bool(any(rr_ok)) if rr_ok else None
        if core_order:
            out[f"{p}core_top1"] = ok[core_order[0]]
            c5 = [ok[i] for i in core_order[:5] if ok[i] is not None]
            out[f"{p}core_best_of_5"] = bool(any(c5)) if c5 else None
        if pb_rmsd_order:
            out[f"{p}pbench_top1"] = ok[pb_rmsd_order[0]]
            c5 = [ok[i] for i in pb_rmsd_order[:5] if ok[i] is not None]
            out[f"{p}pbench_best_of_5"] = bool(any(c5)) if c5 else None
        out[f"{p}nocl_top1"] = ok[nocl_idx[0]]
        c5 = [ok[i] for i in nocl_idx[:5] if ok[i] is not None]
        out[f"{p}nocl_best_of_5"] = bool(any(c5)) if c5 else None
        out[f"{p}legacy_model1"] = ok[legacy_idx[0]] if legacy_idx else None
        c5 = [ok[i] for i in legacy_idx if ok[i] is not None]
        out[f"{p}legacy_best_of_5"] = bool(any(c5)) if c5 else None
        for mm in meths:
            b = by_meth[mm][0] if by_meth[mm] else None
            out[f"{p}iptm_top1_{mm}"] = ok[b] if b is not None else None
            b = by_meth_rs[mm][0] if by_meth_rs[mm] else None
            out[f"{p}rs_top1_{mm}"] = ok[b] if b is not None else None
    return out


def run_one(job):
    kind, system, paths, prefilter, pb, lab, pf_metric, pplddt = job
    models, blocks, owners, has = [], [], [], 0
    for p in paths:
        z = np.load(p, allow_pickle=True)
        meth = os.path.basename(os.path.dirname(p))
        names = [f"{meth}::{x}" for x in z["models"].tolist()]
        models += names
        blocks.append((meth, names, z["matrix"]))
        owners += [meth] * len(names)
        has = max(has, int(z["max_ha"]))
    n = len(models)
    if n < 4:
        return None
    mat = np.zeros((n, n))
    pos = {m: i for i, m in enumerate(models)}
    for meth, names, m in blocks:          # within-method blocks come from the npz
        for a in range(len(names)):
            for b in range(len(names)):
                mat[pos[names[a]], pos[names[b]]] = m[a, b]
    # keyed by the exact method combination: af3+boltz2 and the five-method pool are
    # different matrices for the same system and must not share a file
    combo = "_".join(sorted({os.path.basename(os.path.dirname(p)) for p in paths}))
    cross_cache = os.path.join(MAT, f"cross_{combo}", f"{system}.npz")
    if len(blocks) > 1 and os.path.exists(cross_cache):
        z = np.load(cross_cache, allow_pickle=True)
        if list(z["models"]) == models:
            mat = z["matrix"]
            blocks = blocks[:1]           # already complete, skip recomputation
    if len(blocks) > 1:                    # cross-method blocks need computing
        import pickle as pk
        poses = {}
        for meth, names, _ in blocks:
            with open(os.path.join(CACHE, meth, f"{system}.pkl"), "rb") as fh:
                d = pk.load(fh)
            for nm in names:
                poses[nm] = d["poses"][nm.split("::", 1)[1]]
        for bi in range(len(blocks)):
            for bj in range(bi + 1, len(blocks)):
                for a in blocks[bi][1]:
                    for b in blocks[bj][1]:
                        v = pair_sucos(poses[a], poses[b])
                        mat[pos[a], pos[b]] = mat[pos[b], pos[a]] = v
        os.makedirs(os.path.dirname(cross_cache), exist_ok=True)
        np.savez_compressed(cross_cache, models=np.array(models), matrix=mat)
    # same assembly for the RMSD matrix, used only by the CORE Score baseline. Missing
    # files just mean that baseline is skipped for this pool, not that the pool is lost.
    rmsd_mat = None
    rpaths = [p.replace(MAT + os.sep, MAT_RMSD + os.sep) for p in paths]
    if all(os.path.exists(rp) for rp in rpaths):
        rcombo = os.path.join(MAT_RMSD, f"cross_{combo}", f"{system}.npz")
        if len(paths) > 1 and os.path.exists(rcombo):
            z = np.load(rcombo, allow_pickle=True)
            if list(z["models"]) == models:
                rmsd_mat = z["matrix"]
        if rmsd_mat is None:
            rmsd_mat = np.full((n, n), np.nan)
            for rp in rpaths:
                z = np.load(rp, allow_pickle=True)
                meth = os.path.basename(os.path.dirname(rp))
                nm = [f"{meth}::{x}" for x in z["models"].tolist()]
                mm = z["matrix"]
                for a in range(len(nm)):
                    for b in range(len(nm)):
                        if nm[a] in pos and nm[b] in pos:
                            rmsd_mat[pos[nm[a]], pos[nm[b]]] = mm[a, b]
            if len(paths) > 1:
                try:
                    import pickle as pk
                    pz = {}
                    for rp in rpaths:
                        meth = os.path.basename(os.path.dirname(rp))
                        with open(os.path.join(CACHE, meth, f"{system}.pkl"), "rb") as fh:
                            dd = pk.load(fh)
                        for nm2, pose in dd["poses"].items():
                            pz[f"{meth}::{nm2}"] = pose
                    owners_of = dict(zip(models, owners))
                    for ia in range(n):
                        for ib in range(ia + 1, n):
                            if owners_of[models[ia]] == owners_of[models[ib]]:
                                continue
                            v = pair_rmsd(pz[models[ia]], pz[models[ib]])
                            if v is not None:
                                rmsd_mat[ia, ib] = rmsd_mat[ib, ia] = v
                    os.makedirs(os.path.dirname(rcombo), exist_ok=True)
                    np.savez_compressed(rcombo, models=np.array(models), matrix=rmsd_mat)
                except Exception:
                    pass

    mols = None
    graphs = {}
    try:
        import pickle as pk
        from rdkit import Chem
        cache_mols = {}
        for meth in sorted({os.path.basename(os.path.dirname(p)) for p in paths}):
            with open(os.path.join(CACHE, meth, f"{system}.pkl"), "rb") as fh:
                dd = pk.load(fh)
            for nm, pose in dd["poses"].items():
                cache_mols[f"{meth}::{nm}"] = pose["mol"]
            # build_jobs picks "the evaluated ligand" per method, by that method's most
            # frequent model chain. In multi-ligand systems two methods can land on
            # different molecules, and then every cross-method SuCOS in the pool compares
            # two different ligands. Flag it so it can be excluded or fixed upstream.
            m0 = next(iter(dd["poses"].values()))["mol"]
            try:
                graphs[meth] = Chem.MolToSmiles(Chem.RemoveHs(m0), isomericSmiles=False)
            except Exception:
                graphs[meth] = f"natoms={m0.GetNumHeavyAtoms()}"
        mols = [cache_mols.get(m) for m in models]
    except Exception:
        mols = None
    r = run_pool(models, mat, owners, system, pb, lab, has,
                 prefilter_frac=prefilter, mols=mols, rmsd_mat=rmsd_mat,
                 prefilter_metric=pf_metric, pplddt=pplddt)
    if r:
        r["kind"] = kind
        r["lig_mismatch"] = len(set(graphs.values())) > 1 if graphs else None
    return r


def cmd_run(args):
    import concurrent.futures
    pb = load_pb()
    lab = load_labels(args.methods)
    print(f"{len(pb)} poses with PoseBusters, {len(lab)} poses with a reference score")
    pplddt = None
    if args.prefilter_metric != "pair_iptm":
        pplddt = {}
        col = args.prefilter_metric
        for m in args.methods:
            f = os.path.join(RNP, "pocket_plddt", f"{m}.csv")
            if not os.path.exists(f):
                continue
            t = pd.read_csv(f)
            if col not in t:
                continue
            for sy, ps, v in zip(t.system, t.pose, t[col]):
                pplddt[(m, sy, ps)] = float(v)
        print(f"loaded {col} for {len(pplddt)} poses")

    jobs = []
    if args.cross:
        by_sys = {}
        for m in args.methods:
            for p in sorted(glob.glob(os.path.join(MAT, m, "*.npz"))):
                by_sys.setdefault(os.path.basename(p)[:-4], []).append(p)
        need = len(args.methods)
        for s, ps in sorted(by_sys.items()):
            if len(ps) >= need:
                jobs.append(("cross", s, ps, args.prefilter, pb, lab,
                             args.prefilter_metric, pplddt))
    else:
        for m in args.methods:
            for p in sorted(glob.glob(os.path.join(MAT, m, "*.npz"))):
                jobs.append((m, os.path.basename(p)[:-4], [p], args.prefilter, pb, lab,
                             args.prefilter_metric, pplddt))
    if args.limit:
        jobs = jobs[:args.limit]
    tag = args.tag or (("cross_" + "_".join(args.methods)) if args.cross else "within")
    if args.prefilter:
        tag += f"_pf{int(args.prefilter*100)}"
        if args.prefilter_metric != "pair_iptm":
            tag += "_" + args.prefilter_metric.replace(".", "")
    print(f"{len(jobs)} pools -> {tag}")

    rows = []
    with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(run_one, jobs, chunksize=2), 1):
            if r:
                rows.append(r)
            if i % 500 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)

    d = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"pipeline_{tag}.csv")
    d.to_csv(out, index=False)
    report(d, tag, args)
    print(f"\nwrote {out}")


def report(d, tag, args):
    meths = sorted({m for s in d.methods for m in s.split("+")})
    print(f"\n================ {tag} ================")
    print(f"{len(d)} pools | 每池姿势 {d.n_poses.median():.0f}"
          + (f" -> 预筛后 {d.n_after_prefilter.median():.0f}" if args.prefilter else "")
          + f" | 聚类数中位 {d.n_clusters.median():.0f}"
          f" | 最大簇占 {d.top_cluster_frac.median()*100:.0f}%")
    thr = d.threshold
    print(f"Butina 阈值: 中位 {thr.median():.2f}，"
          f"等于设计值 0.80 的池 {(thr <= 0.8001).mean()*100:.0f}%，"
          f"被顶到 >0.85 的池 {(thr > 0.85).mean()*100:.0f}%"
          + (f"，降到 <0.80 的池 {(thr < 0.7999).mean()*100:.0f}%"))
    if "model1_changed_vs_legacy" in d:
        print(f"排序按正赛 process_target 修正后 MODEL 1 换人的池: "
              f"{int(d.model1_changed_vs_legacy.sum())}")
    if "lig_mismatch" in d and d.lig_mismatch.notna().any():
        print(f"各方法缓存的配体不是同一个分子的池: {int(d.lig_mismatch.fillna(False).sum())}"
              f"（这些池的跨方法 SuCOS 在比不同分子）")
    for crit, name in [("", "Runs N' Poses 口径 (RMSD<2 且 lDDT-PLI>0.8)"),
                       ("casp_", "CASP 口径 (RMSD<=2.5)")]:
        if f"{crit}model1" not in d:
            continue
        print(f"\n  -- {name} --")
        rows = [(f"{crit}model1", "我们流程 MODEL 1"),
                (f"{crit}best_of_5", "我们流程 MODEL 1-5 最好"),
                (f"{crit}legacy_model1", "  (审计前的排序) MODEL 1"),
                (f"{crit}legacy_best_of_5", "  (审计前的排序) MODEL 1-5 最好"),
                (f"{crit}nocl_top1", "消融: 同 SuCOS 共识、不聚类，第 1"),
                (f"{crit}nocl_best_of_5", "消融: 同 SuCOS 共识、不聚类，前 5"),
                (f"{crit}pbench_top1", "基线: PoseBench consensus（平均 RMSD 最小），第 1"),
                (f"{crit}pbench_best_of_5", "基线: PoseBench consensus，前 5")]
        for m in meths:
            rows.append((f"{crit}iptm_top1_{m}", f"基线: 只用 {m}，取它自己 ipTM 最高"))
            rows.append((f"{crit}rs_top1_{m}", f"基线: 只用 {m}，取它自己 ranking_score 最高"))
        if len(meths) > 1:
            rows.append((f"{crit}iptm_rr5", "基线: 各方法按自身 ipTM 轮流取，共 5 个"))
        rows += [(f"{crit}core_top1", "基线: CORE 罚分(RMSD)选第 1（我们构造的选择器）"),
                 (f"{crit}core_best_of_5", "基线: CORE 罚分(RMSD)选前 5")]
        rows += [(f"{crit}oracle_after_prefilter", "预筛后池内 oracle"),
                 (f"{crit}oracle", "全池 oracle"),
                 (f"{crit}random_expect", "随机抽一个（期望）")]
        for col, label in rows:
            if col in d:
                v = d[col].dropna()
                if len(v):
                    print(f"     {label:38s} {v.mean()*100:5.1f}%   (n={len(v)})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in [("matrix", cmd_matrix), ("run", cmd_run)]:
        s = sub.add_parser(name)
        s.add_argument("--methods", nargs="+", default=METHODS_MAIN)
        s.add_argument("--workers", type=int, default=16)
        s.add_argument("--limit", type=int)
        if name == "matrix":
            s.add_argument("--metric", choices=["sucos", "rmsd"], default="sucos")
        if name == "run":
            g = s.add_mutually_exclusive_group()
            g.add_argument("--within", action="store_true")
            g.add_argument("--cross", action="store_true")
            s.add_argument("--prefilter", type=float,
                           help="keep this fraction of each method's poses by its own "
                                "pair_iptm before clustering; 0.5 is the submitted setting")
            s.add_argument("--tag")
            s.add_argument("--prefilter-metric", default="pair_iptm",
                           choices=["pair_iptm", "pocket_plddt_4.5", "pocket_plddt_6.0",
                                    "ligand_plddt"],
                           help="what the pre-filter ranks on; CASP16 chose pocket_plddt_4.5")
        s.set_defaults(fn=fn)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
