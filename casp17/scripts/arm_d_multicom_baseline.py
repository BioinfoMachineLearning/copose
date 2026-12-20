"""Arm D — the published MULTICOM_ligand CASP16 ranking rule, run on our pose pools.

WHY THIS ARM EXISTS
    Our pipeline differs from MULTICOM_ligand's CASP16 entry in two independent places:
    the pose generators (we use four co-folding models, they used four docking methods on
    a predicted receptor) and the ranking rule. Comparing end-to-end numbers conflates the
    two. Arm D removes the first difference: their ranking rule, our pools, same poses,
    same pose counts, same ground truth. Whatever gap is left is attributable to ranking.

WHERE THE RULE COMES FROM
    Paper:  MULTICOM_ligand at CASP16, Proteins (PMC12353915).
    Code :  BioinfoMachineLearning/MULTICOM_ligand
              multicom_ligand/models/ensemble_generation.py
                ::consensus_rank_ensemble_predictions   (the ranking)
                ::rank_ensemble_predictions             (pool assembly, dedup)
                ::save_ranked_predictions               (PoseBusters annotation, export)
              scripts/execute_casp16_ensemble_generation_strategy.py
                ::execute_step_4                        (the PoseBusters step)
              configs/model/ensemble_generation.yaml
                max_method_predictions: 40
                method_top_n_to_select: ${max_method_predictions}   (= no per-method cut)
                export_top_n: 5
    A near-identical public version is forked at forks/PoseBench.

    The rule, as implemented there:
      1. Pool = every pose from every method. No confidence prefilter. No clustering.
         Byte-identical duplicate poses are dropped (`unique_ligand_positions`).
      2. Score each pose by the mean pairwise ligand RMSD to every other pose in the pool.
         Lowest mean wins. That is all `consensus_rank_ensemble_predictions` does.
      3. Two re-ranks run on the full ranked list before export:
           `rerank_clashing_predictions(ranked, clash_cutoff=0.2)` sorts by
           (receptor residue-residue clash count, consensus rank) — reproduced here as the
           `model1_clashrr` column; and
           `rerank_ligand_predictions_according_to_method(ranked, "neuralplexer")`, which
           only fires for multi-ligand targets and is inapplicable to us (no NeuralPLexer
           in our pool), so it is not reproduced.
      4. PoseBusters never removes a pose and never changes a rank in their code. Their
         step 4 is an in-place structure swap: if a top-5 complex fails PoseBusters, and
         its OpenMM-relaxed twin passes (or passes more criteria) and sits within the
         closeness threshold, the relaxed coordinates replace the unrelaxed ones at the
         SAME rank. See the docstring of `execute_step_4`.
      5. Export top-5.

HOW WE MAP STEP 3 ONTO OUR POOLS
    We have no relaxed twin for each pose, so their literal swap is not expressible here.
    We therefore report both ends of the range this step can span:
      model1_nopb  — pure consensus rank 1, i.e. PoseBusters does nothing (their code's
                     actual rank behaviour).
      model1       — the consensus top-5 stably re-partitioned so that PoseBusters-valid
                     poses come first. This is the strongest reading of "PoseBusters
                     down-weights the top-5" and is the headline arm-D number.
      model1_clashrr
                   — their clash re-rank applied to the full ranked list first, then the
                     same PoseBusters re-partition of the resulting top-5. This is the most
                     complete reproduction of their export path. It can change which five
                     poses are exported, so best5_clashrr_lddt_pli is reported separately.
    Re-ordering the top-5 cannot change best-of-5, so only MODEL 1 differs between the
    first two.
    PoseBusters is recomputed here with `ensemble_generation.run_posebusters` (dock config,
    PoseBusters only) on the consensus top-5 of every target, so the flag is uniform across
    datasets. We deliberately do not read the `_pb=` suffix off the ranking_sucos filenames:
    per AGENTS.md that suffix is PoseBusters AND an LG chemistry check, and the dataset-level
    `ranking_summary.csv` files are stale for CASP15 and cover only 6 of 189 CASP16 L3000
    targets.

WE DO NOT FIX THEIR RMSD
    Their distance is `forks/PoseBench/posebench/utils/model_utils.py::calculate_rmsd`:
    a plain atom-index-wise RMSD, no graph matching, no symmetry correction. Keeping that
    defect is the point of the arm — a corrected-RMSD arm lives elsewhere
    (casp17/scripts/audit_casp16_rmsd_atomorder.py). Verify the equivalence of our cached
    pairwise values against `calculate_rmsd` with `--spotcheck`.

THE ATOM-ORDER CONFOUND (measured, see --help on the output columns)
    Their pool was four docking methods writing SDFs derived from one input ligand file, so
    all poses plausibly shared one atom order and an index-wise RMSD was close to correct.
    Our pool is four co-folding methods whose CIFs come in at least two atom orders. Every
    cross-order pair in our pool contributes a meaningless number. The per-target columns
    n_atom_order_groups / frac_cross_order_pairs / med_rmsd_{same,cross}_order quantify how
    much of each pool is affected, and model1_sameorder gives arm D re-run inside the single
    largest atom-order group as a diagnostic.

MEASURED (run of 2026-12-09, 261 targets, --pools r1 and --pools r1r2)
    Full MULTICOM export path (consensus -> clash re-rank -> PoseBusters), mean MODEL 1
    lDDT-PLI on the 227 paired CASP16 targets: 0.7799 on the r1 pool, 0.7904 on the r1r2
    pool (+0.0105, Wilcoxon p = 0.349). Our complete pipeline on the same pools is 0.8091
    and 0.8248, so the ranking gap widens from +0.029 to +0.034 as the pool improves —
    arm D does not keep up with a better pool.
    Clash re-rank changes the exported top-5 on 63/261 (r1) and 55/261 (r1r2) targets and
    MODEL 1 on 13 and 15; worth +0.0006 and +0.0008 overall. 226/261 targets contain at
    least one pose whose receptor clashes at cutoff 0.2, median worst count 1.
    Two checks on the arm's validity:
      - On all 227 CASP16 targets this picks the byte-identical rank-1 model as the
        independent reimplementation in audit_casp16_rmsd_atomorder.py (227/227), and the
        mean MODEL 1 lDDT-PLI agrees to 1e-4.
      - The atom-order defect churns the winner but does not cost arm D much: correcting
        the RMSD (graph matching + symmetry, identical pool, identical rule) changes rank 1
        on 195/227 CASP16 targets yet moves mean MODEL 1 only 0.7791 -> 0.7861, +0.0070,
        better on 104 / worse on 91, Wilcoxon p = 0.18. So arm D is not materially penalised
        by a defect that MULTICOM's own single-atom-order pool would have escaped.
    PoseBusters down-weighting changes MODEL 1 on 51/261 targets, mean +0.0030 on those
    (27 better, 24 worse) — the ambiguity in step 3 does not move the headline.

TWO POOLS (--pools)
    r1    the round-1-only CASP16 pools under outputs/ensemble/ (50 poses per method).
    r1r2  the paper's main CASP16 benchmark under outputs/ensemble_r1r2/: 100 poses per
          method generated, pre-filtered to 50 by pocket_plddt_4.5, four methods pooled to
          200. Same 227 targets, same setup as the CASP17 competition run (experiments.md
          §13c). CASP15 has only one pool (there is no r1+r2 CASP15 ensemble on disk;
          outputs/ensemble/casp15_pre_fix_backup is a backup of the same targets and
          outputs/clustering/casp15 holds analysis CSVs, not poses), and the CASP17 T/R
          pools are the r1+r2 ones either way, so only the five CASP16 rows change.

OUTPUTS (all under tests/casp17_retro_gates/, nothing is written under outputs/)
    arm_d_multicom_baseline[_r1r2].csv          one row per dataset x target
    arm_d_multicom_baseline[_r1r2]_summary.csv  one row per dataset + one per CASP edition
    arm_d_rna_rmsd_cache/<target>.json          pairwise RMSD for the 9 CASP17 R targets

USAGE
    PYTHONPATH=$PWD conda run --no-capture-output -n casp17_ligand \
        python casp17/scripts/arm_d_multicom_baseline.py --pools r1   --workers 24
    PYTHONPATH=$PWD conda run --no-capture-output -n casp17_ligand \
        python casp17/scripts/arm_d_multicom_baseline.py --pools r1r2 --workers 24
    PYTHONPATH=$PWD conda run --no-capture-output -n casp17_ligand \
        python casp17/scripts/arm_d_multicom_baseline.py --spotcheck
"""
import argparse
import collections
import concurrent.futures
import glob
import json
import os
import random
import re
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "forks/PoseBench"))

OUT = os.path.join(ROOT, "tests/casp17_retro_gates")
RNA_CACHE = os.path.join(OUT, "arm_d_rna_rmsd_cache")

# CASP17: only targets with a released answer, a holo reference and a scored pool.
CASP17_T = ["T2383", "T2409", "T2410", "T2411", "T2412", "T2414v1", "T2455"]
CASP17_R = ["R2314", "R2317", "R2318", "R2326", "R2327", "R2329", "R2330", "R2365", "R2390"]
CASP17_SCORES = os.path.join(OUT, "casp17_pool_scored.csv")

# (dataset, edition, pool root, explicit target list or None for "all subdirs")
_CASP15 = ("casp15", "CASP15", "outputs/ensemble/casp15", None)
_CASP17 = [
    ("casp17_T", "CASP17", "outputs/ensemble_r1r2/casp17_T_r1r2", CASP17_T),
    ("casp17_R", "CASP17", "outputs/ensemble_r1r2/casp17_R_r1r2", CASP17_R),
]
POOLS = {
    "r1": [
        _CASP15,
        ("casp16_l1000", "CASP16", "outputs/ensemble/casp16_l1000", None),
        ("casp16_l2000_struct", "CASP16", "outputs/ensemble/casp16_l2000_struct", None),
        ("casp16_l3000_struct", "CASP16", "outputs/ensemble/casp16_l3000_struct", None),
        ("casp16_l4000", "CASP16", "outputs/ensemble/casp16_l4000", None),
        *_CASP17,
    ],
    "r1r2": [
        _CASP15,
        ("casp16_l1000", "CASP16", "outputs/ensemble_r1r2/casp16_l1000_r1r2", None),
        ("casp16_l2000_struct", "CASP16", "outputs/ensemble_r1r2/casp16_l2000_r1r2", None),
        ("casp16_l3000_struct", "CASP16", "outputs/ensemble_r1r2/casp16_l3000_r1r2", None),
        ("casp16_l4000", "CASP16", "outputs/ensemble_r1r2/casp16_l4000_r1r2", None),
        *_CASP17,
    ],
}

EXPORT_TOP_N = 5          # their `export_top_n`
CLASH_CUTOFF = 0.2        # their `rerank_clashing_predictions(..., clash_cutoff=0.2)`
# Atomic radii exactly as in MULTICOM_ligand utils/data_utils.py
# ::count_pdb_inter_residue_clashes (hydrogen deliberately absent there too).
CLASH_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80,
               "F": 1.47, "P": 1.80, "CL": 1.75, "MG": 1.73}
POOL_LABEL = "r1"         # set from --pools; only used for the printed header
# Receptor superposition anchor. Their pipeline is protein-only and hard-codes CA.
# CASP17 R targets are RNA and have no CA at all, which is why the production
# pairwise_rmsd_cache for them came out all-zero and was never written to disk.
ANCHORS = ["CA", "C1'", "P"]


# ───────────────────────────── pool discovery ──────────────────────────────
def model_files(tdir):
    """{model_name: (sdf, pdb)} from a target's ranking_sucos directory.

    ranking_sucos is the canonical per-pose export: every pose in the pool is there
    exactly once, and the name before `_rank` is the same key used by
    pairwise_rmsd_cache.json and score_cache_docker.json.
    """
    out = {}
    for sdf in sorted(glob.glob(os.path.join(tdir, "ranking_sucos", "*.sdf"))):
        name = os.path.basename(sdf).split("_rank")[0]
        stem = sdf.rsplit("_sucos", 1)[0]
        pdbs = glob.glob(stem + "*.pdb")
        if pdbs and name not in out:
            out[name] = (sdf, pdbs[0])
    return out


def anchor_atoms(pdb, parser):
    """Receptor superposition atoms: CA, else C1' (RNA), else P."""
    try:
        residues = list(parser.get_structure("x", pdb).get_residues())
    except Exception:
        return []
    for a in ANCHORS:
        got = [r[a] for r in residues if a in r]
        if len(got) >= 3:
            return got
    return []


def ligand_chain_sdfs(tdir, name):
    """All per-ligand-copy SDFs for one model.

    Single-ligand targets: one SDF, the ranking_sucos one. Multi-copy targets (the
    L4000 homodimer) keep one SDF per ligand chain under cif_converted/lig_<CH>/, and
    the production cache takes the minimum over copy assignments — which is a copy
    assignment, not atom-graph matching, so it stays inside the published rule.
    """
    subdirs = sorted(d for d in glob.glob(os.path.join(tdir, "cif_converted", "lig_*"))
                     if os.path.isdir(d))
    if not subdirs:
        return None
    meth, _, idx = name.partition("_model")
    found = []
    for d in subdirs:
        tag = "lig" + os.path.basename(d).split("lig_")[1]
        hits = glob.glob(os.path.join(d, f"*_{meth}_model_{idx}_{tag}_ligand.sdf"))
        if hits:
            found.append(hits[0])
    return found or None


# ─────────────────────────── pairwise RMSD matrix ───────────────────────────
def pairwise_from_cache(tdir, names):
    path = os.path.join(tdir, "pairwise_rmsd_cache.json")
    if not os.path.exists(path):
        return None
    try:
        c = json.load(open(path))
    except Exception:
        return None
    n = len(names)
    m = np.full((n, n), np.nan)
    for i, a in enumerate(names):
        row = c.get(a)
        if not row:
            continue
        for j, b in enumerate(names):
            if i != j and b in row:
                m[i, j] = row[b]
    if np.isfinite(m).sum() == 0 or np.nanmax(m) <= 0:
        return None     # the all-zero RNA degenerate case
    return m


def pairwise_compute(tdir, files, names, cache_path=None):
    """Compute the matrix the way `ensemble_generation.rmsd_consensus_rank` does.

    Per pair: superimpose receptor j onto receptor i over the anchor atoms, apply the
    same rotation/translation to j's ligand, then PoseBench's index-wise
    `calculate_rmsd`. Only the anchor-atom choice differs from production (production
    hard-codes CA, which does not exist in RNA).
    """
    from Bio import PDB
    from Bio.PDB.Superimposer import Superimposer
    from posebench.utils.model_utils import calculate_rmsd
    from casp17_ligand.models.ensemble_generation import read_ligand_positions

    if cache_path and os.path.exists(cache_path):
        try:
            c = json.load(open(cache_path))
            n = len(names)
            m = np.full((n, n), np.nan)
            for i, a in enumerate(names):
                for j, b in enumerate(names):
                    if i != j and a in c and b in c[a]:
                        m[i, j] = c[a][b]
            if np.isfinite(m).sum():
                return m
        except Exception:
            pass

    parser = PDB.PDBParser(QUIET=True)
    cas, pos = [], []
    for nm in names:
        sdf, pdb = files[nm]
        cas.append(anchor_atoms(pdb, parser))
        per_chain = ligand_chain_sdfs(tdir, nm)
        srcs = per_chain if per_chain else [sdf]
        pos.append([p for p in (read_ligand_positions(s) for s in srcs) if p is not None])

    n = len(names)
    m = np.full((n, n), np.nan)
    for i in range(n):
        if len(cas[i]) < 3 or not pos[i]:
            continue
        for j in range(i + 1, n):
            if len(cas[j]) < 3 or not pos[j]:
                continue
            k = min(len(cas[i]), len(cas[j]))
            sup = Superimposer()
            sup.set_atoms(cas[i][:k], cas[j][:k])
            rot, tran = np.array(sup.rotran[0]), np.array(sup.rotran[1])
            best = np.inf
            for pi in pos[i]:
                for pj in pos[j]:
                    if pi.shape != pj.shape:
                        continue
                    v = float(calculate_rmsd(pj @ rot + tran, pi))
                    best = min(best, v)
            if np.isfinite(best):
                m[i, j] = m[j, i] = best

    if cache_path:
        c = collections.defaultdict(dict)
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if i != j and np.isfinite(m[i, j]):
                    c[a][b] = float(m[i, j])
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(c, f)
    return m


def count_clashes(pdb, cutoff=CLASH_CUTOFF):
    """Receptor residue-residue clash count, same definition MULTICOM's re-rank uses.

    A faithful but vectorised transcription of
    `multicom_ligand/utils/data_utils.py::count_pdb_inter_residue_clashes`: their
    per-atom `Bio.PDB.kdtrees` loop is replaced by one `cKDTree.query_pairs`, which
    enumerates each pair once instead of twice (hence no final `// 2`). The three
    exclusions are kept verbatim, including the fact that `atom.parent.id` carries no
    chain, so two residues sharing a sequence number across chains are treated as the
    same residue — a quirk of their code we reproduce rather than fix.

    Verified against a verbatim copy of their function on 12 receptors x cutoffs
    {0.20, 0.63, 0.80} (counts up to 5608): 0 mismatches.
    """
    from Bio import PDB
    from scipy.spatial import cKDTree

    try:
        atoms = [a for a in PDB.PDBParser(QUIET=True).get_structure("p", pdb).get_atoms()
                 if a.element in CLASH_RADII]
    except Exception:
        return None
    if len(atoms) < 2:
        return 0
    coords = np.array([a.coord for a in atoms], dtype="d")
    rad = np.array([CLASH_RADII[a.element] for a in atoms])
    pairs = cKDTree(coords).query_pairs(cutoff * 2 * max(CLASH_RADII.values()),
                                        output_type="ndarray")
    if len(pairs) == 0:
        return 0
    i, j = pairs[:, 0], pairs[:, 1]
    d = np.linalg.norm(coords[i] - coords[j], axis=1)
    keep = d < cutoff * (rad[i] + rad[j])
    n = 0
    for a, b, dd in zip(i[keep], j[keep], d[keep]):
        A, B = atoms[a], atoms[b]
        if A.parent.id == B.parent.id:
            continue
        if (B.name == "C" and A.name == "N") or (B.name == "N" and A.name == "C"):
            continue
        if A.name == "SG" and B.name == "SG" and dd > 1.88:
            continue
        n += 1
    return n


def consensus_order(dist, keep=None):
    """Their rule: ascending mean pairwise RMSD to every other pose in the pool.

    `keep` restricts the pool (used only for the same-atom-order diagnostic);
    the means are then taken within that restricted pool, as they would be if the
    pool had been that set in the first place.
    """
    idx = list(range(dist.shape[0])) if keep is None else list(keep)
    if len(idx) < 2:
        return idx
    sub = dist[np.ix_(idx, idx)]
    with np.errstate(invalid="ignore"):
        mean = np.array([np.nanmean(np.delete(sub[a], a)) for a in range(len(idx))])
    ok = [a for a in range(len(idx)) if np.isfinite(mean[a])]
    ok.sort(key=lambda a: mean[a])
    return [idx[a] for a in ok]


# ───────────────────────────────── per target ──────────────────────────────
def one_target(job):
    tdir, dataset, edition, lddt_map = job
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    from casp17_ligand.models.ensemble_generation import run_posebusters

    target = os.path.basename(tdir)
    files = model_files(tdir)
    if len(files) < EXPORT_TOP_N:
        return dict(dataset=dataset, edition=edition, target=target,
                    n_poses=len(files), skip_reason="pool smaller than top-5")

    if lddt_map is None:
        sc = os.path.join(tdir, "score_cache_docker.json")
        if not os.path.exists(sc):
            return dict(dataset=dataset, edition=edition, target=target,
                        n_poses=len(files), skip_reason="no score_cache_docker.json")
        try:
            raw = json.load(open(sc))
        except Exception:
            return dict(dataset=dataset, edition=edition, target=target,
                        n_poses=len(files), skip_reason="unreadable score cache")
        lddt_map = {k: float(v["lddt_pli"]) for k, v in raw.items()
                    if isinstance(v, dict) and v.get("lddt_pli") is not None}
    if not lddt_map:
        return dict(dataset=dataset, edition=edition, target=target,
                    n_poses=len(files), skip_reason="no ground-truth lDDT-PLI")

    # ── pool assembly: everything, with byte-identical duplicates dropped (their
    #    `unique_ligand_positions`), and the atom-order signature recorded ──
    names, sigs, seen = [], [], set()
    for nm, (sdf, _) in sorted(files.items()):
        mols = [m for m in Chem.SDMolSupplier(sdf) if m is not None and m.GetNumConformers()]
        if not mols:
            continue
        pos = np.vstack([m.GetConformer().GetPositions() for m in mols])
        key = pos.tobytes()
        if key in seen:
            continue
        seen.add(key)
        names.append(nm)
        sigs.append("".join(a.GetSymbol() for m in mols for a in m.GetAtoms()))
    if len(names) < EXPORT_TOP_N:
        return dict(dataset=dataset, edition=edition, target=target,
                    n_poses=len(names), skip_reason="too few readable poses")

    dist = pairwise_from_cache(tdir, names)
    rmsd_source = "production cache"
    if dist is None:
        dist = pairwise_compute(tdir, files, names,
                                cache_path=os.path.join(RNA_CACHE, f"{target}.json"))
        rmsd_source = "recomputed (no usable production cache)"
    if np.isfinite(dist).sum() == 0:
        return dict(dataset=dataset, edition=edition, target=target,
                    n_poses=len(names), skip_reason="no pairwise RMSD obtainable")

    order = consensus_order(dist)
    if len(order) < EXPORT_TOP_N:
        return dict(dataset=dataset, edition=edition, target=target,
                    n_poses=len(names), skip_reason="consensus produced fewer than 5 poses")
    top5 = order[:EXPORT_TOP_N]

    # ── their rerank_clashing_predictions over the FULL ranked list ──
    #    key = (receptor clash count, consensus rank). Poses whose receptor cannot be
    #    counted keep their consensus position by sorting as +inf-free fallback.
    clashes = {i: count_clashes(files[names[i]][1]) for i in order}
    order_cl = sorted(order, key=lambda i: (clashes[i] if clashes[i] is not None else 10 ** 9,
                                            order.index(i)))
    top5_cl = order_cl[:EXPORT_TOP_N]

    # ── PoseBusters on both candidate top-5 sets, then the stable PB-first re-partition ──
    pb = {}
    for i in set(top5) | set(top5_cl):
        sdf, pdb = files[names[i]]
        try:
            pb[i] = bool(run_posebusters(pdb, sdf))
        except Exception:
            pb[i] = False
    top5_pb = [i for i in top5 if pb[i]] + [i for i in top5 if not pb[i]]
    top5_cl_pb = [i for i in top5_cl if pb[i]] + [i for i in top5_cl if not pb[i]]

    def lddt(i):
        return lddt_map.get(names[i])

    def best(ix):
        v = [lddt(i) for i in ix]
        v = [x for x in v if x is not None]
        return max(v) if v else None

    # ── atom-order confound ──
    groups = collections.Counter(sigs)
    big_sig, big_n = groups.most_common(1)[0]
    same_vals, cross_vals = [], []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            if not np.isfinite(dist[a, b]):
                continue
            (same_vals if sigs[a] == sigs[b] else cross_vals).append(dist[a, b])
    n_pairs = len(same_vals) + len(cross_vals)

    keep = [i for i in range(len(names)) if sigs[i] == big_sig]
    so = consensus_order(dist, keep=keep)
    so1 = so[0] if so else None

    pool = [lddt_map[n] for n in names if n in lddt_map]
    row = dict(
        dataset=dataset, edition=edition, target=target,
        n_poses=len(names), n_scored=len(pool), rmsd_source=rmsd_source,
        n_atom_order_groups=len(groups),
        largest_order_group_frac=big_n / len(names),
        frac_cross_order_pairs=(len(cross_vals) / n_pairs) if n_pairs else None,
        med_rmsd_same_order=float(np.median(same_vals)) if same_vals else None,
        med_rmsd_cross_order=float(np.median(cross_vals)) if cross_vals else None,
        model1=names[top5_pb[0]], model1_lddt_pli=lddt(top5_pb[0]),
        model1_method=names[top5_pb[0]].split("_model")[0],
        model1_nopb=names[top5[0]], model1_nopb_lddt_pli=lddt(top5[0]),
        best5_lddt_pli=best(top5),
        top5="|".join(names[i] for i in top5_pb),
        top5_lddt_pli="|".join("" if lddt(i) is None else f"{lddt(i):.4f}" for i in top5_pb),
        n_pb_valid_top5=sum(1 for i in top5 if pb[i]),
        model1_clashrr=names[top5_cl_pb[0]],
        model1_clashrr_lddt_pli=lddt(top5_cl_pb[0]),
        best5_clashrr_lddt_pli=best(top5_cl),
        n_clashing_poses=sum(1 for v in clashes.values() if v),
        max_clashes=max((v for v in clashes.values() if v is not None), default=None),
        clashrr_changed_top5=sorted(top5) != sorted(top5_cl),
        model1_sameorder=None if so1 is None else names[so1],
        model1_sameorder_lddt_pli=None if so1 is None else lddt(so1),
        pool_oracle_lddt_pli=max(pool) if pool else None,
        pool_mean_lddt_pli=float(np.mean(pool)) if pool else None,
        skip_reason=None,
    )
    return row


# ──────────────────────────────── spot check ────────────────────────────────
def spotcheck(n_pairs=6, seed=0):
    """Is the cached pairwise RMSD really their `calculate_rmsd`?"""
    from Bio import PDB
    from Bio.PDB.Superimposer import Superimposer
    from posebench.utils.model_utils import calculate_rmsd
    from casp17_ligand.models.ensemble_generation import read_ligand_positions

    parser = PDB.PDBParser(QUIET=True)
    cases = [("casp16_l1000", "L1001"), ("casp16_l3000_struct", "L3045"),
             ("casp16_l4000", "L4001"), ("casp15", "T1158v2")]
    rnd = random.Random(seed)
    print(f"{'target':10s} {'model_i':20s} {'model_j':20s} {'cached':>10s} "
          f"{'calculate_rmsd':>15s} {'absdiff':>10s}")
    worst = 0.0
    for ds, t in cases:
        tdir = os.path.join(ROOT, "outputs/ensemble", ds, "targets", t)
        cache = json.load(open(os.path.join(tdir, "pairwise_rmsd_cache.json")))
        files = model_files(tdir)
        names = [n for n in files if n in cache]
        for _ in range(n_pairs):
            a, b = rnd.sample(names, 2)
            if b not in cache.get(a, {}):
                continue
            ca_a = anchor_atoms(files[a][1], parser)
            ca_b = anchor_atoms(files[b][1], parser)
            k = min(len(ca_a), len(ca_b))
            sup = Superimposer()
            sup.set_atoms(ca_a[:k], ca_b[:k])
            rot, tran = np.array(sup.rotran[0]), np.array(sup.rotran[1])
            srcs_a = ligand_chain_sdfs(tdir, a) or [files[a][0]]
            srcs_b = ligand_chain_sdfs(tdir, b) or [files[b][0]]
            v = min(float(calculate_rmsd(read_ligand_positions(sb) @ rot + tran,
                                         read_ligand_positions(sa)))
                    for sa in srcs_a for sb in srcs_b)
            c = cache[a][b]
            worst = max(worst, abs(v - c))
            print(f"{t:10s} {a:20s} {b:20s} {c:10.6f} {v:15.6f} {abs(v - c):10.2e}")
    print(f"\nmax |cached - calculate_rmsd| = {worst:.3e}")


# ──────────────────────────────────── main ──────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--pools", choices=sorted(POOLS), default="r1",
                    help="which CASP16 pose pool to rank (see TWO POOLS above)")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--out", default=None,
                    help="default: arm_d_multicom_baseline[_r1r2].csv")
    ap.add_argument("--spotcheck", action="store_true",
                    help="verify the cached pairwise RMSD equals PoseBench's "
                         "calculate_rmsd, then exit")
    args = ap.parse_args()

    if args.spotcheck:
        spotcheck()
        return

    global POOL_LABEL
    POOL_LABEL = args.pools
    datasets = POOLS[args.pools]
    want = args.datasets or [d[0] for d in datasets]
    out_name = args.out or (
        "arm_d_multicom_baseline.csv" if args.pools == "r1"
        else f"arm_d_multicom_baseline_{args.pools}.csv")

    import pandas as pd
    from casp17_ligand.data.components.target_data import BLACKLISTED_TARGETS

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(RNA_CACHE, exist_ok=True)

    casp17 = None
    if any(d.startswith("casp17") for d in want):
        c = pd.read_csv(CASP17_SCORES)
        c["model"] = c.method + "_model" + c.idx.astype(str)
        casp17 = {t: dict(zip(g.model, g.lddt_pli))
                  for t, g in c.dropna(subset=["lddt_pli"]).groupby("target")}

    jobs, dropped = [], []
    for dataset, edition, rel, explicit in datasets:
        if dataset not in want:
            continue
        root = os.path.join(ROOT, rel, "targets")
        targets = explicit if explicit else sorted(
            os.path.basename(p) for p in glob.glob(os.path.join(root, "*"))
            if os.path.isdir(p))
        for t in targets:
            if t in BLACKLISTED_TARGETS:
                dropped.append((dataset, t, "BLACKLISTED_TARGETS"))
                continue
            tdir = os.path.join(root, t)
            if not os.path.isdir(tdir):
                dropped.append((dataset, t, "no pool directory"))
                continue
            lm = casp17.get(t) if edition == "CASP17" else None
            if edition == "CASP17" and not lm:
                dropped.append((dataset, t, "no row in casp17_pool_scored.csv"))
                continue
            jobs.append((tdir, dataset, edition, lm))
    print(f"[pools={args.pools}] {len(jobs)} targets, "
          f"{len(dropped)} dropped up front", flush=True)
    for d in dropped:
        print(f"  dropped {d[0]}/{d[1]}: {d[2]}")

    rows = []
    with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(one_target, jobs, chunksize=1), 1):
            rows.append(r)
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)

    d = pd.DataFrame(rows)
    skipped = d[d.skip_reason.notna()]
    d = d[d.skip_reason.isna()].drop(columns=["skip_reason"])
    path = os.path.join(OUT, out_name)
    print(f"\nwrote {path}  ({len(d)} targets)")
    if len(skipped):
        print("\nskipped during processing:")
        for r in skipped.itertuples():
            print(f"  {r.dataset}/{r.target}: {r.skip_reason}")

    d.insert(0, "pools", args.pools)
    d.to_csv(path, index=False)
    summary = report(d)
    summary.insert(0, "pools", args.pools)
    spath = os.path.join(OUT, out_name.replace(".csv", "_summary.csv"))
    summary.to_csv(spath, index=False)
    print(f"\nwrote {spath}")


def report(d):
    import pandas as rows_pd

    def block(label, g):
        return dict(
            scope=label, n_targets=len(g),
            mean_n_poses=g.n_poses.mean(),
            model1_mean_lddt_pli=g.model1_lddt_pli.mean(),
            model1_nopb_mean_lddt_pli=g.model1_nopb_lddt_pli.mean(),
            model1_clashrr_mean_lddt_pli=g.model1_clashrr_lddt_pli.mean(),
            best5_mean_lddt_pli=g.best5_lddt_pli.mean(),
            best5_clashrr_mean_lddt_pli=g.best5_clashrr_lddt_pli.mean(),
            targets_with_any_clashing_pose=int((g.n_clashing_poses > 0).sum()),
            targets_where_clashrr_changed_top5=int(g.clashrr_changed_top5.sum()),
            pool_oracle_mean_lddt_pli=g.pool_oracle_lddt_pli.mean(),
            pool_mean_lddt_pli=g.pool_mean_lddt_pli.mean(),
            model1_sameorder_mean_lddt_pli=g.model1_sameorder_lddt_pli.mean(),
            mean_n_atom_order_groups=g.n_atom_order_groups.mean(),
            targets_with_multiple_orders=int((g.n_atom_order_groups > 1).sum()),
            mean_frac_cross_order_pairs=g.frac_cross_order_pairs.mean(),
            med_rmsd_same_order=g.med_rmsd_same_order.median(),
            med_rmsd_cross_order=g.med_rmsd_cross_order.median(),
        )

    out = [block(ds, g) for ds, g in d.groupby("dataset")]
    out += [block(f"ALL {e}", g) for e, g in d.groupby("edition")]
    out += [block("ALL", d)]
    s = rows_pd.DataFrame(out)

    print("\n" + "=" * 120)
    print(f"ARM D — published MULTICOM_ligand consensus rule on our pools [{POOL_LABEL}]")
    print("=" * 120)
    hdr = (f"{'scope':22s} {'n':>4s} {'poses':>6s} {'MODEL 1':>9s} {'M1 noPB':>9s} "
           f"{'M1 clashRR':>11s} {'best-of-5':>10s} {'b5 clashRR':>11s} "
           f"{'oracle':>8s} {'pool mean':>10s}")
    print(hdr)
    print("-" * len(hdr))
    for r in s.itertuples():
        print(f"{r.scope:22s} {r.n_targets:4d} {r.mean_n_poses:6.0f} "
              f"{r.model1_mean_lddt_pli:9.4f} {r.model1_nopb_mean_lddt_pli:9.4f} "
              f"{r.model1_clashrr_mean_lddt_pli:11.4f} "
              f"{r.best5_mean_lddt_pli:10.4f} {r.best5_clashrr_mean_lddt_pli:11.4f} "
              f"{r.pool_oracle_mean_lddt_pli:8.4f} {r.pool_mean_lddt_pli:10.4f}")
    print("\nreceptor clash re-rank (their clash_cutoff=0.2): "
          f"{int(s[s.scope == 'ALL'].targets_with_any_clashing_pose.iloc[0])} of "
          f"{int(s[s.scope == 'ALL'].n_targets.iloc[0])} targets have any pose with a "
          "clashing receptor; it changed the exported top-5 on "
          f"{int(s[s.scope == 'ALL'].targets_where_clashrr_changed_top5.iloc[0])}")

    print("\nAtom-order confound (index-wise RMSD is only meaningful within one order)")
    hdr2 = (f"{'scope':22s} {'n':>4s} {'>1 order':>9s} {'mean grps':>10s} "
            f"{'%cross pairs':>13s} {'med same':>9s} {'med cross':>10s} {'M1 same-order':>14s}")
    print(hdr2)
    print("-" * len(hdr2))
    for r in s.itertuples():
        print(f"{r.scope:22s} {r.n_targets:4d} {r.targets_with_multiple_orders:9d} "
              f"{r.mean_n_atom_order_groups:10.2f} "
              f"{100 * r.mean_frac_cross_order_pairs:12.1f}% "
              f"{r.med_rmsd_same_order:9.2f} {r.med_rmsd_cross_order:10.2f} "
              f"{r.model1_sameorder_mean_lddt_pli:14.4f}")
    return s


if __name__ == "__main__":
    main()
