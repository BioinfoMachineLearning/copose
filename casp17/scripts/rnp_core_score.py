"""Runs N' Poses: our SuCOS consensus vs CORE Score, same pools and same ground truth.

CORE Score (arXiv 2611.27058) scores a pose by how closely its three nearest neighbours
in the ensemble reproduce it, using ligand RMSD capped at T = 2 A:

    S = 1 - (1/3N) sum_i sum_{m=1..3} min(delta_{i,m}, T) / T

It is computed per method over that method's own 25 poses, and used for triage only --
their top-1 is always the highest-ipTM pose. This script reproduces that, then swaps the
distance for the measure our production picker uses, and additionally pools poses across
methods, which CORE never does.

Our distance is 1 - pocket_IoU x L_SuCOS, where pocket_IoU is the Jaccard overlap of the
two poses' 6 A pocket residue sets (keyed by residue number, not coordinates) and L_SuCOS
is SuCOS after RDKit O3A self-alignment of the two ligands. Neither term needs the two
receptors superposed, which is why it transfers across methods; ligand RMSD does need a
binding-site superposition, and we apply pocket-CA Kabsch before measuring it.

Two stages, each cached to disk so they can be rerun cheaply:

  cache  -- read the prediction CIFs, pull out the evaluated ligand and its pocket,
            write one pickle per (method, system)
  score  -- build the pairwise matrices, evaluate CORE with either distance, report
            ROC AUC for top-1 success and oracle success against ipTM

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_core_score.py cache --workers 32
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_core_score.py score --workers 32
"""
import argparse
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RNP = "/bml/Lyuwei/runs_n_poses"
PRED_CSV = os.path.join(RNP, "extract/predictions/predictions")
PRED_CIF = os.path.join(
    RNP, "extract/prediction_files/scicore/home/schwede/durair0000/projects/"
    "plinder-org/Runs-N-Poses/data/paper_data/prediction_files")
CACHE = os.path.join(RNP, "pose_cache")
OUT = os.path.join(ROOT, "tests/rnp")

# Methods we ran ourselves sit outside the release's prediction_files tree. "protenix_v1"
# is our own Protenix-v1 run (rnp_protenix_prep.py), not the release's January-2025
# "protenix" entry -- different model, different cache, do not mix them.
PRED_CIF_OVERRIDE = {"protenix_v1": os.path.join(RNP, "protenix_v1_cif")}
# ... and have no published prediction table, so which ligand is scored, its SMILES and
# the reference instance all come from this method's table. Same reference ligand as the
# published rows is what makes our labels comparable to theirs.
LABEL_SOURCE = {"protenix_v1": "af3"}


def cif_dir(method):
    """Directory holding <system>/seed-N_sample-M.cif for one method."""
    return PRED_CIF_OVERRIDE.get(method, os.path.join(PRED_CIF, method))


def label_source(method):
    """Which method's prediction table names the scored ligand for this method."""
    return LABEL_SOURCE.get(method, method)


def pick_lig_chain(st, chain_name):
    """Chains of `st` that could hold the scored ligand, best candidate first.

    Published methods name it the way OpenStructure did (one letter; Protenix's own CIFs
    keep "B0"/"C0", hence the prefix fallback). Our own runs pass "resname:l03" instead:
    Protenix names ligand residues l01, l02, ... in input order, which pins the entity
    even if the chain letters move, and stays unique when the same chemistry is present
    twice (two copies are two entities, so two residue names).
    """
    if chain_name.startswith("resname:"):
        want = chain_name.split(":", 1)[1]
        return [c for c in st[0] if any(r.name == want for r in c)]
    return [c for c in st[0] if c.name == chain_name] or \
           [c for c in st[0] if c.name.startswith(chain_name)]

# training cutoff <= 2021-09-30, so legal on every system in the benchmark
METHODS_MAIN = ["af3", "protenix", "boltz", "boltz1x", "chai"]
# cutoff 2023-06-01; Runs N' Poses only ran it on systems released after that date
METHODS_LATE = ["boltz2"]
POCKET_CUTOFF = 6.0


# ---------------------------------------------------------------- stage: cache

def _ligand_mol(st, chain_name, smiles):
    """Pull one ligand chain out of a gemmi structure as an RDKit mol with real bonds."""
    import gemmi
    from rdkit import Chem
    from rdkit.Chem import AllChem

    cand = pick_lig_chain(st, chain_name)
    if not cand:
        return None
    sel = gemmi.Structure()
    sel.add_model(gemmi.Model("1"))
    clone = cand[0].clone()
    clone.name = "X"          # PDB has one column for the chain id; "B0" would be truncated
    if chain_name.startswith("resname:"):
        # keep only the named entity: a chain that also carried a cofactor would
        # otherwise hand the scorer one disconnected super-ligand
        want = chain_name.split(":", 1)[1]
        only = gemmi.Chain("X")
        for r in clone:
            if r.name == want:
                only.add_residue(r)
        clone = only
    sel[0].add_chain(clone)
    sel.setup_entities()
    mol = Chem.MolFromPDBBlock(sel.make_pdb_string(), removeHs=True, sanitize=False)
    if mol is None:
        return None
    tmpl = Chem.MolFromSmiles(smiles) if smiles else None
    if tmpl is not None:
        try:
            fixed = AllChem.AssignBondOrdersFromTemplate(tmpl, mol)
            Chem.SanitizeMol(fixed)
            return fixed
        except Exception:
            pass
    try:                                    # distance-inferred bonds, orders unknown
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        return None


AA3 = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL "
          "MSE SEC PYL ASX GLX UNK".split())


def _pocket(st, lig_coords, cutoff=POCKET_CUTOFF):
    """Pocket residue numbers within `cutoff` of the ligand, plus their CA coordinates.

    Keyed by residue number alone, which is what makes the pocket comparable across
    methods without superposing anything. Homo-oligomers share numbering between copies,
    so a contact in either copy maps to the same key -- the same convention
    ensemble_generation._pocket_reskeys uses for homo-chain targets.
    """
    from scipy.spatial import cKDTree

    xyz, keys, chains, ca = [], [], [], {}
    for ci, ch in enumerate(st[0]):
        for res in ch:
            if res.name not in AA3:
                continue
            for a in res:
                xyz.append([a.pos.x, a.pos.y, a.pos.z])
                keys.append(res.seqid.num)
                chains.append((ci, res.seqid.num))
                if a.name == "CA":
                    # keyed by (chain index, residue number). Residue number alone
                    # collapses a homodimer's two chains onto each other -- the second
                    # chain overwrites the first and the superposition is then fitted to
                    # a mixture of both. The pocket *set* below deliberately keeps
                    # residue numbers only, so symmetric copies still map to one pocket.
                    ca[(ci, res.seqid.num)] = [a.pos.x, a.pos.y, a.pos.z]
    if not xyz:
        return set(), {}, set()
    hits = cKDTree(np.asarray(xyz)).query_ball_point(lig_coords, cutoff)
    near = {keys[i] for sub in hits for i in sub}
    near_ch = {chains[i] for sub in hits for i in sub}
    # `ca` holds every CA, not just the pocket's: superposing on one pose's binding site
    # needs the matching residues in the *other* pose, whose pocket may differ.
    # `near` is chain-agnostic (for the SuCOS IoU); `near_ch` keeps the chain (for the fit).
    return near, ca, near_ch


def cache_one(job):
    """job = (method, system, model_lig_chain, smiles). Writes one pickle, returns a note."""
    import gemmi
    method, system, lig_chain, smiles = job
    out = os.path.join(CACHE, method, f"{system}.pkl")
    if os.path.exists(out):
        return (method, system, "cached", 0)
    cifs = sorted(glob.glob(os.path.join(cif_dir(method), system, "seed-*_sample-*.cif")))
    if not cifs:
        return (method, system, "no cif", 0)
    poses = {}
    for cif in cifs:
        name = os.path.basename(cif)[:-4]
        try:
            st = gemmi.read_structure(cif)
            st.setup_entities()
            st.remove_hydrogens()
            mol = _ligand_mol(st, lig_chain, smiles)
            if mol is None or mol.GetNumConformers() == 0:
                continue
            lig = mol.GetConformer().GetPositions()
            keys, cas, keys_ch = _pocket(st, lig)
            # `pocket` stays chain-agnostic for the SuCOS IoU (symmetric copies of a site
            # must map to one pocket); `pocket_ch` keeps the chain so the RMSD fit is not
            # dragged by same-numbered residues on an unrelated chain.
            poses[name] = dict(mol=mol, lig=lig, pocket=keys, cas=cas, pocket_ch=keys_ch)
        except Exception:
            continue
    if not poses:
        return (method, system, "no pose parsed", 0)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump(dict(method=method, system=system, lig_chain=lig_chain,
                         smiles=smiles, poses=poses), fh, protocol=4)
    return (method, system, "ok", len(poses))


def build_jobs(methods, limit=None):
    """One job per (method, system): which model chain holds the evaluated ligand, and its SMILES."""
    jobs = []
    for m in methods:
        # our own runs ship a manifest naming the scored ligand per system, because the
        # release has no prediction table for them (rnp_protenix_v1_link.py)
        man = os.path.join(cif_dir(m), "ligand_manifest.csv")
        if os.path.exists(man):
            t = pd.read_csv(man)
            t = t[t.status == "ok"]
            jobs += [(m, r.system, r.lig_chain,
                      r.smiles if isinstance(r.smiles, str) else None)
                     for r in t.itertuples()]
            continue
        p = os.path.join(PRED_CSV, f"{m}.csv")
        if not os.path.exists(p):
            continue
        cols = pd.read_csv(p, nrows=0).columns
        use = ["target", "ligand_is_proper", "model_ligand_chain_lddt_pli", "model_ligand_smiles"]
        use = [c for c in use if c in cols]
        d = pd.read_csv(p, usecols=use, low_memory=False)
        d["ligand_is_proper"] = d.ligand_is_proper.astype(str).str.lower().eq("true")
        d = d[d.ligand_is_proper]
        # one evaluated ligand per system: the proper ligand with the most rows
        for sysid, g in d.groupby("target"):
            top = g.model_ligand_chain_lddt_pli.value_counts()
            if top.empty:
                continue
            ch = top.index[0]
            smi = g.loc[g.model_ligand_chain_lddt_pli == ch, "model_ligand_smiles"].iloc[0]
            jobs.append((m, sysid, ch, smi if isinstance(smi, str) else None))
    return jobs[:limit] if limit else jobs


def cmd_cache(args):
    import concurrent.futures
    jobs = build_jobs(args.methods, args.limit)
    print(f"{len(jobs)} (method, system) pools to cache")
    counts = {}
    with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
        for i, (m, s, note, n) in enumerate(ex.map(cache_one, jobs, chunksize=4), 1):
            counts[note] = counts.get(note, 0) + 1
            if i % 500 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())),
                      flush=True)
    print("done:", counts)


# ---------------------------------------------------------------- stage: score

def _kabsch(P, Q):
    """Rotation+translation taking P onto Q (both n x 3, same ordering)."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


MAX_CHAIN_PERM = 4          # 4 chains = 24 mappings; 5+ falls back to identity


def pair_rmsd(a, b, max_matches=1000):
    """Ligand RMSD after binding-site superposition, symmetry-corrected two ways.

    Molecular symmetry: a 180-degree phenyl flip is the same pose, so RDKit CalcRMS
    enumerates the automorphisms and takes the minimum.

    Receptor symmetry: in a homodimer the ligand may sit in either copy of an equivalent
    pocket. OpenStructure's BiSyRMSD searches chain mappings for this; fixing chain i of
    one pose to chain i of the other measures the distance between two *different* sites
    and reports a 5-10 A disagreement where OST sees none. So enumerate chain
    permutations and keep the best, which is what made our values match OST again.
    """
    import itertools
    import math
    from rdkit import Chem
    from rdkit.Chem import rdMolAlign
    from rdkit.Geometry import Point3D

    # Permute only among chains that could actually be copies of each other. A full
    # permutation over 5 chains is 120 fits; grouping by (CA count, first resnum, last
    # resnum) -- a cheap stand-in for sequence identity -- turns a 2+2+1 receptor into
    # 2!*2!*1! = 4. Without this the 5-chain receptors fell back to the identity mapping
    # and reported ~85 A where OpenStructure, which does search mappings, saw 0.4 A.
    def _groups(pose):
        g = {}
        for c in {k[0] for k in pose["cas"]}:
            rs = [k[1] for k in pose["cas"] if k[0] == c]
            g.setdefault((len(rs), min(rs), max(rs)), []).append(c)
        return {k: sorted(v) for k, v in g.items()}

    ga, gb = _groups(a), _groups(b)
    maps = [{}]
    if set(ga) == set(gb) and all(len(ga[k]) == len(gb[k]) for k in ga):
        total = 1
        for k in ga:
            total *= math.factorial(len(ga[k]))
        if total <= 48:
            for k in sorted(ga):
                maps = [{**m, **dict(zip(ga[k], perm))}
                        for m in maps for perm in itertools.permutations(gb[k])]
    if maps == [{}]:
        ch_a = sorted({k[0] for k in a["cas"]})
        ch_b = sorted({k[0] for k in b["cas"]})
        maps = [dict(zip(ch_a, ch_b))] if len(ch_a) == len(ch_b) else [{c: c for c in ch_a}]

    best = None
    for cmap in maps:
        common = [k for k in a["cas"] if (cmap.get(k[0]), k[1]) in b["cas"]]
        pk = a.get("pocket_ch")
        shared = [k for k in common if (k in pk if pk else k[1] in a["pocket"])]
        if len(shared) < 4:
            shared = common
        if len(shared) < 4:
            continue
        shared.sort()
        P = np.array([b["cas"][(cmap[c], rn)] for c, rn in shared])
        Q = np.array([a["cas"][k] for k in shared])
        R, t = _kabsch(P, Q)
        moved = (R @ b["lig"].T).T + t
        try:
            prb = Chem.Mol(b["mol"])
            conf = prb.GetConformer()
            for i in range(prb.GetNumAtoms()):
                conf.SetAtomPosition(i, Point3D(*moved[i]))
            v = float(rdMolAlign.CalcRMS(prb, a["mol"], maxMatches=max_matches))
        except Exception:
            if a["lig"].shape != moved.shape:
                continue
            v = float(np.sqrt(((moved - a["lig"]) ** 2).sum(1).mean()))
        if best is None or v < best:
            best = v
    return best


def pair_sucos(a, b):
    """pocket_IoU x L_SuCOS, the quantity our production picker ranks on."""
    from casp17_ligand.utils.pocket_metrics import ligand_sucos
    union = len(a["pocket"] | b["pocket"])
    if union == 0:
        return 0.0
    iou = len(a["pocket"] & b["pocket"]) / union
    if iou == 0.0:
        return 0.0
    return float(iou * ligand_sucos(a["mol"], b["mol"]))


def core_score(dist, k=3, T=2.0):
    """CORE Score from a square distance matrix (np.nan on the diagonal / unusable pairs)."""
    n = dist.shape[0]
    if n < k + 1:
        return None
    pen = []
    for i in range(n):
        row = dist[i][~np.isnan(dist[i])]
        if row.size < k:
            continue
        nearest = np.sort(row)[:k]
        pen.append(np.minimum(nearest, T).sum() / (k * T))
    return None if not pen else float(1.0 - np.mean(pen))


# CORE's own threshold is the RMSD success cutoff, 2 A. For the SuCOS distance
# (1 - pocket_IoU x L_SuCOS) there is no such anchor, so we scan: 0.2 is the production
# clustering threshold for small ligands (SuCOS >= 0.80), 0.4 the floor for large ones.
T_RMSD = [1.0, 2.0, 3.0]
T_SUCOS = [0.1, 0.2, 0.3, 0.4, 0.5]

# Neighbour counts to sweep; 0 = every neighbour in the pool. CORE fixes k=3 without
# justifying it, and a Runs N' Poses pool holds 25 poses per method.
K_SCAN = [1, 2, 3, 5, 8, 12, 20, 0]


def score_one(job):
    """job = (pickle paths forming one pool, label). Returns one row of pool-level scores."""
    paths, label = job
    poses, owner = {}, {}
    for p in paths:
        try:
            with open(p, "rb") as fh:
                d = pickle.load(fh)
        except Exception:
            continue
        for name, pose in d["poses"].items():
            poses[f"{d['method']}::{name}"] = pose
            owner[f"{d['method']}::{name}"] = d["method"]
    names = sorted(poses)
    n = len(names)
    if n < 4:
        return None
    rm = np.full((n, n), np.nan)
    sd = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = poses[names[i]], poses[names[j]]
            r = pair_rmsd(a, b)
            if r is not None:
                rm[i, j] = rm[j, i] = r
            sd[i, j] = sd[j, i] = 1.0 - pair_sucos(a, b)
    row = dict(label=label, n=n, n_methods=len(set(owner.values())),
               rmsd_pairs_ok=float(np.isfinite(rm[np.triu_indices(n, 1)]).mean()))
    for T in T_RMSD:
        row[f"core_rmsd_T{T}"] = core_score(rm, T=T)
    for T in T_SUCOS:
        row[f"core_sucos_T{T}"] = core_score(sd, T=T)
    # the score our production picker actually ranks on: global mean similarity per pose,
    # aggregated over the pool so it can serve as a pool-level triage score too
    sim = 1.0 - sd
    row["mean_sucos"] = float(np.nanmean(sim[np.triu_indices(n, 1)]))
    row["max_pose_mean_sucos"] = float(np.nanmax(np.nanmean(sim, axis=1)))
    # per-pose consensus, for the selection track
    row["poses"] = ";".join(names)
    row["pose_mean_sucos"] = ";".join(f"{v:.5f}" for v in np.nanmean(sim, axis=1))
    return row


def cmd_score(args):
    import concurrent.futures
    pools = []
    if args.cross:
        # one pool per system, pooling every requested method that cached that system
        by_sys = {}
        for m in args.methods:
            for p in sorted(glob.glob(os.path.join(CACHE, m, "*.pkl"))):
                by_sys.setdefault(os.path.basename(p)[:-4], []).append(p)
        need = len(args.methods)
        pools = [(v, f"cross{len(v)}::{k}") for k, v in sorted(by_sys.items())
                 if len(v) >= (need if args.require_all else 2)]
        tag = f"cross_{'_'.join(args.methods)}"
    else:
        for m in args.methods:
            for p in sorted(glob.glob(os.path.join(CACHE, m, "*.pkl"))):
                pools.append(([p], f"{m}::{os.path.basename(p)[:-4]}"))
        tag = "within_method"
    if args.limit:
        pools = pools[:args.limit]
    print(f"{len(pools)} pools ({tag})")
    rows = []
    with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(score_one, pools, chunksize=2), 1):
            if r:
                rows.append(r)
            if i % 200 == 0 or i == len(pools):
                print(f"  {i}/{len(pools)}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"{tag}_core.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}  ({len(rows)} pools)")


def score_mat_one(job):
    """Same pool-level scores as score_one, read from the cached pairwise matrices.

    Exists because within_method_core.csv (2026-12-03) was computed before pair_rmsd's
    multi-chain fix (2026-12-07); the RMSD matrices written by
    `rnp_pipeline_eval.py matrix --metric rmsd` after that date are the corrected ones.
    """
    method, system = job
    rnp = RNP
    try:
        zs = np.load(os.path.join(rnp, "sucos_matrix", method, f"{system}.npz"),
                     allow_pickle=True)
        zr = np.load(os.path.join(rnp, "rmsd_matrix", method, f"{system}.npz"),
                     allow_pickle=True)
    except Exception:
        return None
    if list(zs["models"]) != list(zr["models"]):
        return None
    sim = np.array(zs["matrix"], dtype=float)
    n = sim.shape[0]
    if n < 4:
        return None
    np.fill_diagonal(sim, np.nan)
    sd = 1.0 - sim
    rm = np.array(zr["matrix"], dtype=float)
    np.fill_diagonal(rm, np.nan)
    row = dict(label=f"{method}::{system}", n=n, n_methods=1,
               rmsd_pairs_ok=float(np.isfinite(rm[np.triu_indices(n, 1)]).mean()))
    for T in T_RMSD:
        row[f"core_rmsd_T{T}"] = core_score(rm, T=T)
    for T in T_SUCOS:
        row[f"core_sucos_T{T}"] = core_score(sd, T=T)
    # Is k=3 the right number of neighbours, or just CORE's default? k is the only
    # difference left between their formula and our global mean, so sweep it at each
    # metric's best cap. k=0 means every neighbour, which makes core_sucos collapse onto
    # mean_sucos up to the cap.
    for k in K_SCAN:
        kk = n - 1 if k == 0 else k
        row[f"core_rmsd_k{k}"] = core_score(rm, k=kk, T=2.0)
        row[f"core_sucos_k{k}"] = core_score(sd, k=kk, T=0.5)
    row["mean_sucos"] = float(np.nanmean(sim[np.triu_indices(n, 1)]))
    row["max_pose_mean_sucos"] = float(np.nanmax(np.nanmean(sim, axis=1)))
    return row


def cmd_score_mat(args):
    import concurrent.futures
    jobs = []
    for m in args.methods:
        for p in sorted(glob.glob(os.path.join(RNP, "rmsd_matrix", m, "*.npz"))):
            jobs.append((m, os.path.basename(p)[:-4]))
    print(f"{len(jobs)} within-method pools from matrices")
    with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
        rows = [r for r in ex.map(score_mat_one, jobs, chunksize=16) if r]
    out = os.path.join(OUT, args.out)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}  ({len(rows)} pools)")


def single_copy_systems():
    """(system, model-independent) systems holding exactly one copy of the scored ligand.

    CORE Score restricts every analysis to these; with two copies of the same ligand the
    "which copy is this pose" question contaminates the label.
    """
    a = pd.read_csv(os.path.join(RNP, "annotations.csv"), low_memory=False,
                    usecols=["system_id", "ligand_ccd_code", "ligand_instance_chain",
                             "ligand_is_proper"]).drop_duplicates()
    a = a[a.ligand_is_proper.astype(str).str.lower().eq("true")]
    n = a.groupby(["system_id", "ligand_ccd_code"]).ligand_instance_chain.transform("nunique")
    keep = a[n == 1]
    # and only one proper ligand type overall, so "the evaluated ligand" is unambiguous
    k = keep.groupby("system_id").ligand_ccd_code.nunique()
    return set(k[k == 1].index)


def labels_from_csv(methods, use_pb=False):
    """Per (method, system): was the ipTM top-1 correct, and did the pool hold a correct pose.

    Correct is Runs N' Poses / CORE Score's definition, RMSD < 2 A and lDDT-PLI > 0.8.
    The top-1 is the highest mean ligand-protein chain-pair ipTM pose, matching CORE §2.2.

    With use_pb, the rest of CORE's prospective protocol is applied as well: success also
    requires PoseBusters validity, the top-1 is taken among valid poses only, and an
    ensemble with no valid pose is dropped rather than scored (6.2% of theirs). This needs
    per-pose validity, which the released tables do not carry -- run rnp_posebusters.py.
    """
    pb = {}
    if use_pb:
        for m in methods:
            f = os.path.join(RNP, "pb", f"{m}.csv")
            if os.path.exists(f):
                t = pd.read_csv(f)
                t = t[t.pb_valid.notna()]
                for sysid, pose, v in zip(t.system, t.pose, t.pb_valid.astype(bool)):
                    pb[(m, sysid, pose)] = v
        print(f"loaded per-pose PoseBusters for {len(pb)} poses")
    out = []
    for m in methods:
        p = os.path.join(PRED_CSV, f"{m}.csv")
        if not os.path.exists(p):
            continue
        cols = pd.read_csv(p, nrows=0).columns
        ipt = ("prot_lig_chain_iptm_average_lddt_pli" if
               "prot_lig_chain_iptm_average_lddt_pli" in cols else None)
        use = ["target", "ligand_is_proper", "rmsd", "lddt_pli", "seed", "sample",
               "model_ligand_chain_lddt_pli"] + ([ipt] if ipt else [])
        d = pd.read_csv(p, usecols=[c for c in use if c in cols], low_memory=False)
        d["ligand_is_proper"] = d.ligand_is_proper.astype(str).str.lower().eq("true")
        d = d[d.ligand_is_proper].copy()
        # keep only the evaluated ligand, the same chain cache/build_jobs picked
        keep = d.groupby("target").model_ligand_chain_lddt_pli.transform(
            lambda s: s == s.value_counts().index[0])
        d = d[keep]
        d["correct"] = (d.rmsd < 2.0) & (d.lddt_pli > 0.8)
        d["pose"] = "seed-" + d.seed.astype(str) + "_sample-" + d["sample"].astype(str)
        if use_pb:
            d["pb"] = [pb.get((m, t, p)) for t, p in zip(d.target, d.pose)]
            d = d[d.pb.notna()]
            d["correct"] = d.correct & d.pb.astype(bool)
        for sysid, g in d.groupby("target"):
            g = g.drop_duplicates("pose")
            rec = dict(label=f"{m}::{sysid}", method=m, system=sysid, n_scored=len(g),
                       oracle_success=bool(g.correct.any()),
                       frac_correct=float(g.correct.mean()))
            if use_pb:
                valid = g[g.pb.astype(bool)]
                rec["n_pb_valid"] = len(valid)
                if valid.empty:          # nothing to predict with; CORE drops these
                    continue
                g = valid
            if ipt and g[ipt].notna().any():
                rec["top1_success"] = bool(g.loc[g[ipt].idxmax(), "correct"])
                rec["iptm_max"] = float(g[ipt].max())
                rec["iptm_mean"] = float(g[ipt].mean())
            out.append(rec)
    return pd.DataFrame(out)


def cmd_auc(args):
    """ROC AUC for top-1 success and oracle success, every CORE variant vs ipTM."""
    from sklearn.metrics import roc_auc_score
    sc = pd.read_csv(os.path.join(OUT, args.scores))
    lab = labels_from_csv(args.methods, use_pb=args.pb)
    d = sc.merge(lab, on="label", how="inner")
    print(f"{len(d)} pools with both scores and labels")
    if args.single_copy:
        ok = single_copy_systems()
        before = len(d)
        d = d[d.system.isin(ok)]
        print(f"single-copy filter: {before} -> {len(d)} pools")
    print(f"top-1 success {d.top1_success.mean()*100:.1f}%, "
          f"oracle success {d.oracle_success.mean()*100:.1f}%, "
          f"mean frac correct {d.frac_correct.mean()*100:.1f}%\n")
    score_cols = [c for c in d.columns if c.startswith("core_")] + \
                 ["mean_sucos", "max_pose_mean_sucos", "iptm_max", "iptm_mean"]
    score_cols = [c for c in score_cols if c in d.columns]

    # AUC must be computed per method and then averaged over methods ("equal-model mean
    # ROC AUC", CORE Score §2.2). Pooling every method into one ROC silently turns the
    # measurement into a cross-method score comparison: ipTM in particular is not on a
    # common scale across methods, so a pooled ROC understates it badly.
    rows = []
    for target in ["top1_success", "oracle_success"]:
        if target not in d:
            continue
        for c in score_cols:
            per = {}
            for m, g in d.groupby("method"):
                g = g.dropna(subset=[c, target])
                y = g[target].astype(int)
                if y.nunique() < 2 or len(g) < args.min_pools:
                    continue
                per[m] = roc_auc_score(y, g[c])
            if not per:
                continue
            rows.append(dict(target=target, score=c, n_methods=len(per),
                             auc=float(np.mean(list(per.values()))),
                             **{f"auc_{k}": round(v, 4) for k, v in per.items()}))
    r = pd.DataFrame(rows)
    if r.empty:
        print(f"no score/label pair cleared --min-pools {args.min_pools}; "
              f"cache more systems first")
        return
    piv = r.pivot(index="score", columns="target", values="auc")
    if "top1_success" in piv:
        piv = piv.sort_values("top1_success", ascending=False)
    pd.set_option("display.width", 220)
    print("equal-model mean ROC AUC (per-method AUC averaged over methods)")
    print(piv.round(4).to_string())
    print("\nCORE Score paper reports 0.866 (top-1) / 0.838 (oracle); ipTM 0.757 / 0.759\n")
    print("per-method breakdown, top-1 success:")
    t = r[r.target == "top1_success"].set_index("score")
    cols = [c for c in t.columns if c.startswith("auc_")]
    print(t[cols].round(4).to_string())

    out = os.path.join(OUT, args.out_csv)
    r.to_csv(out, index=False)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in [("cache", cmd_cache), ("score", cmd_score), ("auc", cmd_auc),
                     ("score_mat", cmd_score_mat)]:
        s = sub.add_parser(name)
        s.add_argument("--methods", nargs="+", default=METHODS_MAIN + METHODS_LATE)
        s.add_argument("--workers", type=int, default=16)
        s.add_argument("--limit", type=int)
        if name == "auc":
            s.add_argument("--pb", action="store_true",
                           help="apply CORE's full prospective protocol using per-pose PoseBusters")
            s.add_argument("--single-copy", action="store_true",
                           help="keep only systems with one copy of one proper ligand, as CORE does")
            s.add_argument("--scores", default="within_method_core.csv")
            s.add_argument("--min-pools", type=int, default=50,
                           help="skip a score with fewer labelled pools than this")
        if name == "auc":
            s.add_argument("--out-csv", default="auc_within_method.csv")
        if name == "score_mat":
            s.add_argument("--out", default="within_method_core_postfix.csv")
        if name == "score":
            s.add_argument("--cross", action="store_true",
                           help="pool poses across methods instead of one method at a time")
            s.add_argument("--require-all", action="store_true",
                           help="with --cross, keep only systems every method covers")
        s.set_defaults(fn=fn)
    args = ap.parse_args()
    sys.path.insert(0, ROOT)
    args.fn(args)


if __name__ == "__main__":
    main()
