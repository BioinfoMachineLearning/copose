"""Compute complete Table-1-aligned baselines on the finalized CASP15 R1+R2 pool
(outputs/ensemble_r1r2/casp15_r1r2, n=18 scored targets, where AF3, Protenix-v1,
and Boltz-2 all use 100 -> pair_iptm top-50 prefiltering and SeedFold retains its
existing 50-pose ensembles on 11/18 scored targets).

Baselines computed identically to CASP16 in Table 1:
  1. PIoU-SuCOS consensus (ours)                  [from cluster_experiment_detail_latest_casp15_r1r2.csv]
  2. Clustered sym.-corr. RMSD (adaptive 2.0 A)   [atom-order-repaired sym.-corr. RMSD + Butina <=60 + PB/sp3]
  3. MULTICOM_ligand published rule               [raw pairwise_rmsd_cache mean + PB top-5 re-partition]
  4. Unclustered sym.-corr. RMSD consensus        [atom-order-repaired sym.-corr. RMSD mean, no clustering]
  5. Unclustered PIoU-SuCOS                       [pairwise_sucos_cache mean, no clustering]
  6. Single methods (pair_iptm on prefiltered 50): AF3 (18), Protenix-v1 (18), Boltz-2 (18), SeedFold (11)
  7. Multi-method pool oracle

Writes strictly to tests/casp17_retro_gates/ (never touches outputs/).
"""
import concurrent.futures
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import casp17_ligand.analysis.evaluate_topn_clusters as etc  # noqa: E402
from casp17_ligand.analysis.confidence_metric_analysis import collect_scores  # noqa: E402
from casp17.scripts.audit_casp16_rmsd_atomorder import model_files, MAX_AUTOMORPHS  # noqa: E402

ENS_DIR = os.path.join(ROOT, "outputs/ensemble_r1r2/casp15_r1r2")
DETAIL_CSV = os.path.join(ROOT, "outputs/ensemble_r1r2/cluster_experiment_detail_latest_casp15_r1r2.csv")
CFG_PATH = os.path.join(ROOT, "configs/model/ensemble_generation_r1r2_casp15.yaml")
OUT_PER = os.path.join(ROOT, "tests/casp17_retro_gates/casp15_r1r2_table1_pertarget.csv")
OUT_SUM = os.path.join(ROOT, "tests/casp17_retro_gates/casp15_r1r2_table1_summary.csv")


def compute_fixed_rmsd_matrix(tdir):
    """Exact same atom-order-repaired, symmetry-corrected ligand RMSD matrix as audit_casp16_rmsd_atomorder.py."""
    from Bio import PDB
    from Bio.PDB.Superimposer import Superimposer
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    files = model_files(tdir)
    parser = PDB.PDBParser(QUIET=True)
    names, mols, cas = [], [], []
    for name, (sdf, pdb) in sorted(files.items()):
        m = Chem.MolFromMolFile(sdf, sanitize=False)
        if m is None or m.GetNumConformers() == 0:
            continue
        try:
            Chem.SanitizeMol(m)
        except Exception:
            pass
        try:
            ca = [r["CA"] for r in parser.get_structure("x", pdb).get_residues() if "CA" in r]
        except Exception:
            continue
        if len(ca) < 3:
            continue
        names.append(name)
        mols.append(m)
        cas.append(ca)

    ref_ca = cas[0]
    coords = []
    for i, m in enumerate(mols):
        pos = m.GetConformer().GetPositions()
        if i == 0:
            coords.append(pos)
        else:
            k = min(len(ref_ca), len(cas[i]))
            sup = Superimposer()
            sup.set_atoms(ref_ca[:k], cas[i][:k])
            rot, tran = np.array(sup.rotran[0]), np.array(sup.rotran[1])
            coords.append(pos @ rot + tran)

    ref = mols[0]
    nat = ref.GetNumAtoms()
    perms = []
    for m in mols:
        if m.GetNumAtoms() != nat:
            perms.append(None)
            continue
        if nat == 1:
            perms.append([np.array([0])])
            continue
        try:
            ms = m.GetSubstructMatches(ref, uniquify=False, useChirality=False, maxMatches=MAX_AUTOMORPHS)
        except Exception:
            ms = ()
        perms.append([np.asarray(x) for x in ms] if ms else None)

    n = len(names)
    mat = np.full((n, n), np.nan)
    usable = [i for i in range(n) if perms[i]]
    for a in range(len(usable)):
        for b in range(a + 1, len(usable)):
            i, j = usable[a], usable[b]
            Pi = coords[i][perms[i][0]]
            best = np.inf
            for pj in perms[j]:
                d = coords[j][pj] - Pi
                v = float(np.sqrt(np.mean(np.sum(d * d, axis=1))))
                if v < best:
                    best = v
            mat[i, j] = mat[j, i] = best

    # Build nested dict for etc.butina_cluster(..., mode="distance")
    pw_dict = {}
    for i, ni in enumerate(names):
        row = {}
        for j, nj in enumerate(names):
            if i != j and not math.isnan(mat[i, j]):
                row[nj] = float(mat[i, j])
        pw_dict[ni] = row
    return names, mat, pw_dict


def mean_neg_dist(names, pw_dict):
    out = {}
    for m in names:
        vs = [v for k, v in pw_dict.get(m, {}).items() if k != m and v is not None and not math.isnan(v)]
        out[m] = -float(np.mean(vs)) if vs else -1e9
    return out


def clustered_rmsd_top5(names, pw_dict, base_info, geom_ok, start_thr=2.0, max_clusters=60, step=0.5, ceil_thr=6.0):
    th = start_thr
    cl = etc.butina_cluster(names, pw_dict, th, mode="distance")
    while len(cl) > max_clusters and th < ceil_thr - 1e-9:
        th = round(th + step, 6)
        cl = etc.butina_cluster(names, pw_dict, th, mode="distance")
    sc = mean_neg_dist(names, pw_dict)
    rinfo = {m: (sc[m], base_info[m][1] if m in base_info else True) for m in names}
    valid_cl, inv_cl = [], []
    for c in cl:
        rep, ok = etc.pick_consensus_pb_rep(c["members"], rinfo, geom_ok=geom_ok)
        if rep is None:
            continue
        key = (len(c["members"]), rinfo[rep][0])
        (valid_cl if ok else inv_cl).append((key, rep))
    valid_cl.sort(key=lambda x: x[0], reverse=True)
    inv_cl.sort(key=lambda x: x[0], reverse=True)
    reps = [x[1] for x in (valid_cl + inv_cl)[:5]]
    if len(reps) < 5:
        seen = set(reps)
        rest = sorted(names, key=lambda m: (bool(rinfo[m][1] and geom_ok.get(m, True)), rinfo[m][0]), reverse=True)
        for m in rest:
            if m not in seen:
                reps.append(m)
                seen.add(m)
            if len(reps) >= 5:
                break
    return reps, len(cl), th


def process_one(args):
    target, ours_m1, ours_b5, cfg = args
    td = os.path.join(ENS_DIR, "targets", target)
    sc_raw = json.load(open(os.path.join(td, "score_cache_docker.json")))
    tt = {k: float(v["lddt_pli"]) for k, v in sc_raw.items()
          if isinstance(v, dict) and v.get("lddt_pli") is not None and not pd.isna(v["lddt_pli"])}

    base_info = etc.parse_ranking_sucos(td)
    geom_ok = etc.build_geom_ok(td, base_info)

    # 1. Atom-order-repaired, symmetry-corrected RMSD
    names, _, pw_fixed = compute_fixed_rmsd_matrix(td)
    sc_fixed = mean_neg_dist(names, pw_fixed)
    ranked_fixed = sorted([m for m in names if m in tt], key=lambda m: sc_fixed[m], reverse=True)
    uncl_rmsd_m1 = tt[ranked_fixed[0]] if ranked_fixed else np.nan
    uncl_rmsd_b5 = max(tt[m] for m in ranked_fixed[:5]) if ranked_fixed else np.nan

    # 2. Clustered sym.-corr. RMSD (adaptive 2.0 A, <= 60)
    cl_reps, cl_n, cl_th = clustered_rmsd_top5(names, pw_fixed, base_info, geom_ok)
    cl_rmsd_m1 = tt.get(cl_reps[0], np.nan) if cl_reps else np.nan
    cl_rmsd_b5 = max([tt[m] for m in cl_reps[:5] if m in tt] or [np.nan])

    # 3. MULTICOM_ligand published rule (raw pairwise_rmsd_cache mean + top-5 stable PB partition)
    pw_raw_rmsd = json.load(open(os.path.join(td, "pairwise_rmsd_cache.json")))
    raw_names = [m for m in pw_raw_rmsd.keys() if m in tt]
    sc_raw_rmsd = mean_neg_dist(raw_names, pw_raw_rmsd)
    ranked_pub = sorted(raw_names, key=lambda m: sc_raw_rmsd[m], reverse=True)
    pub_top5 = ranked_pub[:5]
    # Stable PB re-partition of top-5 (exact Arm D headline definition)
    pub_pb_ordered = [m for m in pub_top5 if base_info.get(m, (0, True))[1]] + [m for m in pub_top5 if not base_info.get(m, (0, True))[1]]
    pub_m1 = tt[pub_pb_ordered[0]] if pub_pb_ordered else np.nan
    pub_m1_nopb = tt[pub_top5[0]] if pub_top5 else np.nan
    pub_b5 = max(tt[m] for m in pub_top5) if pub_top5 else np.nan

    # 4. Unclustered PIoU-SuCOS
    ranked_sucos = sorted([m for m in base_info if m in tt], key=lambda m: base_info[m][0], reverse=True)
    uncl_sucos_m1 = tt[ranked_sucos[0]] if ranked_sucos else np.nan
    uncl_sucos_b5 = max(tt[m] for m in ranked_sucos[:5]) if ranked_sucos else np.nan

    rec = {
        "target": target,
        "n_pool": len(tt),
        "oracle": max(tt.values()),
        "ours_m1": ours_m1,
        "ours_b5": ours_b5,
        "clust_rmsd2_m1": cl_rmsd_m1,
        "clust_rmsd2_b5": cl_rmsd_b5,
        "clust_rmsd2_ncl": cl_n,
        "clust_rmsd2_th": cl_th,
        "multicom_pub_m1": pub_m1,
        "multicom_pub_m1_nopb": pub_m1_nopb,
        "multicom_pub_b5": pub_b5,
        "uncl_rmsd_m1": uncl_rmsd_m1,
        "uncl_rmsd_b5": uncl_rmsd_b5,
        "uncl_sucos_m1": uncl_sucos_m1,
        "uncl_sucos_b5": uncl_sucos_b5,
    }

    # 5. Single methods (pair_iptm)
    for m, mc in cfg["methods"].items():
        m_poses = {k: v for k, v in tt.items() if k.startswith(m + "_model")}
        if not m_poses:
            rec[f"{m}_m1"] = np.nan
            rec[f"{m}_b5"] = np.nan
            rec[f"{m}_oracle"] = np.nan
            continue
        iptm = collect_scores("pair_iptm", m, target, mc["output_dirs"], "")
        ranked = sorted(m_poses.keys(), key=lambda k: iptm.get(int(k.split("_model")[1]), -1e9), reverse=True)
        rec[f"{m}_m1"] = m_poses[ranked[0]]
        rec[f"{m}_b5"] = max(m_poses[k] for k in ranked[:5])
        rec[f"{m}_oracle"] = max(m_poses.values())

    return rec


def paired_stats(a, b, seed=20261210, n_boot=20000):
    mask = a.notna() & b.notna()
    va, vb = a[mask].to_numpy(dtype=float), b[mask].to_numpy(dtype=float)
    diff = va - vb
    nz = diff[np.abs(diff) > 1e-12]
    p = float(wilcoxon(nz).pvalue) if len(nz) >= 2 else np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    bm = diff[idx].mean(axis=1)
    lo, hi = np.quantile(bm, [0.025, 0.975])
    return int(len(diff)), float(va.mean()), float(vb.mean()), float(diff.mean()), float(lo), float(hi), p


def main():
    det = pd.read_csv(DETAIL_CSV).sort_values("target")
    cfg = yaml.safe_load(open(CFG_PATH))
    jobs = [(r.target, float(r.top1_lddt), float(r.top5_best_lddt), cfg) for r in det.itertuples()]

    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(process_one, jobs))

    df = pd.DataFrame(rows).sort_values("target")
    df.to_csv(OUT_PER, index=False)

    comparisons = [
        ("PIoU-SuCOS consensus (ours)", "ours_m1", "ours_b5", "oracle"),
        ("Clustered sym.-corr. RMSD (adaptive 2.0 A)", "clust_rmsd2_m1", "clust_rmsd2_b5", "oracle"),
        ("MULTICOM_ligand published rule", "multicom_pub_m1", "multicom_pub_b5", "oracle"),
        ("Unclustered sym.-corr. RMSD consensus", "uncl_rmsd_m1", "uncl_rmsd_b5", "oracle"),
        ("Unclustered PIoU-SuCOS", "uncl_sucos_m1", "uncl_sucos_b5", "oracle"),
        ("AlphaFold3 (pair_iptm, 50 poses)", "af3_m1", "af3_b5", "af3_oracle"),
        ("Protenix-v1 (pair_iptm, 50 poses)", "protenix_m1", "protenix_b5", "protenix_oracle"),
        ("Boltz-2 (pair_iptm, 50 poses)", "boltz2_m1", "boltz2_b5", "boltz2_oracle"),
        ("SeedFold (pair_iptm, 50 poses)", "seedfold_m1", "seedfold_b5", "seedfold_oracle"),
        ("Multi-method pool oracle", "oracle", "oracle", "oracle"),
    ]

    sum_rows = []
    for label, cm1, cb5, corc in comparisons:
        n1, _, m1_b, dm1, lo1, hi1, p1 = paired_stats(df["ours_m1"], df[cm1])
        n5, _, b5_b, db5, lo5, hi5, p5 = paired_stats(df["ours_b5"], df[cb5])
        orc = float(df[corc].dropna().mean())
        sum_rows.append({
            "procedure": label,
            "n": n1,
            "m1": m1_b,
            "diff_m1": dm1,
            "ci_m1_lo": lo1,
            "ci_m1_hi": hi1,
            "p_m1": p1,
            "b5": b5_b,
            "diff_b5": db5,
            "ci_b5_lo": lo5,
            "ci_b5_hi": hi5,
            "p_b5": p5,
            "oracle": orc,
        })
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(OUT_SUM, index=False)

    pd.set_option("display.width", 220)
    print("\n=== CASP15 R1+R2 COMPLETE TABLE 1 BASELINES (n=18 scored targets) ===")
    print(sdf[["procedure", "n", "m1", "p_m1", "b5", "p_b5", "oracle"]].to_string(
        index=False,
        formatters={
            "m1": lambda x: f"{x:.4f}",
            "b5": lambda x: f"{x:.4f}",
            "oracle": lambda x: f"{x:.4f}",
            "p_m1": lambda x: "---" if pd.isna(x) else f"{x:.4g}",
            "p_b5": lambda x: "---" if pd.isna(x) else f"{x:.4g}",
        },
    ))
    print(f"\nSaved:\n  {OUT_PER}\n  {OUT_SUM}")


if __name__ == "__main__":
    main()
