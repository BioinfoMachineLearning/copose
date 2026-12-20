"""Is the CASP16 "SuCOS beats ligand RMSD" result an artefact of our RMSD implementation?

`ensemble_generation.rmsd_consensus_rank` compares two poses as
`aligned_pos_j - raw_positions[i]` -- element-wise, by atom index. It never matches the
two molecular graphs and never corrects for molecular symmetry. Different co-folding
methods write the ligand's atoms in different orders (af3/protenix share one order,
boltz2/seedfold another), so for 4 of the 6 cross-method pairs in CASP16 that subtraction
pairs up atoms that are not the same atom. Measured on pose pairs the SuCOS cache calls
near-identical (>= 0.9): the cached RMSD reads 7.72 A where a graph-matched,
symmetry-corrected RMSD reads 1.09 A.

That matters because the headline ablation for contribution #1 ("same pipeline, only the
consensus metric changes: SuCOS 0.8077 vs RMSD 0.7860, +0.0218, Wilcoxon p = 0.0088") used
that RMSD. If cross-method RMSD is systematically inflated, the RMSD arm is not "ligand
RMSD", it is "ligand RMSD with scrambled atom correspondence", and the comparison is
rigged in SuCOS's favour without anyone intending it.

This script rebuilds the RMSD arm correctly and reruns the same consensus ranking:

  per target, per model: ligand coordinates + protein CAs from ranking_sucos/
  -> align every receptor onto one reference receptor's CAs  (N fits, not N^2; validated
     below against the production pairwise-fit values on the pairs where production is
     trustworthy, i.e. same method and therefore same atom order)
  -> canonicalise atom order against the reference molecule and collect its automorphisms
     via RDKit GetSubstructMatches, so symmetry is handled the way CalcRMS would
  -> pairwise RMSD = min over automorphisms, in the common frame
  -> rank 1 = lowest mean distance to all other poses (production's consensus rule)
  -> score rank 1 with the per-model lDDT-PLI already in score_cache_docker.json

The SuCOS arm is read from the existing pairwise_sucos_cache.json with the identical
consensus rule and the identical model set, so the two arms differ only in the distance.

MEASURED (run of 2026-12-09, mean rank-1 lDDT-PLI)
                   CASP15 (18)   CASP16 r1 (227)   CASP16 r1r2 (227)
    rmsd_cached       0.6167         0.7791             0.7878
    rmsd_fixed        0.6991         0.7861             0.8038
    sucos             0.6742         0.7920             0.8087
  The CASP16 ordering sucos > rmsd_fixed > rmsd_cached holds on both pools, but on the
  main r1r2 pool the sucos-over-rmsd_fixed margin stops being significant (+0.0049,
  p = 0.19) while the fixed-over-cached margin becomes significant (+0.0160, p = 0.0059) --
  i.e. on the better pool most of the apparent SuCOS advantage is the RMSD defect.

  VALIDITY LIMIT -- the fixed arm is only trustworthy for single-ligand-copy targets.
  It reads one ligand copy (the single molecule in the ranking_sucos SDF) and places all
  poses in ONE common frame fitted to model 0's receptor, whereas the production cache
  superimposes each pair directly and minimises over ligand-copy assignments using
  cif_converted/lig_*. Where those differ, the built-in same-method check fires: production
  and the fixed arm must agree on same-method pairs, so med_fixed_same_method /
  med_cached_same_method >> 1 marks a target where the fixed arm is comparing either the
  wrong ligand copy or a badly fitted frame. Observed ratio > 2 on 9/228 (r1) and 12/228
  (r1r2) CASP16 targets, almost all L4000 homodimer -- small enough not to move the CASP16
  means -- but on 10/19 CASP15 targets, up to 36x on the 7-12 chain heteromers
  (H1135, H1171v1/v2, H1172v1-v4). Treat the CASP15 rmsd_fixed column as invalid; the 8
  targets that pass the check are listed in the report.

POSE POOLS (--pools)
  r1      the round-1-only CASP16 pools under outputs/ensemble/ (4 methods x 50 poses,
          nothing pre-filtered, 200 per target). This is what the original run used.
  r1r2    the paper's main CASP16 benchmark under outputs/ensemble_r1r2/: 100 poses per
          method generated, pre-filtered to 50 by pocket_plddt_4.5, 4 methods pooled to
          200. Same 227 scored targets.
  casp15  the single CASP15 pool under outputs/ensemble/casp15 (150-250 poses per target;
          SeedFold is missing for some heteromers). There is no r1+r2 CASP15 pool on disk.

  Target set is "every subdirectory of <pool>/targets". No blacklist is applied: the
  blacklisted targets (L3103, T1181) are in the CSV but carry no ground-truth lDDT-PLI, so
  report()'s dropna removes them -> 227 CASP16 / 18 CASP15 targets in every summary.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/audit_casp16_rmsd_atomorder.py \
      --pools r1r2 --workers 32
Nothing is written outside tests/casp17_retro_gates/, and an existing output file is never
overwritten without --force.
"""
import argparse
import collections
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

OUT = os.path.join(ROOT, "tests/casp17_retro_gates")
MAX_AUTOMORPHS = 200

# --pools -> [(dataset label, pool root relative to ROOT)], and the default output name.
# The dataset labels are kept identical across r1 and r1r2 so the two CSVs join directly,
# even though the r1r2 directories drop the "_struct" suffix.
POOLS = {
    "r1": [
        ("casp16_l1000", "outputs/ensemble/casp16_l1000"),
        ("casp16_l2000_struct", "outputs/ensemble/casp16_l2000_struct"),
        ("casp16_l3000_struct", "outputs/ensemble/casp16_l3000_struct"),
        ("casp16_l4000", "outputs/ensemble/casp16_l4000"),
    ],
    "r1r2": [
        ("casp16_l1000", "outputs/ensemble_r1r2/casp16_l1000_r1r2"),
        ("casp16_l2000_struct", "outputs/ensemble_r1r2/casp16_l2000_r1r2"),
        ("casp16_l3000_struct", "outputs/ensemble_r1r2/casp16_l3000_r1r2"),
        ("casp16_l4000", "outputs/ensemble_r1r2/casp16_l4000_r1r2"),
    ],
    "casp15": [
        ("casp15", "outputs/ensemble/casp15"),
    ],
}
DEFAULT_OUT = {
    "r1": "casp16_rmsd_atomorder_fixed.csv",
    "r1r2": "casp16_rmsd_atomorder_fixed_r1r2.csv",
    "casp15": "casp15_rmsd_atomorder_fixed.csv",
}


def model_files(tdir):
    """{model_name: (sdf, pdb)} from a target's ranking_sucos directory."""
    out = {}
    for sdf in sorted(glob.glob(os.path.join(tdir, "ranking_sucos", "*.sdf"))):
        base = os.path.basename(sdf)
        name = base.split("_rank")[0]
        stem = sdf.rsplit("_sucos", 1)[0]
        pdbs = glob.glob(stem + "*.pdb")
        if pdbs and name not in out:
            out[name] = (sdf, pdbs[0])
    return out


def consensus_rank1(models, dist):
    """Production's rule: lowest mean distance to every other pose wins."""
    n = len(models)
    if n < 2:
        return None
    with np.errstate(invalid="ignore"):
        mean = np.array([np.nanmean(np.delete(dist[i], i)) for i in range(n)])
    if np.all(np.isnan(mean)):
        return None
    return models[int(np.nanargmin(mean))]


def consensus_rank1_sim(models, sim):
    """Same rule for a similarity (SuCOS): highest mean similarity wins."""
    n = len(models)
    if n < 2:
        return None
    with np.errstate(invalid="ignore"):
        mean = np.array([np.nanmean(np.delete(sim[i], i)) for i in range(n)])
    if np.all(np.isnan(mean)):
        return None
    return models[int(np.nanargmax(mean))]


def consensus_scores(mat, is_similarity):
    """Per-pose consensus score on a "higher is better" scale.

    Mean value to every other pose in the pool, negated for a distance so that the
    best pose is always the maximum. argmax of this reproduces consensus_rank1 /
    consensus_rank1_sim exactly, including their first-occurrence tie-breaking.
    """
    n = mat.shape[0]
    with np.errstate(invalid="ignore"):
        mean = np.array([np.nanmean(np.delete(mat[i], i)) for i in range(n)])
    return mean if is_similarity else -mean


def best_of_n(scores, lddts, n_top):
    """Highest ground-truth lDDT-PLI among the n_top best-scoring poses."""
    idx = [i for i in np.argsort(-scores, kind="stable") if np.isfinite(scores[i])]
    vals = [lddts[i] for i in idx[:n_top] if lddts[i] is not None]
    return max(vals) if vals else None


def consensus_lddt_spearman(scores, lddts):
    """Spearman(consensus score, true lDDT-PLI) inside one target's pool.

    This asks a different question from rank-1: not "is the winner good" but
    "does the consensus score order the whole pool by true quality".
    """
    from scipy import stats
    pair = [(s, l) for s, l in zip(scores, lddts)
            if l is not None and np.isfinite(s)]
    if len(pair) < 5:
        return None, len(pair)
    s = [p[0] for p in pair]
    l = [p[1] for p in pair]
    if len(set(s)) < 2 or len(set(l)) < 2:
        return None, len(pair)
    r = stats.spearmanr(s, l).statistic
    return (None if np.isnan(r) else float(r)), len(pair)


def one_target(job):
    tdir, dataset, dump_dir = job
    from Bio import PDB
    from Bio.PDB.Superimposer import Superimposer
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    target = os.path.basename(tdir)
    files = model_files(tdir)
    sc_path = os.path.join(tdir, "score_cache_docker.json")
    if len(files) < 5 or not os.path.exists(sc_path):
        return None
    try:
        scores = json.load(open(sc_path))
    except Exception:
        return None

    def lddt(name):
        r = scores.get(name)
        if not isinstance(r, dict):
            return None
        v = r.get("lddt_pli")
        return None if v is None else float(v)

    parser = PDB.PDBParser(QUIET=True)
    names, mols, cas = [], [], []
    for name, (sdf, pdb) in sorted(files.items()):
        m = Chem.MolFromMolFile(sdf)
        if m is None or m.GetNumConformers() == 0:
            continue
        try:
            ca = [r["CA"] for r in parser.get_structure("x", pdb).get_residues()
                  if "CA" in r]
        except Exception:
            continue
        if len(ca) < 3:
            continue
        names.append(name)
        mols.append(m)
        cas.append(ca)
    if len(names) < 5:
        return None

    # one receptor fit per model, onto model 0's receptor
    ref_ca = cas[0]
    coords, order_sig = [], []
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
        order_sig.append("".join(a.GetSymbol() for a in m.GetAtoms()))

    # atom correspondence against the reference molecule, with its automorphisms
    ref = mols[0]
    nat = ref.GetNumAtoms()
    perms = []            # perms[i] = list of index arrays mapping ref atom -> mol i atom
    for i, m in enumerate(mols):
        if m.GetNumAtoms() != nat:
            perms.append(None)
            continue
        try:
            ms = m.GetSubstructMatches(ref, uniquify=False, useChirality=False,
                                       maxMatches=MAX_AUTOMORPHS)
        except Exception:
            ms = ()
        perms.append([np.asarray(x) for x in ms] if ms else None)

    n = len(names)
    fixed = np.full((n, n), np.nan)
    usable = [i for i in range(n) if perms[i]]
    for a in range(len(usable)):
        for b in range(a + 1, len(usable)):
            i, j = usable[a], usable[b]
            # ref-order coordinates for i (one arbitrary match is enough), all matches for j
            Pi = coords[i][perms[i][0]]
            best = np.inf
            for pj in perms[j]:
                d = coords[j][pj] - Pi
                v = float(np.sqrt(np.mean(np.sum(d * d, axis=1))))
                if v < best:
                    best = v
            fixed[i, j] = fixed[j, i] = best

    # production's own cached pairwise RMSD and SuCOS, same models
    def load_cache(fn):
        p = os.path.join(tdir, fn)
        if not os.path.exists(p):
            return None
        try:
            c = json.load(open(p))
        except Exception:
            return None
        m = np.full((n, n), np.nan)
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if i != j and a in c and b in c[a]:
                    m[i, j] = c[a][b]
        return m

    cached = load_cache("pairwise_rmsd_cache.json")
    sucos = load_cache("pairwise_sucos_cache.json")

    # Diagnostic only. The receptor fit above superimposes the FIRST min(len) CA atoms of
    # each pair, so if two methods emit different numbers of CAs (truncated or re-ordered
    # chains, which happens on the CASP15 heteromers) the common frame is unreliable --
    # for the fixed arm and, identically, for the production pairwise caches it is compared
    # against. >1 here means at least one such pair exists in this target's pool.
    row = dict(dataset=dataset, target=target, n_models=n,
               n_atom_order_groups=len(set(order_sig)),
               n_receptor_ca_counts=len(set(len(c) for c in cas)),
               n_perm_failed=sum(1 for p in perms if not p))

    # sanity: on same-method pairs production should already be right, so the
    # common-frame fit must agree with its pairwise fit there
    if cached is not None:
        meth = [x.split("_model")[0] for x in names]
        same, cross_same_order, cross_diff_order = [], [], []
        for i in range(n):
            for j in range(i + 1, n):
                if np.isnan(fixed[i, j]) or np.isnan(cached[i, j]):
                    continue
                pair = (cached[i, j], fixed[i, j])
                if meth[i] == meth[j]:
                    same.append(pair)
                elif order_sig[i] == order_sig[j]:
                    cross_same_order.append(pair)
                else:
                    cross_diff_order.append(pair)
        for lab, v in [("same_method", same), ("cross_same_order", cross_same_order),
                       ("cross_diff_order", cross_diff_order)]:
            if v:
                v = np.asarray(v)
                row[f"n_{lab}"] = len(v)
                row[f"med_cached_{lab}"] = float(np.median(v[:, 0]))
                row[f"med_fixed_{lab}"] = float(np.median(v[:, 1]))

    # dump the corrected matrix in the production pairwise_rmsd_cache.json layout
    # ({modelA: {modelB: value}}, finite entries only) so it is a drop-in replacement
    if dump_dir:
        out = collections.defaultdict(dict)
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if i != j and np.isfinite(fixed[i, j]):
                    out[a][b] = float(fixed[i, j])
        os.makedirs(dump_dir, exist_ok=True)
        tmp = os.path.join(dump_dir, f".{target}.json.tmp")
        with open(tmp, "w") as f:
            json.dump(out, f)
        os.replace(tmp, os.path.join(dump_dir, f"{target}.json"))
        row["n_models_in_matrix"] = sum(1 for a in names if out.get(a))

    lddts = [lddt(x) for x in names]
    for lab, mat, fn, is_sim in [("rmsd_fixed", fixed, consensus_rank1, False),
                                 ("rmsd_cached", cached, consensus_rank1, False),
                                 ("sucos", sucos, consensus_rank1_sim, True)]:
        if mat is None:
            continue
        r1 = fn(names, mat)
        row[f"{lab}_rank1"] = r1
        row[f"{lab}_lddt"] = lddt(r1) if r1 else None
        sc = consensus_scores(mat, is_sim)
        row[f"{lab}_best5_lddt"] = best_of_n(sc, lddts, 5)
        rho, npair = consensus_lddt_spearman(sc, lddts)
        row[f"{lab}_spearman"] = rho
        row[f"{lab}_spearman_n"] = npair
    vals = [lddt(x) for x in names]
    vals = [v for v in vals if v is not None]
    row["oracle_lddt"] = max(vals) if vals else None
    row["mean_lddt"] = float(np.mean(vals)) if vals else None
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--pools", choices=sorted(POOLS), default="r1",
                    help="which pose pool to rank (see POSE POOLS above)")
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="restrict to these dataset labels")
    ap.add_argument("--out", default=None, help="default: per --pools, see DEFAULT_OUT")
    ap.add_argument("--force", action="store_true",
                    help="allow overwriting an existing output CSV")
    ap.add_argument("--dump-matrices", metavar="DIR", default=None,
                    help="also write the full corrected N x N RMSD matrix per target to "
                         "DIR/<TARGET>.json, in the same {modelA: {modelB: value}} layout "
                         "as the production pairwise_rmsd_cache.json. Relative paths are "
                         "resolved under tests/casp17_retro_gates/.")
    args = ap.parse_args()
    import concurrent.futures
    import pandas as pd

    out_path = os.path.join(OUT, args.out or DEFAULT_OUT[args.pools])
    if os.path.exists(out_path) and not args.force:
        sys.exit(f"refusing to overwrite {out_path} (pass --force or --out)")

    dump_dir = args.dump_matrices
    if dump_dir:
        if not os.path.isabs(dump_dir):
            dump_dir = os.path.join(OUT, dump_dir)
        if not os.path.abspath(dump_dir).startswith(os.path.abspath(OUT) + os.sep):
            sys.exit(f"--dump-matrices must stay under {OUT}, got {dump_dir}")
        os.makedirs(dump_dir, exist_ok=True)
        print(f"dumping corrected matrices to {dump_dir}", flush=True)

    jobs = []
    for ds, rel in POOLS[args.pools]:
        if args.datasets and ds not in args.datasets:
            continue
        for t in sorted(glob.glob(os.path.join(ROOT, rel, "targets", "*"))):
            if os.path.isdir(t):
                jobs.append((t, ds, dump_dir))
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"[pools={args.pools}] {len(jobs)} targets", flush=True)

    rows = []
    with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(one_target, jobs, chunksize=1), 1):
            if r:
                rows.append(r)
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  kept {len(rows)}", flush=True)

    d = pd.DataFrame(rows)
    d.insert(0, "pools", args.pools)
    os.makedirs(OUT, exist_ok=True)
    d.to_csv(out_path, index=False)
    print(f"\nwrote {out_path}  ({len(d)} targets)")
    report(d)


def report(d):
    import pandas as pd
    from scipy import stats
    print(f"\n原子顺序分组数 >1 的靶点: {(d.n_atom_order_groups > 1).sum()}/{len(d)}"
          f"；图匹配失败的模型总数 {int(d.n_perm_failed.sum())}")
    if "n_receptor_ca_counts" in d:
        bad = d[d.n_receptor_ca_counts > 1]
        print(f"受体 CA 原子数在方法间不一致的靶点: {len(bad)}/{len(d)}"
              + (f"  ({', '.join(bad.target.tolist()[:8])})" if len(bad) else ""))
    for lab in ["same_method", "cross_same_order", "cross_diff_order"]:
        c, f = f"med_cached_{lab}", f"med_fixed_{lab}"
        if c in d and d[c].notna().any():
            print(f"  {lab:18s} 靶点 {d[c].notna().sum():3d}  缓存中位 {d[c].median():5.2f} Å"
                  f"  修正后中位 {d[f].median():5.2f} Å  差 {(d[c]-d[f]).median():+5.2f} Å")

    cols = ["sucos_lddt", "rmsd_cached_lddt", "rmsd_fixed_lddt", "oracle_lddt", "mean_lddt"]
    k = d.dropna(subset=[c for c in cols if c in d])
    print(f"\n三臂都有结果的靶点 n={len(k)}")
    for c in cols:
        if c in k:
            print(f"  {c:20s} 平均 Top-1 lDDT-PLI {k[c].mean():.4f}")
    ARMS = ["sucos", "rmsd_fixed", "rmsd_cached"]
    for suffix, title in [("best5_lddt", "best-of-5（共识分前五里真值最高的）"),
                          ("spearman", "池内 Spearman(共识分, 真实 lDDT-PLI)")]:
        cs = [f"{a}_{suffix}" for a in ARMS if f"{a}_{suffix}" in d]
        if not cs:
            continue
        kk = d.dropna(subset=cs)
        print(f"\n{title}  n={len(kk)}")
        for c in cs:
            print(f"  {c:28s} 均值 {kk[c].mean():+.4f}   中位 {kk[c].median():+.4f}")
        for a, b in [(cs[0], cs[1]), (cs[1], cs[2])] if len(cs) == 3 else []:
            diff = kk[a] - kk[b]
            w = stats.wilcoxon(kk[a], kk[b]) if (diff != 0).any() else None
            print(f"  {a} − {b}: 均值差 {diff.mean():+.4f}  中位差 {diff.median():+.4f}  "
                  f"更好 {(diff > 1e-9).sum()} / 更差 {(diff < -1e-9).sum()} / "
                  f"平 {(diff.abs() <= 1e-9).sum()}"
                  + (f"  Wilcoxon p={w.pvalue:.4g}" if w else ""))

    for a, b in [("sucos_lddt", "rmsd_cached_lddt"), ("sucos_lddt", "rmsd_fixed_lddt"),
                 ("rmsd_fixed_lddt", "rmsd_cached_lddt")]:
        if a in k and b in k:
            diff = k[a] - k[b]
            w = stats.wilcoxon(k[a], k[b]) if (diff != 0).any() else None
            nz = diff[diff.abs() > 1e-9]
            med_nz = f"{nz.median():+.4f}" if len(nz) else "n/a"
            print(f"  {a} − {b}: 均值差 {diff.mean():+.4f}  全靶点中位差 {diff.median():+.4f}  "
                  f"有差异靶点中位差 {med_nz}")
            print(f"       更好 {(diff > 1e-9).sum()} / 更差 {(diff < -1e-9).sum()} / "
                  f"平 {(diff.abs() <= 1e-9).sum()}  (n={len(k)})"
                  + (f"  Wilcoxon p={w.pvalue:.4g}" if w else ""))


if __name__ == "__main__":
    main()
