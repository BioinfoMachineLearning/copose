"""Extract pocket pLDDT per pose, the pre-filter metric CASP16 selected.

The Runs N' Poses runs so far pre-filtered on pair_iptm because that column ships with
the prediction tables. But experiments.md §6 settled this on CASP16: pocket_plddt_4.5 +
Top-10 beat every other metric (RMSD ranking 0.8228 vs 0.8052 for no filter, SuCOS
0.8248 vs 0.8140), and pair_iptm was among the weaker ones. To pre-filter the way the
submission actually did, we need the metric it used.

pocket_plddt_4.5 = mean B_iso over the ligand's atoms plus every protein atom within
4.5 A of any ligand atom. B_iso is pLDDT in all six methods' CIFs (ranges 19-99). Note
the granularity differs -- Protenix writes one value per residue, Chai-1 one per atom --
which is fine because the pre-filter only ever ranks within a method.

Output: /bml/Lyuwei/runs_n_poses/pocket_plddt/<method>.csv  (method, system, pose,
pocket_plddt_4.5, pocket_plddt_6, ligand_plddt). Resumable per method.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_pocket_plddt.py --methods af3 boltz2 --workers 30
"""
import argparse
import concurrent.futures
import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rnp_core_score import AA3, PRED_CIF, RNP, build_jobs  # noqa: E402

OUTDIR = os.path.join(RNP, "pocket_plddt")
RADII = (4.5, 6.0)


def one_system(job):
    import gemmi
    from scipy.spatial import cKDTree

    method, system, lig_chain, _smiles = job
    rows = []
    for cif in sorted(glob.glob(os.path.join(PRED_CIF, method, system, "seed-*_sample-*.cif"))):
        pose = os.path.basename(cif)[:-4]
        try:
            st = gemmi.read_structure(cif)
            st.setup_entities()
            st.remove_hydrogens()
            lig_xyz, lig_b, pro_xyz, pro_b = [], [], [], []
            for ch in st[0]:
                is_prot = any(r.name in AA3 for r in ch)
                is_lig = (ch.name == lig_chain or ch.name.startswith(lig_chain)) and not is_prot
                for r in ch:
                    for a in r:
                        if is_prot:
                            pro_xyz.append([a.pos.x, a.pos.y, a.pos.z])
                            pro_b.append(a.b_iso)
                        elif is_lig:
                            lig_xyz.append([a.pos.x, a.pos.y, a.pos.z])
                            lig_b.append(a.b_iso)
            if not lig_xyz:
                continue
            lig_xyz = np.asarray(lig_xyz)
            lig_b = np.asarray(lig_b)
            rec = dict(method=method, system=system, pose=pose,
                       ligand_plddt=float(lig_b.mean()))
            if pro_xyz:
                tree = cKDTree(np.asarray(pro_xyz))
                pb = np.asarray(pro_b)
                for rad in RADII:
                    hits = tree.query_ball_point(lig_xyz, rad)
                    near = sorted({i for sub in hits for i in sub})
                    vals = np.concatenate([lig_b, pb[near]]) if near else lig_b
                    rec[f"pocket_plddt_{rad}"] = float(vals.mean())
            rows.append(rec)
        except Exception:
            continue
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["af3", "boltz2"])
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--systems-from", default="af3,boltz2",
                    help="restrict to systems all these methods cover")
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)

    keep = None
    if args.systems_from:
        sets = [{os.path.basename(p)[:-4]
                 for p in glob.glob(os.path.join(RNP, "sucos_matrix", m, "*.npz"))}
                for m in args.systems_from.split(",")]
        keep = set.intersection(*sets) if sets else None

    for m in args.methods:
        out = os.path.join(OUTDIR, f"{m}.csv")
        done = set()
        if os.path.exists(out):
            done = set(pd.read_csv(out).system.unique())
        jobs = [j for j in build_jobs([m])
                if (keep is None or j[1] in keep) and j[1] not in done]
        if args.limit:
            jobs = jobs[:args.limit]
        print(f"[{m}] {len(jobs)} systems ({len(done)} done)", flush=True)
        if not jobs:
            continue
        buf, k = [], 0
        header = not os.path.exists(out)
        with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
            for rows in ex.map(one_system, jobs, chunksize=2):
                buf.extend(rows)
                k += 1
                if len(buf) >= 2000 or k == len(jobs):
                    pd.DataFrame(buf).to_csv(out, mode="a", header=header, index=False)
                    header = False
                    buf = []
                if k % 100 == 0 or k == len(jobs):
                    print(f"  [{m}] {k}/{len(jobs)}", flush=True)
        t = pd.read_csv(out)
        print(f"[{m}] {len(t)} poses, pocket_plddt_4.5 均值 "
              f"{t['pocket_plddt_4.5'].mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
