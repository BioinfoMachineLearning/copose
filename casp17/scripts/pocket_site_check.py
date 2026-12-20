"""Site-level check when the released structure holds a DIFFERENT ligand than the target.

T2455: CASP links PDB 9YV2, but 9YV2 contains A1CZA (OICR-40151, 40 HA), not the
T2455 bromoindole (22 HA), so lDDT-PLI / RMSD cannot be computed. This script only
asks whether each prediction puts its ligand in the A1CZA pocket:
  - receptor superposed on each reference chain (gemmi, sequence-aligned CA)
  - pocket = reference residues with any heavy atom within 4.5 A of the ligand
  - jaccard  = |pocket(pred) & pocket(A1CZA)| / |pocket(pred) | pocket(A1CZA)|
  - overlap  = fraction of predicted ligand atoms within 2.0 A of an A1CZA atom
  - cen_dist = distance between the two ligand centroids
Best reference chain per model is kept. Right pocket does not mean right pose.

Usage:
  python casp17/scripts/pocket_site_check.py --target T2455 --pdb 9yv2 --ligand A1CZA
"""
import argparse
import glob
import os
import re
import sys

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_T_all_groups import FILE_RE, split_lg  # noqa: E402
from eval_T_answers import ROOT  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def ref_sites(cif, ccd):
    st = gemmi.read_structure(cif)
    st.setup_entities()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    sites = []
    for ch in st[0]:
        for res in ch:
            if res.name == ccd:
                xyz = np.array([a.pos.tolist() for a in res])
                sites.append((ch.name, ch.get_polymer(), xyz))
    return st, sites


def pocket(polymer, lig_xyz, cut=4.5):
    out = set()
    for res in polymer:
        r = np.array([a.pos.tolist() for a in res])
        if np.min(np.linalg.norm(r[:, None] - lig_xyz[None], axis=-1)) <= cut:
            out.add(res.seqid.num)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="T2455")
    ap.add_argument("--pdb", default="9yv2")
    ap.add_argument("--ligand", default="A1CZA")
    ap.add_argument("--raw-dir", default=os.path.join(ROOT, "tests/casp17_T_answers/others_raw"))
    ap.add_argument("--work-dir", default=os.path.join(ROOT, "tests/casp17_T_answers/work_groups"))
    args = ap.parse_args()

    _, sites = ref_sites(os.path.join(ROOT, "tests/casp17_T_answers/ref_raw", f"{args.pdb}.cif"), args.ligand)
    ref_pockets = [pocket(poly, xyz) for _, poly, xyz in sites]
    split_dir = os.path.join(args.work_dir, args.target, "split")
    os.makedirs(split_dir, exist_ok=True)
    rows = []
    for path in sorted(glob.glob(os.path.join(args.raw_dir, args.target, args.target, f"{args.target}LG*_*"))):
        m = FILE_RE.match(os.path.basename(path))
        if not m:
            continue
        pdb, sdf = split_lg(path, split_dir)
        if pdb is None:
            continue
        mdl = gemmi.read_structure(pdb)
        mdl.setup_entities()
        mpoly = max((ch.get_polymer() for ch in mdl[0]), key=len)
        mol = Chem.MolFromMolFile(sdf, sanitize=False)
        lig = np.array([p for p, a in zip(mol.GetConformer().GetPositions(), mol.GetAtoms()) if a.GetAtomicNum() > 1])
        best = None
        for (chain, rpoly, rxyz), rpocket in zip(sites, ref_pockets):
            sup = gemmi.calculate_superposition(rpoly, mpoly, gemmi.PolymerType.PeptideL, gemmi.SupSelect.CaP)
            lig_ref = np.array([sup.transform.apply(gemmi.Position(*p)).tolist() for p in lig])
            ppk = pocket(rpoly, lig_ref)
            d = np.linalg.norm(lig_ref[:, None] - rxyz[None], axis=-1)
            row = dict(target=args.target, group=m["group"], model=int(m["model"]), ref_chain=chain,
                       ca_rmsd=sup.rmsd, jaccard=len(ppk & rpocket) / max(1, len(ppk | rpocket)),
                       overlap=float((d.min(1) <= 2.0).mean()),
                       cen_dist=float(np.linalg.norm(lig_ref.mean(0) - rxyz.mean(0))))
            if best is None or row["jaccard"] > best["jaccard"]:
                best = row
        rows.append(best)
    df = pd.DataFrame(rows)
    out = os.path.join(args.work_dir, f"{args.target}_site_vs_{args.pdb}.csv")
    df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df)} models from {df.group.nunique()} groups; "
          f"reference pocket sizes {[len(p) for p in ref_pockets]}")


if __name__ == "__main__":
    main()
