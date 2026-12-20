"""Score every group's released CASP17 LG predictions against the PDB answers.

Same references and OST call as eval_T_answers.py. Predictions come from
https://predictioncenter.org/download_area/CASP17/predictions/ligands/{TARGET}.tar.gz,
extracted to tests/casp17_T_answers/others_raw/{TARGET}/{TARGET}/{TARGET}LG{GGG}_{N}.
Our T-series server group is LG531.

Usage:
  python casp17/scripts/eval_T_all_groups.py --workers 32
"""
import argparse
import concurrent.futures
import glob
import os
import re
import sys

import pandas as pd
from rdkit import Chem
from rdkit.Geometry import Point3D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_T_answers import REFS, ROOT, prep_refs, run_ost  # noqa: E402

FILE_RE = re.compile(r"^(?P<target>T\d+)LG(?P<group>\d+)_(?P<model>\d)$")
BOND_TYPES = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC}


def _needs_rewrite(block):
    """OST's strict MDL reader rejects aromatic (type 4) bonds and off-column atom lines."""
    lines = block.splitlines()
    n_atoms, n_bonds = int(lines[3][:3]), int(lines[3][3:6])
    if any(not 48 <= len(l) <= 69 for l in lines[4:4 + n_atoms]):
        return True
    return any(l.split()[2] == "4" for l in lines[4 + n_atoms:4 + n_atoms + n_bonds])


def _rewrite_block(block):
    """Re-parse a V2000 block by whitespace tokens and write it back kekulized."""
    lines = block.splitlines()
    n_atoms, n_bonds = int(lines[3][:3]), int(lines[3][3:6])
    mol = Chem.RWMol()
    coords = []
    for l in lines[4:4 + n_atoms]:
        x, y, z, elem = l.split()[:4]
        mol.AddAtom(Chem.Atom(elem))
        coords.append(Point3D(float(x), float(y), float(z)))
    for l in lines[4 + n_atoms:4 + n_atoms + n_bonds]:
        a, b, t = (int(v) for v in l.split()[:3])
        mol.AddBond(a - 1, b - 1, BOND_TYPES[t])
        if t == 4:
            mol.GetBondBetweenAtoms(a - 1, b - 1).SetIsAromatic(True)
            mol.GetAtomWithIdx(a - 1).SetIsAromatic(True)
            mol.GetAtomWithIdx(b - 1).SetIsAromatic(True)
    for l in lines[4 + n_atoms + n_bonds:]:
        if l.startswith("M  CHG"):
            tok = l.split()[3:]
            for i in range(0, len(tok), 2):
                mol.GetAtomWithIdx(int(tok[i]) - 1).SetFormalCharge(int(tok[i + 1]))
    conf = Chem.Conformer(n_atoms)
    for i, p in enumerate(coords):
        conf.SetAtomPosition(i, p)
    mol.AddConformer(conf)
    mol = mol.GetMol()
    Chem.SanitizeMol(mol)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    return Chem.MolToMolBlock(mol, kekulize=False).rstrip("\n") + "\n$$$$"


def split_lg(path, out_dir):
    """LG prediction -> receptor PDB (ATOM records) + ligand SDF (all mol blocks); None if no ligand."""
    with open(path) as f:
        lines = f.read().splitlines()
    atoms = [l for l in lines if l.startswith("ATOM")]
    blocks = []
    for k, l in enumerate(lines):
        if "V2000" in l or "V3000" in l:
            end = next(j for j in range(k, len(lines)) if lines[j].startswith("M  END"))
            block = "\n".join(lines[k - 3:end + 1])
            if _needs_rewrite(block):
                try:
                    block = _rewrite_block(block)
                    print(f"  rewrote ligand block of {os.path.basename(path)}")
                except Exception as e:  # keep the raw block; OST will report the failure
                    print(f"  could not rewrite {os.path.basename(path)}: {e}")
                    block += "\n$$$$"
            else:
                block += "\n$$$$"
            blocks.append(block)
    if not blocks:
        return None, None
    stem = os.path.basename(path)
    pdb = os.path.join(out_dir, f"{stem}.pdb")
    sdf = os.path.join(out_dir, f"{stem}.sdf")
    with open(pdb, "w") as f:
        f.write("\n".join(atoms) + "\nTER\nEND\n")
    with open(sdf, "w") as f:
        f.write("\n".join(blocks) + "\n")
    return pdb, sdf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=list(REFS))
    ap.add_argument("--raw-dir", default=os.path.join(ROOT, "tests/casp17_T_answers/others_raw"))
    ap.add_argument("--work-dir", default=os.path.join(ROOT, "tests/casp17_T_answers/work_groups"))
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    jobs, meta, missing = [], [], []
    for t in args.targets:
        tdir = os.path.join(args.work_dir, t)
        refs = prep_refs(t, os.path.join(tdir, "ref"))
        split_dir = os.path.join(tdir, "split")
        ost_dir = os.path.join(tdir, "ost")
        os.makedirs(split_dir, exist_ok=True)
        os.makedirs(ost_dir, exist_ok=True)
        for path in sorted(glob.glob(os.path.join(args.raw_dir, t, t, f"{t}LG*_*"))):
            m = FILE_RE.match(os.path.basename(path))
            if not m:
                continue
            pdb, sdf = split_lg(path, split_dir)
            if pdb is None:
                missing.append(dict(target=t, group=m["group"], model=int(m["model"]), reason="no ligand"))
                continue
            for ref_pdb, ref_sdf, tag in refs:
                jobs.append((pdb, sdf, ref_pdb, ref_sdf, os.path.join(ost_dir, f"{os.path.basename(path)}_ref{tag}.json")))
                meta.append(dict(target=t, group=m["group"], model=int(m["model"]), ref=tag))
        print(f"{t}: {len(refs)} refs, {sum(1 for x in meta if x['target'] == t)} jobs")

    with concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(run_ost, jobs))
    rows = [dict(m, lddt_pli=l, rmsd=r, status=s) for m, (l, r, s) in zip(meta, results)]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.work_dir, "scores_groups.csv"), index=False)
    pd.DataFrame(missing).to_csv(os.path.join(args.work_dir, "unscorable.csv"), index=False)
    print(f"jobs {len(df)}, OST failures {df['lddt_pli'].isna().sum()}, files without ligand {len(missing)}")


if __name__ == "__main__":
    main()
