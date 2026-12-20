"""Runs N' Poses: run PoseBusters on every pose, which the released data does not cover.

The published posebusters_results/ tables hold one row per system (2,709 rows for 2,409
af3 systems), i.e. the validity of a single selected pose. CORE Score's protocol needs it
for all 25: success additionally requires PB-validity, the top-1 is the highest-ipTM
*valid* pose, and ensembles with no valid pose are dropped (6.2% of theirs). Without
per-pose validity our reproduction of their AUC is measured on a harder label set, so the
absolute numbers do not line up with theirs even though the relative comparison holds.

Running it ourselves also gives the only public-benchmark handle on the early-stop
restrained relaxation step: how many of the poses CORE discards as unfixable we can repair.

Output: one CSV per method under /bml/Lyuwei/runs_n_poses/pb/<method>.csv, resumable.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_posebusters.py --workers 32
"""
import argparse
import glob
import os
import sys
import tempfile

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rnp_core_score import AA3, RNP, build_jobs, cif_dir  # noqa: E402

PB_OUT = os.path.join(RNP, "pb")


def _is_lig_chain(ch, lig_chain):
    """Does this gemmi chain hold the scored ligand? See rnp_core_score.pick_lig_chain."""
    if lig_chain.startswith("resname:"):
        return any(r.name == lig_chain.split(":", 1)[1] for r in ch)
    return ch.name == lig_chain or ch.name.startswith(lig_chain)


def pb_one(job):
    """job = (method, system, lig_chain, smiles) -> list of {pose, pb_valid} for that pool."""
    import gemmi
    from rdkit import Chem
    from casp17_ligand.models.ensemble_generation import run_posebusters

    method, system, lig_chain, smiles = job
    cifs = sorted(glob.glob(os.path.join(cif_dir(method), system, "seed-*_sample-*.cif")))
    if not cifs:
        return []
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for cif in cifs:
            pose = os.path.basename(cif)[:-4]
            try:
                st = gemmi.read_structure(cif)
                st.setup_entities()
                st.remove_hydrogens()
                prot = gemmi.Structure()
                prot.add_model(gemmi.Model("1"))
                lig = None
                for ch in st[0]:
                    if any(r.name in AA3 for r in ch):
                        prot[0].add_chain(ch.clone())
                    elif _is_lig_chain(ch, lig_chain):
                        lig = ch
                if lig is None or not len(prot[0]):
                    continue
                prot.setup_entities()
                pdb = os.path.join(tmp, "p.pdb")
                with open(pdb, "w") as fh:
                    fh.write(prot.make_pdb_string())
                sel = gemmi.Structure()
                sel.add_model(gemmi.Model("1"))
                c = lig.clone()
                c.name = "X"
                if lig_chain.startswith("resname:"):
                    want = lig_chain.split(":", 1)[1]
                    only = gemmi.Chain("X")      # drop anything sharing the chain
                    for r in c:
                        if r.name == want:
                            only.add_residue(r)
                    c = only
                sel[0].add_chain(c)
                sel.setup_entities()
                mol = Chem.MolFromPDBBlock(sel.make_pdb_string(), removeHs=True, sanitize=False)
                if mol is None:
                    continue
                tmpl = Chem.MolFromSmiles(smiles) if smiles else None
                if tmpl is not None:
                    try:
                        from rdkit.Chem import AllChem
                        fixed = AllChem.AssignBondOrdersFromTemplate(tmpl, mol)
                        Chem.SanitizeMol(fixed)
                        mol = fixed
                    except Exception:
                        pass
                sdf = os.path.join(tmp, "l.sdf")
                w = Chem.SDWriter(sdf)
                w.write(mol)
                w.close()
                rows.append(dict(method=method, system=system, pose=pose,
                                 pb_valid=bool(run_posebusters(pdb, sdf))))
            except Exception:
                rows.append(dict(method=method, system=system, pose=pose, pb_valid=None))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+",
                    default=["af3", "protenix", "boltz", "boltz1x", "chai", "boltz2"])
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    os.makedirs(PB_OUT, exist_ok=True)
    import concurrent.futures

    for m in args.methods:
        out = os.path.join(PB_OUT, f"{m}.csv")
        done = set()
        if os.path.exists(out):
            done = set(pd.read_csv(out).system.unique())
        jobs = [j for j in build_jobs([m]) if j[1] not in done]
        if args.limit:
            jobs = jobs[:args.limit]
        print(f"[{m}] {len(jobs)} pools to run ({len(done)} already done)", flush=True)
        if not jobs:
            continue
        buf, n = [], 0
        header = not os.path.exists(out)
        with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
            for rows in ex.map(pb_one, jobs, chunksize=2):
                buf.extend(rows)
                n += 1
                if len(buf) >= 2000 or n == len(jobs):
                    pd.DataFrame(buf).to_csv(out, mode="a", header=header, index=False)
                    header = False
                    buf = []
                if n % 200 == 0 or n == len(jobs):
                    print(f"  [{m}] {n}/{len(jobs)}", flush=True)
        d = pd.read_csv(out)
        print(f"[{m}] {len(d)} poses, PB-valid {d.pb_valid.mean()*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
