"""Is our pairwise ligand RMSD equivalent to the one CORE Score used?

CORE Score measures pose agreement with OpenStructure's binding-site superposed,
symmetry-corrected ligand RMSD. We compute it with a pocket-CA Kabsch superposition
followed by RDKit CalcRMS. Our reproduction of their AUC comes out 0.055 lower, and if
the gap is our RMSD being the weaker implementation then the whole "SuCOS beats RMSD"
comparison is unfair -- so measure both on the same pose pairs and compare.

Exports every pose of a few pools as protein PDB + ligand SDF, runs
`ost compare-ligand-structures --rmsd` on each pair, and reports the correlation and the
signed difference against our own value on identical pairs.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_rmsd_crosscheck.py --pools 6 --workers 24
"""
import argparse
import concurrent.futures
import glob
import itertools
import json
import os
import pickle
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rnp_core_score import AA3, CACHE, OUT, PRED_CIF, pair_rmsd  # noqa: E402

OST_IMAGE = "registry.scicore.unibas.ch/schwede/openstructure:latest"


def export_pool(method, system, lig_chain, smiles, outdir):
    """Write protein PDB + ligand SDF for every pose. Returns {pose: (pdb, sdf)}."""
    import gemmi
    from rdkit import Chem
    from rdkit.Chem import AllChem

    os.makedirs(outdir, exist_ok=True)
    tmpl = Chem.MolFromSmiles(smiles) if smiles else None
    files = {}
    for cif in sorted(glob.glob(os.path.join(PRED_CIF, method, system, "seed-*_sample-*.cif"))):
        pose = os.path.basename(cif)[:-4]
        try:
            st = gemmi.read_structure(cif)
            st.setup_entities()
            st.remove_hydrogens()
            prot = gemmi.Structure()
            prot.add_model(gemmi.Model("1"))
            lig = None
            alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
            k = 0
            for ch in st[0]:
                if any(r.name in AA3 for r in ch):
                    c = ch.clone()
                    c.name = alphabet[k] if k < len(alphabet) else "Z"
                    k += 1
                    prot[0].add_chain(c)
                elif ch.name == lig_chain or ch.name.startswith(lig_chain):
                    lig = ch
            if lig is None or not len(prot[0]):
                continue
            prot.setup_entities()
            pdb = os.path.join(outdir, f"{pose}.pdb")
            with open(pdb, "w") as fh:
                fh.write(prot.make_pdb_string())
            sel = gemmi.Structure()
            sel.add_model(gemmi.Model("1"))
            c = lig.clone()
            c.name = "X"
            sel[0].add_chain(c)
            sel.setup_entities()
            mol = Chem.MolFromPDBBlock(sel.make_pdb_string(), removeHs=True, sanitize=False)
            if mol is None:
                continue
            if tmpl is not None:
                try:
                    mol = AllChem.AssignBondOrdersFromTemplate(tmpl, mol)
                    Chem.SanitizeMol(mol)
                except Exception:
                    pass
            sdf = os.path.join(outdir, f"{pose}.sdf")
            w = Chem.SDWriter(sdf)
            w.write(mol)
            w.close()
            files[pose] = (pdb, sdf)
        except Exception:
            continue
    return files


def ost_rmsd(job):
    """One OST call: pose j as model, pose i as reference. Returns (i, j, rmsd or None)."""
    i, j, pi, pj, work = job
    out = os.path.join(work, f"{i}__{j}.json")
    if not os.path.exists(out):
        cmd = ["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
               "-v", f"{work}:/w", OST_IMAGE, "compare-ligand-structures",
               "-m", f"/w/{os.path.basename(pj[0])}", "-ml", f"/w/{os.path.basename(pj[1])}",
               "-r", f"/w/{os.path.basename(pi[0])}", "-rl", f"/w/{os.path.basename(pi[1])}",
               "-o", f"/w/{os.path.basename(out)}", "--rmsd"]
        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except Exception:
            return i, j, None
    if not os.path.exists(out):
        return i, j, None
    try:
        js = json.load(open(out))
        sc = [s["score"] for s in js.get("rmsd", {}).get("assigned_scores", [])]
        return i, j, (float(sc[0]) if sc else None)
    except Exception:
        return i, j, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="af3")
    ap.add_argument("--pools", type=int, default=6)
    ap.add_argument("--multichain", action="store_true",
                    help="only systems whose receptor has more than one chain; the earlier "
                         "run sampled single-chain pools only and so never exercised the "
                         "chain-renaming path that was broken")
    ap.add_argument("--max-pairs", type=int, default=120, help="pairs sampled per pool")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--work-dir", default="/bml/Lyuwei/runs_n_poses/rmsd_crosscheck")
    args = ap.parse_args()

    from rnp_core_score import build_jobs
    jobs = build_jobs([args.method])
    cached = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(CACHE, args.method, "*.pkl"))}
    jobs = [j for j in jobs if j[1] in cached]
    if args.multichain:
        jobs = [j for j in jobs if "_" in j[1].split("__")[2]]
    jobs = jobs[:args.pools]
    print(f"{len(jobs)} pools from {args.method}")

    rows = []
    rng = np.random.default_rng(0)
    for method, system, lig_chain, smiles in jobs:
        work = os.path.join(args.work_dir, system)
        files = export_pool(method, system, lig_chain, smiles, work)
        with open(os.path.join(CACHE, method, f"{system}.pkl"), "rb") as fh:
            cache = pickle.load(fh)
        poses = sorted(set(files) & set(cache["poses"]))
        pairs = list(itertools.combinations(poses, 2))
        if len(pairs) > args.max_pairs:
            idx = rng.choice(len(pairs), args.max_pairs, replace=False)
            pairs = [pairs[k] for k in idx]
        ost_jobs = [(i, j, files[i], files[j], work) for i, j in pairs]
        with concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
            res = list(ex.map(ost_rmsd, ost_jobs))
        for i, j, r_ost in res:
            r_ours = pair_rmsd(cache["poses"][i], cache["poses"][j])
            rows.append(dict(system=system, i=i, j=j, ost=r_ost, ours=r_ours))
        got = sum(1 for _, _, r in res if r is not None)
        print(f"  {system}: {got}/{len(pairs)} pairs scored by OST", flush=True)

    d = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    d.to_csv(os.path.join(OUT, "rmsd_crosscheck.csv"), index=False)
    ok = d.dropna(subset=["ost", "ours"])
    print(f"\n{len(ok)}/{len(d)} pairs with both values")
    if len(ok) > 10:
        print(f"Pearson  {ok.ost.corr(ok.ours):.4f}")
        print(f"Spearman {ok.ost.corr(ok.ours, method='spearman'):.4f}")
        diff = ok.ours - ok.ost
        print(f"ours - OST: mean {diff.mean():+.4f} A, median {diff.median():+.4f}, "
              f"sd {diff.std():.4f}, |diff|>0.5 A on {(diff.abs() > 0.5).mean()*100:.1f}%")
        for lo, hi in [(0, 2), (2, 5), (5, 100)]:
            s = ok[(ok.ost >= lo) & (ok.ost < hi)]
            if len(s) > 5:
                print(f"  OST in [{lo},{hi}) A: n={len(s):4d}  ours-OST mean {(s.ours-s.ost).mean():+.3f}")
        # agreement on the only thing CORE uses the distance for: is it within T = 2 A
        a = ok.ost < 2.0
        b = ok.ours < 2.0
        print(f"\nagreement on 'within T=2 A': {(a == b).mean()*100:.1f}%  "
              f"(OST says yes {a.mean()*100:.1f}%, ours {b.mean()*100:.1f}%)")
    print(f"wrote {OUT}/rmsd_crosscheck.csv")


if __name__ == "__main__":
    main()
