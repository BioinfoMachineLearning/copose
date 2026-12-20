"""Normalise our own Protenix-v1 run into the layout the Runs N' Poses scripts expect.

Our inference writes
    protenix_v1_out/<system>/<system>/seed_<N>/predictions/<system>_sample_<M>.cif
while rnp_core_score.py / rnp_fill_labels.py read
    <cif_dir(method)>/<system>/seed-<N>_sample-<M>.cif
so this builds a symlink tree at protenix_v1_cif/ instead of copying 18k files. Nothing
is written inside extract/, which is read-only downloaded data.

It also writes protenix_v1_cif/ligand_manifest.csv, which answers the one question the
released prediction tables answer for the benchmark's own methods: which chain of the
model holds the ligand that gets scored. Three facts make that resolvable:

  * the scored ligand is named by af3.csv (model_ligand_smiles + ligand_instance_chain);
    using the same reference instance as the published methods is what keeps our labels
    comparable to theirs.
  * our input JSONs list every ligand of the system (rnp_protenix_prep.py passes
    inputs.json["smiles"] through), so the scored one has to be found among them by
    canonical SMILES rather than assumed to be the only or the largest one. On
    7ftr__1__1.A__1.C_1.D_1.E_1.G the scored ligand is ATP (31 heavy atoms) while the
    largest-non-protein heuristic would also have to choose between two Mg ions and a
    23-atom inhibitor.
  * Protenix names ligand residues l01, l02, ... in input order, so entity index -> a
    residue name that survives any chain relabelling. The manifest therefore records
    "resname:l03", not a chain letter.

Only systems with all 25 poses present are linked; Protenix is still running, so rerun
this to pick up newly finished systems (existing links and rows are kept).

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_protenix_v1_link.py
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_protenix_v1_link.py --check-all-poses
"""
import argparse
import glob
import json
import os
import re
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rnp_core_score import PRED_CSV, RNP, cif_dir, label_source  # noqa: E402

RAW = os.path.join(RNP, "protenix_v1_out")
METHOD = "protenix_v1"
N_POSES = 25
POSE_RE = re.compile(r"seed_(\d+)/predictions/.*_sample_(\d+)\.cif$")


def scored_ligand(method):
    """{system: (smiles, instance_chain)} for the ligand the benchmark scores.

    Same mode-of-model_ligand_chain_lddt_pli rule as rnp_fill_labels.published(), so the
    reference ligand we score against is the one the published rows used.
    """
    p = os.path.join(PRED_CSV, f"{label_source(method)}.csv")
    d = pd.read_csv(p, usecols=["target", "ligand_is_proper", "model_ligand_chain_lddt_pli",
                                "model_ligand_smiles", "ligand_instance_chain"],
                    low_memory=False)
    d["ligand_is_proper"] = d.ligand_is_proper.astype(str).str.lower().eq("true")
    d = d[d.ligand_is_proper]
    out = {}
    for t, g in d.groupby("target"):
        top = g.model_ligand_chain_lddt_pli.value_counts()
        if top.empty:
            continue
        r = g[g.model_ligand_chain_lddt_pli == top.index[0]].iloc[0]
        if isinstance(r.model_ligand_smiles, str):
            out[t] = (r.model_ligand_smiles, r.ligand_instance_chain)
    return out


def poses_of(system):
    """{(seed, sample): real cif path} for one system."""
    out = {}
    for p in glob.glob(os.path.join(RAW, system, system, "seed_*/predictions/*_sample_*.cif")):
        m = POSE_RE.search(p)
        if m:
            out[(int(m.group(1)), int(m.group(2)))] = p
    return out


def ligand_entity(smiles, lig_smiles, canon):
    """Index of `smiles` among the system's input ligands, and how many copies there are."""
    want = canon(smiles)
    if want is None:
        return None, 0
    hits = [i for i, s in enumerate(lig_smiles) if canon(s) == want]
    return (hits[0] if hits else None), len(hits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=cif_dir(METHOD))
    ap.add_argument("--check-all-poses", action="store_true",
                    help="verify the ligand residue in every pose, not just the first")
    args = ap.parse_args()

    import functools
    import gemmi
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    @functools.lru_cache(maxsize=None)
    def canon(s):
        try:
            m = Chem.MolFromSmiles(s)
            return Chem.MolToSmiles(m) if m else None
        except Exception:
            return None

    def heavy(s):
        m = Chem.MolFromSmiles(s)
        return m.GetNumHeavyAtoms() if m else None

    inputs = json.load(open(os.path.join(RNP, "inputs.json")))
    scored = scored_ligand(METHOD)
    systems = sorted(d for d in os.listdir(RAW) if os.path.isdir(os.path.join(RAW, d, d)))
    print(f"{len(systems)} system directories under {RAW}")

    os.makedirs(args.out, exist_ok=True)
    rows, counts = [], {}

    def bump(k):
        counts[k] = counts.get(k, 0) + 1

    for system in systems:
        poses = poses_of(system)
        if len(poses) < N_POSES:
            bump("incomplete" if poses else "not started")
            continue
        if system not in scored:
            bump("no scored-ligand row")
            continue
        if system not in inputs:
            bump("not in inputs.json")
            continue
        smiles, inst = scored[system]
        idx, ncopy = ligand_entity(smiles, inputs[system]["smiles"], canon)
        if idx is None:
            bump("ligand not among inputs")
            rows.append(dict(system=system, status="ligand not among inputs",
                             lig_chain="", smiles=smiles, inst_chain=inst))
            continue
        resname = f"l{idx + 1:02d}"

        # link first, so a chain problem still leaves the CIFs reachable for debugging
        d = os.path.join(args.out, system)
        os.makedirs(d, exist_ok=True)
        for (seed, sample), real in sorted(poses.items()):
            link = os.path.join(d, f"seed-{seed}_sample-{sample}.cif")
            if os.path.islink(link) or os.path.exists(link):
                continue
            os.symlink(real, link)

        want_h = heavy(smiles)
        check = sorted(poses.items())
        if not args.check_all_poses:
            check = check[:1]
        got_h, bad = None, None
        for _, real in check:
            st = gemmi.read_structure(real)
            st.setup_entities()
            st.remove_hydrogens()
            hit = [c for c in st[0] if any(r.name == resname for r in c)]
            if not hit:
                bad = "ligand residue missing"
                break
            n = sum(len(r) for r in hit[0] if r.name == resname)
            if got_h is None:
                got_h = n
            elif n != got_h:
                bad = "atom count varies across poses"
                break
        status = bad or ("ok" if got_h == want_h else "atom count mismatch")
        bump(status)
        rows.append(dict(system=system, status=status, lig_chain=f"resname:{resname}",
                         smiles=smiles, inst_chain=inst, entity_index=idx,
                         n_copies=ncopy, heavy_smiles=want_h, heavy_cif=got_h,
                         n_poses=len(poses)))

    out = os.path.join(args.out, "ligand_manifest.csv")
    t = pd.DataFrame(rows)
    t.to_csv(out, index=False)
    print("\n".join(f"  {k:28s} {v}" for k, v in sorted(counts.items())))
    print(f"\nwrote {out}  ({len(t)} rows, {int((t.status == 'ok').sum())} usable)")
    if "n_copies" in t:
        ok = t[t.status == "ok"]
        print(f"systems where the scored chemistry appears more than once: "
              f"{int((ok.n_copies > 1).sum())} of {len(ok)} "
              f"(we score the first copy; which copy the published rows used is "
              f"not recoverable, so these are the ones to filter on if it matters)")
    bad = t[t.status != "ok"]
    if len(bad):
        print("\nnot usable:")
        print(bad[["system", "status", "heavy_smiles", "heavy_cif"]].to_string(index=False))


if __name__ == "__main__":
    main()
