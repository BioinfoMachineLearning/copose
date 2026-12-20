"""Score the poses Runs N' Poses never published a reference score for.

Their prediction tables cover 92% of poses: for 24,869 of 302,871 there is simply no row,
so the pose has no lDDT-PLI or BiSyRMSD. CORE Score handled this by dropping any ensemble
with incomplete labels, which costs a third of the cross-method pools. We don't have to:
the release ships ground_truth/<system>/{receptor.cif, ligand_files/<instance>.sdf} for
all 2,600 systems, so the missing scores can be computed with the same OpenStructure call
that produced the published ones.

Which reference ligand belongs to a pose is read off the published rows for the same
system (model_ligand_chain_lddt_pli -> ligand_instance_chain); poses are interchangeable
within a system, so one mapping serves the whole pool.

Output: /bml/Lyuwei/runs_n_poses/filled/<method>.csv with columns
method, system, pose, rmsd, lddt_pli, lddt_lp, bb_rmsd. Resumable per method.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_fill_labels.py --workers 28
"""
import argparse
import concurrent.futures
import glob
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rnp_core_score import AA3, PRED_CSV, RNP, cif_dir  # noqa: E402

GT = os.path.join(RNP, "extract/ground_truth/ground_truth")
FILLED = os.path.join(RNP, "filled")
OST_IMAGE = "registry.scicore.unibas.ch/schwede/openstructure:latest"
# one OST call handles one ligand against one receptor; the cap is there so 28 of them
# cannot take the host down, not because any single call needs this much
OST_LIMITS = ["--memory=12g", "--memory-swap=12g", "--cpus=2.0"]


def _is_lig_chain(ch, model_chain):
    """Does this gemmi chain hold the scored ligand? See rnp_core_score.pick_lig_chain."""
    if model_chain.startswith("resname:"):
        return any(r.name == model_chain.split(":", 1)[1] for r in ch)
    return ch.name == model_chain or ch.name.startswith(model_chain)


def published(method):
    """{(system, pose)} already scored, plus {system: (model_chain, instance_chain, smiles)}."""
    man = os.path.join(cif_dir(method), "ligand_manifest.csv")
    if os.path.exists(man):
        # our own run: nothing is published for it, so every pose needs scoring and the
        # scored ligand comes from the manifest (rnp_protenix_v1_link.py)
        t = pd.read_csv(man)
        t = t[t.status == "ok"]
        return set(), {r.system: (r.lig_chain, r.inst_chain,
                                  r.smiles if isinstance(r.smiles, str) else None)
                       for r in t.itertuples()}
    p = os.path.join(PRED_CSV, f"{method}.csv")
    cols = pd.read_csv(p, nrows=0).columns
    use = ["target", "ligand_is_proper", "seed", "sample", "model_ligand_chain_lddt_pli",
           "ligand_instance_chain", "model_ligand_smiles"]
    d = pd.read_csv(p, usecols=[c for c in use if c in cols], low_memory=False)
    d["ligand_is_proper"] = d.ligand_is_proper.astype(str).str.lower().eq("true")
    d = d[d.ligand_is_proper]
    keep = d.groupby("target").model_ligand_chain_lddt_pli.transform(
        lambda s: s == s.value_counts().index[0])
    d = d[keep]
    have = set(zip(d.target, "seed-" + d.seed.astype(str) + "_sample-" + d["sample"].astype(str)))
    chain = {}
    for t, g in d.groupby("target"):
        r = g.iloc[0]
        chain[t] = (r.model_ligand_chain_lddt_pli, r.ligand_instance_chain,
                    r.model_ligand_smiles if isinstance(r.model_ligand_smiles, str) else None)
    return have, chain


def fill_system(job):
    """Score every unpublished pose of one (method, system). Returns list of dicts."""
    import gemmi
    from rdkit import Chem
    from rdkit.Chem import AllChem

    method, system, poses, model_chain, inst_chain, smiles = job
    ref_rec = os.path.join(GT, system, "receptor.cif")
    ref_lig = os.path.join(GT, system, "ligand_files", f"{inst_chain}.sdf")
    if not (os.path.exists(ref_rec) and os.path.exists(ref_lig)):
        return [dict(method=method, system=system, pose=p, rmsd=np.nan, lddt_pli=np.nan,
                     note="no reference") for p in poses]
    # Prefer the reference SDF as the bond-order template: it carries the correct chemistry
    # for this exact ligand, so the model and reference graphs are isomorphic by
    # construction. OST refuses to score a pair whose chemical graphs differ, which is what
    # the published-SMILES template was tripping over.
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    tmpl = None
    try:
        tmpl = Chem.MolFromMolFile(ref_lig, sanitize=True, removeHs=True)
    except Exception:
        tmpl = None
    if tmpl is None and smiles:
        tmpl = Chem.MolFromSmiles(smiles)
    out = []
    with tempfile.TemporaryDirectory(dir="/bml/Lyuwei/runs_n_poses") as tmp:
        # reference: receptor.cif -> PDB (OST takes either, PDB keeps the call identical
        # to the one we already validated against the published scores)
        try:
            st = gemmi.read_structure(ref_rec)
            st.setup_entities()
            # ground-truth chains are named "1.A"/"1.J", which PDB's one-column chain id
            # cannot hold; rename in order. OST derives its own chain mapping anyway.
            for k, ch in enumerate(st[0]):
                ch.name = alphabet[k] if k < len(alphabet) else "Z"
            with open(os.path.join(tmp, "ref.pdb"), "w") as fh:
                fh.write(st.make_pdb_string())
        except Exception:
            return [dict(method=method, system=system, pose=p, rmsd=np.nan, lddt_pli=np.nan,
                         note="ref unreadable") for p in poses]
        import shutil
        shutil.copy(ref_lig, os.path.join(tmp, "ref.sdf"))

        for pose in poses:
            cif = os.path.join(cif_dir(method), system, f"{pose}.cif")
            if not os.path.exists(cif):
                out.append(dict(method=method, system=system, pose=pose,
                                rmsd=np.nan, lddt_pli=np.nan, note="no cif"))
                continue
            try:
                m = gemmi.read_structure(cif)
                m.setup_entities()
                m.remove_hydrogens()
                prot = gemmi.Structure()
                prot.add_model(gemmi.Model("1"))
                lig = None
                k = 0
                for ch in m[0]:
                    if any(r.name in AA3 for r in ch):
                        c = ch.clone()
                        # one letter per chain, in order. Naming every chain "A" collapses
                        # a multi-chain receptor into one chain with duplicate residue
                        # numbers, and OST then cannot map it onto the reference.
                        c.name = alphabet[k] if k < len(alphabet) else "Z"
                        k += 1
                        prot[0].add_chain(c)
                    elif _is_lig_chain(ch, model_chain):
                        lig = ch
                if lig is None or not len(prot[0]):
                    out.append(dict(method=method, system=system, pose=pose, rmsd=np.nan,
                                    lddt_pli=np.nan, note="chain not found"))
                    continue
                prot.setup_entities()
                with open(os.path.join(tmp, "m.pdb"), "w") as fh:
                    fh.write(prot.make_pdb_string())
                sel = gemmi.Structure()
                sel.add_model(gemmi.Model("1"))
                c = lig.clone()
                c.name = "X"
                if model_chain.startswith("resname:"):
                    want = model_chain.split(":", 1)[1]
                    only = gemmi.Chain("X")      # drop anything sharing the chain
                    for r in c:
                        if r.name == want:
                            only.add_residue(r)
                    c = only
                sel[0].add_chain(c)
                sel.setup_entities()
                mol = Chem.MolFromPDBBlock(sel.make_pdb_string(), removeHs=True, sanitize=False)
                if mol is None:
                    out.append(dict(method=method, system=system, pose=pose, rmsd=np.nan,
                                    lddt_pli=np.nan, note="ligand unparsed"))
                    continue
                if tmpl is not None:
                    try:
                        mol = AllChem.AssignBondOrdersFromTemplate(tmpl, mol)
                        Chem.SanitizeMol(mol)
                    except Exception:
                        pass
                w = Chem.SDWriter(os.path.join(tmp, "m.sdf"))
                w.write(mol)
                w.close()
                js = os.path.join(tmp, "o.json")
                if os.path.exists(js):
                    os.remove(js)
                pr = subprocess.run(
                    ["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
                     *OST_LIMITS,
                     "-v", f"{tmp}:/w", OST_IMAGE, "compare-ligand-structures",
                     "-m", "/w/m.pdb", "-ml", "/w/m.sdf",
                     "-r", "/w/ref.pdb", "-rl", "/w/ref.sdf",
                     "-o", "/w/o.json", "--lddt-pli", "--rmsd",
                     "--substructure-match"],
                    capture_output=True, text=True, timeout=300)
                rec = dict(method=method, system=system, pose=pose,
                           rmsd=np.nan, lddt_pli=np.nan,
                           note="ost failed: " + (pr.stderr or "")[-120:].replace("\n", " "))
                if os.path.exists(js):
                    d = json.load(open(js))
                    r = [s for s in d.get("rmsd", {}).get("assigned_scores", [])]
                    l = [s for s in d.get("lddt_pli", {}).get("assigned_scores", [])]
                    detail = ""
                    if not r:
                        ur = d.get("rmsd", {}).get("unassigned_model_ligands") or {}
                        detail = "; ".join(f"{k}:{v}" for k, v in list(ur.items())[:2])[:120]
                    rec.update(rmsd=float(r[0]["score"]) if r else np.nan,
                               lddt_pli=float(l[0]["score"]) if l else np.nan,
                               lddt_lp=float(r[0].get("lddt_lp")) if r else np.nan,
                               bb_rmsd=float(r[0].get("bb_rmsd")) if r else np.nan,
                               note="ok" if r else f'{d.get("status","?")} {detail}')
                out.append(rec)
            except Exception as e:
                out.append(dict(method=method, system=system, pose=pose, rmsd=np.nan,
                                lddt_pli=np.nan, note=f"error {type(e).__name__}"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+",
                    default=["af3", "protenix", "boltz", "boltz1x", "chai", "boltz2"])
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--procs", action="store_true",
                    help="run the workers as processes, not threads. Each pose spends about "
                         "as long in gemmi/RDKit (holding the GIL) as it does waiting on the "
                         "OST container, so with threads the throughput flattens out around "
                         "12-19 concurrent containers however high --workers goes. Processes "
                         "keep all of them busy; measured ~3x on protenix_v1.")
    ap.add_argument("--shard", help="i/N: take every Nth system, write <method>.shard-i-of-N.csv, "
                                    "for splitting a run over several invocations. Concatenate "
                                    "the shards into <method>.csv when they finish.")
    args = ap.parse_args()
    os.makedirs(FILLED, exist_ok=True)
    shard = None
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        shard = (i, n)

    for m in args.methods:
        out = os.path.join(FILLED, f"{m}.csv")
        done = set()
        if os.path.exists(out):
            t = pd.read_csv(out)
            done = set(zip(t.system, t.pose))
        # pick up what any earlier sharded run already holds, so switching between
        # sharded and unsharded invocations rescores nothing
        for f in sorted(glob.glob(os.path.join(FILLED, f"{m}.shard-*.csv"))):
            try:
                t = pd.read_csv(f)
            except Exception:
                continue          # a sibling shard mid-append; the slicing keeps us apart
            done |= set(zip(t.system, t.pose))
        if shard:
            out = os.path.join(FILLED, f"{m}.shard-{shard[0]}-of-{shard[1]}.csv")
        have, chain = published(m)
        jobs = []
        for sysdir in sorted(glob.glob(os.path.join(cif_dir(m), "*"))):
            system = os.path.basename(sysdir)
            if system not in chain:
                continue
            need = []
            for cif in sorted(glob.glob(os.path.join(sysdir, "seed-*_sample-*.cif"))):
                pose = os.path.basename(cif)[:-4]
                if (system, pose) in have or (system, pose) in done:
                    continue
                need.append(pose)
            if need:
                mc, ic, smi = chain[system]
                jobs.append((m, system, need, mc, ic, smi))
        if shard:
            jobs = jobs[shard[0]::shard[1]]
        if args.limit:
            jobs = jobs[:args.limit]
        n_poses = sum(len(j[2]) for j in jobs)
        print(f"[{m}] {len(jobs)} systems, {n_poses} unpublished poses to score "
              f"({len(done)} already filled)", flush=True)
        if not jobs:
            continue
        buf, k = [], 0
        header = not os.path.exists(out)
        pool = (concurrent.futures.ProcessPoolExecutor if args.procs
                else concurrent.futures.ThreadPoolExecutor)
        with pool(args.workers) as ex:
            for rows in ex.map(fill_system, jobs):
                buf.extend(rows)
                k += 1
                if len(buf) >= 500 or k == len(jobs):
                    pd.DataFrame(buf).to_csv(out, mode="a", header=header, index=False)
                    header = False
                    buf = []
                if k % 100 == 0 or k == len(jobs):
                    print(f"  [{m}] {k}/{len(jobs)} systems", flush=True)
        t = pd.read_csv(out)
        ok = t.note.eq("ok").sum() if "note" in t else t.rmsd.notna().sum()
        print(f"[{m}] {len(t)} poses filled, {ok} with a score "
              f"({ok/max(len(t),1)*100:.1f}%)", flush=True)
        if "note" in t:
            print("   " + t.note.value_counts().to_string().replace("\n", "\n   "), flush=True)


if __name__ == "__main__":
    main()
