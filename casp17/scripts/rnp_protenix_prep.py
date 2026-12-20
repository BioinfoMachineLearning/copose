"""Build Protenix-v1 inputs for the Runs N' Poses systems, reusing their published MSAs.

Protenix is in the benchmark already, but as the January-2025 release, which scores well
below the current model (IsoDDE's protein-ligand table: Protenix 50.70 vs Protenix-v1
62.79). To put our pipeline on the method set we would actually pick, we run Protenix-v1
ourselves.

Which checkpoint matters: `protenix_base_default_v1.0.0` IS Protenix-v1, trained to a
2021-09-30 cutoff deliberately aligned with AlphaFold3, so every system here (released
2021-10 onwards) is unseen. `protenix_base_20250630_v1.0.0` has seen all of them and must
not be used.

MSAs come from the release's msa_files/<system-lowercase>/<A|B|C...>/{pairing,
non_pairing}.a3m, which is exactly the pairedMsaPath / unpairedMsaPath pair Protenix
wants. The chain directories are lettered in the order the chains appear in inputs.json,
not by chain id, so the mapping is positional. No templates are published, so this run is
template-free; that is a stated difference from the benchmark's AlphaFold3 entry, which
used templates.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_protenix_prep.py --systems-from af3,boltz2
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
RNP = "/bml/Lyuwei/runs_n_poses"
MSA = os.path.join(RNP, "extract/msa_files/msa_files")
OUTDIR = os.path.join(ROOT, "data/test_cases/runs_n_poses/protenix_v1_inputs")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems-from", default="af3,boltz2",
                    help="comma-separated methods; keep systems all of them cover")
    ap.add_argument("--out", default=OUTDIR)
    args = ap.parse_args()

    inputs = json.load(open(os.path.join(RNP, "inputs.json")))
    sets = []
    for m in args.systems_from.split(","):
        sets.append({os.path.basename(p)[:-4]
                     for p in glob.glob(os.path.join(RNP, "sucos_matrix", m, "*.npz"))})
    systems = sorted(set.intersection(*sets)) if sets else sorted(inputs)
    print(f"{len(systems)} systems covered by {args.systems_from}")

    os.makedirs(args.out, exist_ok=True)
    n_ok = n_nomsa = n_skip = 0
    stats = {"chains": 0, "ligands": 0, "chains_with_msa": 0}
    for sysid in systems:
        v = inputs.get(sysid)
        if v is None:
            n_skip += 1
            continue
        chains = list(v["sequences"].items())
        mdir = os.path.join(MSA, sysid.lower())
        seqs, have_msa = [], 0
        for i, (_cid, seq) in enumerate(chains):
            pc = {"sequence": seq, "count": 1}
            d = os.path.join(mdir, LETTERS[i]) if i < len(LETTERS) else None
            if d and os.path.exists(os.path.join(d, "non_pairing.a3m")):
                pc["unpairedMsaPath"] = os.path.join(d, "non_pairing.a3m")
                p = os.path.join(d, "pairing.a3m")
                if os.path.exists(p):
                    pc["pairedMsaPath"] = p
                have_msa += 1
            seqs.append({"proteinChain": pc})
        for smi in v["smiles"]:
            seqs.append({"ligand": {"ligand": smi, "count": 1}})
        if have_msa == 0:
            n_nomsa += 1
        stats["chains"] += len(chains)
        stats["ligands"] += len(v["smiles"])
        stats["chains_with_msa"] += have_msa
        with open(os.path.join(args.out, f"{sysid}.json"), "w") as fh:
            json.dump([{"name": sysid, "sequences": seqs}], fh)
        n_ok += 1

    print(f"wrote {n_ok} inputs to {args.out}")
    print(f"  链 {stats['chains']}，其中带 MSA 的 {stats['chains_with_msa']} "
          f"({stats['chains_with_msa']/max(stats['chains'],1)*100:.1f}%)")
    print(f"  配体 {stats['ligands']}（平均 {stats['ligands']/max(n_ok,1):.1f}/体系）")
    print(f"  完全没有 MSA 的体系 {n_nomsa}，inputs.json 里查不到的 {n_skip}")


if __name__ == "__main__":
    main()
