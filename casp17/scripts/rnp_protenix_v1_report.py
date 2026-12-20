"""Protenix-v1 on Runs N' Poses, on its own: how good is its self-ranked top-1.

Two things this produces:

  confidence.csv  -- per-pose ranking_score / ipTM / pLDDT, read from Protenix's
                     *_summary_confidence_sample_*.json. The released tables carry these
                     for the benchmark's own methods; for our run nothing else has them,
                     and a consensus pool still needs a confidence baseline to beat.
  a summary       -- top-1 success (highest confidence pose) and oracle success (any of
                     the 25) under Runs N' Poses' criterion, RMSD < 2 A and lDDT-PLI > 0.8,
                     next to the published methods restricted to the same systems.

The published 415-system figures (AF3 61.7 / 70.6, their Protenix 60.3 / 74.3, Boltz-2
56.6 / 66.7) are on their system set, not ours, so the comparison worth reading is the
same-systems one this prints, not those numbers.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_protenix_v1_report.py
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rnp_core_score import (PRED_CSV, RNP, cif_dir,  # noqa: E402
                            single_copy_systems)

RAW = os.path.join(RNP, "protenix_v1_out")
METHOD = "protenix_v1"
CONF_RE = re.compile(r"seed_(\d+)/predictions/.*_summary_confidence_sample_(\d+)\.json$")


def confidence_table(systems, lig_index=None):
    """One row per pose. `pair_iptm` reconstructs what the released tables call
    prot_lig_chain_iptm_average: the mean of chain_pair_iptm between every protein chain
    and the chain holding the scored ligand. Protenix orders the chains of
    chain_pair_iptm as the input JSON orders entities (protein chains first, then each
    ligand), so the scored ligand sits at n_protein + entity_index -- verified on
    7ftr__1__1.A__1.C_1.D_1.E_1.G, whose 5x5 matrix is one protein and four ligands.
    Without this column the pre-filter would rank our poses arbitrarily while ranking
    AF3's and Boltz-2's by confidence.
    """
    rows = []
    for s in systems:
        for p in glob.glob(os.path.join(RAW, s, s,
                                        "seed_*/predictions/*_summary_confidence_sample_*.json")):
            m = CONF_RE.search(p)
            if not m:
                continue
            try:
                d = json.load(open(p))
            except Exception:
                continue
            pair = None
            if lig_index and s in lig_index:
                n_prot, ent = lig_index[s]
                try:
                    cp = np.asarray(d["chain_pair_iptm"], dtype=float)
                    j = n_prot + ent
                    if cp.ndim == 2 and 0 <= j < cp.shape[0] and n_prot <= cp.shape[0]:
                        pair = float(cp[:n_prot, j].mean())
                except Exception:
                    pair = None
            rows.append(dict(system=s, pose=f"seed-{int(m.group(1))}_sample-{int(m.group(2))}",
                             ranking_score=d.get("ranking_score"), iptm=d.get("iptm"),
                             pair_iptm=pair,
                             ptm=d.get("ptm"), plddt=d.get("plddt"),
                             gpde=d.get("gpde"), has_clash=d.get("has_clash")))
    return pd.DataFrame(rows).sort_values(["system", "pose"])


def rates(d, conf_col):
    """top-1 (highest confidence) and oracle success rate over systems."""
    d = d.dropna(subset=["rmsd", "lddt_pli"])
    top1, oracle, n = [], [], 0
    for _s, g in d.groupby("system"):
        g = g.drop_duplicates("pose")
        if g.empty:
            continue
        n += 1
        oracle.append(bool(g.correct.any()))
        c = g.dropna(subset=[conf_col])
        top1.append(bool(c.loc[c[conf_col].idxmax(), "correct"]) if len(c) else False)
    return n, float(np.mean(top1)) * 100, float(np.mean(oracle)) * 100


def published_rates(method, systems):
    p = os.path.join(PRED_CSV, f"{method}.csv")
    ipt = "prot_lig_chain_iptm_average_lddt_pli"
    cols = pd.read_csv(p, nrows=0).columns
    use = ["target", "ligand_is_proper", "rmsd", "lddt_pli", "seed", "sample",
           "model_ligand_chain_lddt_pli"] + ([ipt] if ipt in cols else [])
    d = pd.read_csv(p, usecols=[c for c in use if c in cols], low_memory=False)
    d["ligand_is_proper"] = d.ligand_is_proper.astype(str).str.lower().eq("true")
    d = d[d.ligand_is_proper]
    keep = d.groupby("target").model_ligand_chain_lddt_pli.transform(
        lambda s: s == s.value_counts().index[0])
    d = d[keep].copy()
    d = d[d.target.isin(systems)]
    d["system"] = d.target
    d["pose"] = "seed-" + d.seed.astype(str) + "_sample-" + d["sample"].astype(str)
    d["correct"] = (d.rmsd < 2.0) & (d.lddt_pli > 0.8)
    return rates(d, ipt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--others", nargs="+", default=["af3", "protenix", "boltz2"])
    args = ap.parse_args()

    man = pd.read_csv(os.path.join(cif_dir(METHOD), "ligand_manifest.csv"))
    man = man[man.status == "ok"]
    systems = sorted(man.system)
    inputs = json.load(open(os.path.join(RNP, "inputs.json")))
    lig_index = {r.system: (len(inputs[r.system]["sequences"]), int(r.entity_index))
                 for r in man.itertuples() if r.system in inputs}
    conf = confidence_table(systems, lig_index)
    out = os.path.join(cif_dir(METHOD), "confidence.csv")
    conf.to_csv(out, index=False)
    print(f"wrote {out}  ({len(conf)} poses, "
          f"{conf.ranking_score.notna().sum()} with ranking_score, "
          f"{conf.iptm.notna().sum()} with ipTM, "
          f"{conf.pair_iptm.notna().sum()} with protein-ligand pair ipTM)")

    lab = pd.read_csv(os.path.join(RNP, "filled", f"{METHOD}.csv"))
    print(f"\nlabels: {len(lab)} poses, {int(lab.rmsd.notna().sum())} scored, "
          f"{lab.system.nunique()} systems")
    if "note" in lab:
        print("  " + lab.note.value_counts().to_string().replace("\n", "\n  "))

    d = lab.merge(conf, on=["system", "pose"], how="left")
    d["correct"] = (d.rmsd < 2.0) & (d.lddt_pli > 0.8)
    d["conf"] = d.ranking_score.fillna(d.iptm)
    miss = int(d.conf.isna().sum())
    if miss:
        print(f"  {miss} poses have no confidence json")

    pools = {"all our systems": set(systems),
             "single-copy single-ligand": set(systems) & single_copy_systems()}
    # which copy of a repeated chemistry the published rows scored is not recoverable,
    # so those systems can be read either way
    rep = set(man[man.n_copies > 1].system)
    pools["one copy of the scored chemistry"] = set(systems) - rep

    # only systems we actually labelled, so the published methods are read on the same
    # systems as ours. Comparing our partial set against their full 735 is meaningless:
    # the systems are ordered, and the head of the list is the Mpro fragment screens.
    labelled = set(d.dropna(subset=["rmsd", "lddt_pli"]).system)
    for name, keep in pools.items():
        keep = keep & labelled
        sub = d[d.system.isin(keep)]
        n, t1, orc = rates(sub, "conf")
        print(f"\n== {name}: {n} systems")
        print(f"  {METHOD:12s} top-1 {t1:5.1f}%  oracle(25) {orc:5.1f}%   "
              f"(top-1 by ranking_score)")
        n_i, t1_i, _ = rates(sub, "iptm")
        print(f"  {METHOD:12s} top-1 {t1_i:5.1f}%                        "
              f"(top-1 by ipTM, for like-for-like with the published numbers)")
        for m in args.others:
            try:
                nm, t1m, orcm = published_rates(m, keep)
            except Exception as e:
                print(f"  {m:12s} unavailable ({type(e).__name__})")
                continue
            print(f"  {m:12s} top-1 {t1m:5.1f}%  oracle(25) {orcm:5.1f}%   "
                  f"({nm} systems, published labels, top-1 by ipTM)")


if __name__ == "__main__":
    main()
