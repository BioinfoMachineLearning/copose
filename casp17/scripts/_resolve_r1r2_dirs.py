"""Resolve, by physical coordinate match, which inference dirs (and in what order)
produced the canonical model indices of the CASP16 r1r2 ensemble pools.

Why this exists: the CASP16 r1r2 ensemble configs are not in the repo, and
outputs/ensemble_r1r2/*/iptm_all_models.csv only covers the halves that have a
pair_iptm (boltz2 and af3 r2 runs are missing from it), so neither source states the
dir list. Guessing is unsafe: a wrong dir order silently permutes every canonical
index and would invert the conclusion.

The ground truth used here is coordinates. ensemble_generation exported each pooled
pose's receptor to cif_converted/<target>_<method>_model_<idx>_[lig<CH>_]protein.pdb.
For a candidate dir list D, _get_ensemble_cif_list(method, target, D)[idx] must be the
CIF those coordinates came from. Candidates are scored by CA agreement (<0.05 A) on
pool indices drawn from both the low and the high half of the index range.

Read-only. Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/_resolve_r1r2_dirs.py
"""
import glob
import itertools
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from casp17_ligand.analysis.self_ranking_comparison import _get_ensemble_cif_list  # noqa
from casp17_ligand.analysis.evaluate_topn_clusters import parse_ranking_sucos  # noqa

DATASETS = ["casp16_l1000_r1r2", "casp16_l2000_r1r2",
            "casp16_l3000_r1r2", "casp16_l4000_r1r2"]
METHODS = {"af3": "alphafold3", "boltz2": "boltz2",
           "protenix": "protenix", "seedfold": "seedfold"}
# Inference dir basenames are keyed off the r1 dataset name, which is not the r1r2 one.
R1_NAME = {"casp16_l1000_r1r2": "casp16_l1000", "casp16_l2000_r1r2": "casp16_l2000_struct",
           "casp16_l3000_r1r2": "casp16_l3000_struct", "casp16_l4000_r1r2": "casp16_l4000"}
TOL = 0.05


def cif_ca(path):
    lines = open(path).read().splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("loop_"):
            j = i + 1
            cols = []
            while j < len(lines) and lines[j].strip().startswith("_atom_site."):
                cols.append(lines[j].strip().split(".")[1])
                j += 1
            if cols:
                ci = {c: k for k, c in enumerate(cols)}
                if all(n in ci for n in ("label_atom_id", "Cartn_x", "Cartn_y", "Cartn_z")):
                    out = []
                    while j < len(lines) and lines[j] and not lines[j].startswith(
                            ("loop_", "#", "_")):
                        f = lines[j].split()
                        if len(f) >= len(cols) and f[ci["label_atom_id"]] == "CA":
                            out.append([float(f[ci["Cartn_x"]]), float(f[ci["Cartn_y"]]),
                                        float(f[ci["Cartn_z"]])])
                        j += 1
                    return np.asarray(out)
            i = j
        else:
            i += 1
    return np.empty((0, 3))


def pdb_ca(path):
    out = [[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in open(path)
           if l.startswith(("ATOM", "HETATM")) and l[12:16].strip() == "CA"]
    return np.asarray(out)


def exported_receptor(tdir, target, method, idx):
    """cif_converted receptor export for one canonical index, flat or lig_<CH>/ layout."""
    cc = os.path.join(tdir, "cif_converted")
    for pat in (f"{target}_{method}_model_{idx}_protein.pdb",
                os.path.join("lig_*", f"{target}_{method}_model_{idx}_lig*_protein.pdb")):
        hits = sorted(glob.glob(os.path.join(cc, pat)))
        if hits:
            return hits[0]
    return None


def candidates(dataset, method):
    """Every singleton and every ordered pair of this method's dirs for this series.

    The glob is on the series number (casp16_l3000*), not on the r1 dataset name,
    because the second half of a pool is not always named "<r1>_r2": l2000 protenix
    used casp16_l2000_r2 next to casp16_l2000_struct, and l3000 seedfold used
    casp16_l3000_nag_zn. Ordered pairs are enumerated because order sets the index
    offset; the coordinate check decides which order is real.
    """
    root = os.path.join("outputs", METHODS[method])
    series = R1_NAME[dataset].replace("_struct", "")
    dirs = sorted(d for d in glob.glob(os.path.join(root, series + "*"))
                  if os.path.isdir(d))
    return [[d] for d in dirs] + [[a, b] for a in dirs for b in dirs if a != b]


MIN_CA = 20
PREFIX_CA = 100


def ca_agree(cif, pdb):
    """Do these two files hold the same receptor?

    Decided on the first PREFIX_CA CA atoms only. Two reasons not to compare the full
    arrays: the minimal mmCIF reader here stops at the first irregular row, so for some
    writers (seedfold) it yields fewer atoms than the export has; and the exported PDB
    can carry residues the CIF does not (seedfold L1001: 247 vs 243 CA, identical for
    160 rows and then offset by a 4-residue insertion). 100 CA triples agreeing to
    0.05 A is 300 numbers and cannot happen for two different poses -- the wrong dir
    order scores 0/24 on exactly this test -- so the prefix is enough for a yes/no
    identity call, and a full mmCIF parse would buy nothing.
    """
    a, b = cif_ca(cif), pdb_ca(pdb)
    k = min(len(a), len(b), PREFIX_CA)
    if k < MIN_CA:
        return None
    return bool(np.abs(a[:k] - b[:k]).max() < TOL)


def score_candidate(dirs, target, tdir, method, pool_idx):
    cifs = _get_ensemble_cif_list(method, target, dirs)
    if not cifs or max(pool_idx) >= len(cifs):
        return None          # cannot be the list the pool was indexed against
    lo = [i for i in pool_idx if i < len(cifs) / 2][:4]
    hi = [i for i in pool_idx if i >= len(cifs) / 2][:4]
    probe = lo + hi
    if not probe:
        return None
    ok = tot = 0
    for i in probe:
        pdb = exported_receptor(tdir, target, method, i)
        if not pdb:
            continue
        v = ca_agree(cifs[i], pdb)
        if v is None:
            continue
        tot += 1
        ok += int(v)
    if not tot:
        return None
    return ok / tot, ok, tot, len(cifs), len(hi)


def main():
    resolved = {}
    for ds in DATASETS:
        troot = os.path.join("outputs/ensemble_r1r2", ds, "targets")
        targets = sorted(os.path.basename(p) for p in glob.glob(os.path.join(troot, "*"))
                         if os.path.isdir(p))
        probes = targets[:3]
        # the dir list must be able to index every pool member of EVERY target,
        # so take the worst case rather than trusting the three probed targets
        gmax = {}
        for t in targets:
            for n in parse_ranking_sucos(os.path.join(troot, t)):
                m, _, i = n.partition("_model")
                gmax[m] = max(gmax.get(m, 0), int(i))
        print(f"\n=== {ds}  ({len(targets)} targets, probing {probes}, "
              f"max pool idx {gmax})")
        for method in METHODS:
            best = None
            for dirs in candidates(ds, method):
                ncif_all = min(len(_get_ensemble_cif_list(method, t, dirs)) for t in probes)
                if ncif_all <= gmax.get(method, 0):
                    continue
                agg = []
                for t in probes:
                    tdir = os.path.join(troot, t)
                    pool = sorted(int(n.split("_model")[1]) for n in parse_ranking_sucos(tdir)
                                  if n.startswith(method + "_model"))
                    if not pool:
                        continue
                    r = score_candidate(dirs, t, tdir, method, pool)
                    if r:
                        agg.append(r)
                if not agg:
                    continue
                frac = float(np.mean([a[0] for a in agg]))
                nhi = sum(a[4] for a in agg)
                cand = (frac, nhi, dirs, sum(a[1] for a in agg), sum(a[2] for a in agg),
                        agg[0][3])
                # perfect agreement first, then the most high-half evidence,
                # then the simplest dir list
                key = (cand[0], cand[1], -len(dirs))
                if best is None or key > (best[0], best[1], -len(best[2])):
                    best = cand
            if best is None:
                print(f"  {method:9s} UNRESOLVED")
                continue
            frac, nhi, dirs, ok, tot, ncif = best
            flag = "OK " if frac == 1.0 else "FAIL"
            print(f"  {method:9s} {flag} CA match {ok}/{tot}  n_cifs={ncif}  "
                  f"high-half probes={nhi}  dirs={[os.path.basename(d) for d in dirs]}")
            resolved[f"{ds}|{method}"] = dirs
    p = os.path.join(ROOT, "tests/casp17_retro_gates/r1r2_method_dirs.json")
    with open(p, "w") as f:
        json.dump(resolved, f, indent=1)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
