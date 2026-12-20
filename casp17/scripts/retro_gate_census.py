"""RETRO analysis (not part of any submission): would today's prefilter gates have
changed the candidate pool of targets that were submitted before the gates existed?

For every raw model of every method it runs the two prefilter gates exactly as
ensemble_generation._prefilter_cifs does today:
  misplaced  _cif_has_misplaced_atoms       (added 2026-07-06, first used on M2415)
  sp3        _cif_ligand_has_broken_sp3     (moved to the prefilter 2026-07-30, T2455)
and reports how many flagged models sat in the pool that was actually used for the
submission (outputs/ensemble_r1r2/<series>_r1r2/targets/<T>/ranking_sucos). It also
counts PoseBusters-invalid poses in that pool, i.e. how many poses the Step-1.5
early-stop relax (added 2026-06-17, R2387) would touch.

Read-only: nothing under outputs/ or casp17/submissions/ is written.
Output: tests/casp17_retro_gates/gate_census.csv

Usage:
  PYTHONPATH=$PWD python casp17/scripts/retro_gate_census.py --workers 12
"""
import argparse
import concurrent.futures
import glob
import multiprocessing
import os
import re

import pandas as pd
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(ROOT, "tests/casp17_retro_gates")

# target -> which gates were ACTIVE when its final submission was made
TARGETS = {
    "R2314": dict(relax=False, misplaced=False, sp3=False),
    "R2317": dict(relax=False, misplaced=False, sp3=False),
    "R2318": dict(relax=False, misplaced=False, sp3=False),
    "R2326": dict(relax=False, misplaced=False, sp3=False),
    "R2327": dict(relax=False, misplaced=False, sp3=False),
    "R2329": dict(relax=False, misplaced=False, sp3=False),
    "R2330": dict(relax=False, misplaced=False, sp3=False),
    "R2365": dict(relax=False, misplaced=False, sp3=False),
    "T2383": dict(relax=False, misplaced=False, sp3=False),
    "R2387": dict(relax=True, misplaced=False, sp3=False),
    "R2390": dict(relax=True, misplaced=False, sp3=False),
    "T2409": dict(relax=True, misplaced=False, sp3=False),
    "T2410": dict(relax=True, misplaced=False, sp3=False),
    "T2411": dict(relax=True, misplaced=False, sp3=False),
    "T2412": dict(relax=True, misplaced=False, sp3=False),
    "T2414": dict(relax=True, misplaced=False, sp3=False),
    # Submitted AFTER the gates went in (2026-07-06 misplaced, 2026-07-30 sp3 at prefilter).
    # These are the REVERSE ablation: the gate was active, so removing it should hurt if it is real.
    "T2455": dict(relax=True, misplaced=True, sp3=True),
    "T2414v1": dict(relax=True, misplaced=True, sp3=False),
    "M2415": dict(relax=True, misplaced=True, sp3=True),
}


def series_of(target):
    return {"R": "casp17_R", "T": "casp17_T", "M": "casp17_M"}[target[0]]


def census_target(target):
    os.chdir(ROOT)
    import pymol
    pymol.finish_launching(["pymol", "-qc"])
    from casp17_ligand.analysis.self_ranking_comparison import _get_ensemble_cif_list
    from casp17_ligand.models.ensemble_generation import (
        _cif_has_misplaced_atoms, _cif_ligand_has_broken_sp3, _n_linear_centres_in_smiles)

    series = series_of(target)
    cfg = yaml.safe_load(open(f"configs/model/ensemble_generation_r1r2_{series}.yaml"))
    df = pd.read_csv(f"data/test_cases/{series}/ensemble_inputs.csv")
    smiles = dict(zip(df["target"], df["ligand_smiles"])).get(target)
    n_allowed = _n_linear_centres_in_smiles(smiles)

    pool_dir = f"outputs/ensemble_r1r2/{series}_r1r2/targets/{target}/ranking_sucos"
    pool, pool_pb = {}, {}
    for f in glob.glob(os.path.join(pool_dir, "*.sdf")):
        m = re.match(r"([a-z0-9]+)_model(\d+)_rank\d+_orig\d+_.*_pb=(True|False)\.sdf$", os.path.basename(f))
        if m:
            pool.setdefault(m[1], set()).add(int(m[2]))
            pool_pb[(m[1], int(m[2]))] = m[3] == "True"

    rows = []
    for method, mcfg in cfg["methods"].items():
        cifs = _get_ensemble_cif_list(method, target, mcfg["output_dirs"])
        mis = [i for i, c in enumerate(cifs) if _cif_has_misplaced_atoms(c)]
        sp3 = [i for i, c in enumerate(cifs) if _cif_ligand_has_broken_sp3(c, n_allowed)]
        in_pool = pool.get(method, set())
        rows.append(dict(
            target=target, method=method, n_models=len(cifs), pool_size=len(in_pool),
            misplaced_all=len(mis), misplaced_in_pool=len(set(mis) & in_pool),
            sp3_all=len(sp3), sp3_in_pool=len(set(sp3) & in_pool),
            pb_fail_in_pool=sum(1 for i in in_pool if not pool_pb[(method, i)]),
            n_allowed_linear=n_allowed, **{f"had_{k}": v for k, v in TARGETS[target].items()}))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=list(TARGETS))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    ctx = multiprocessing.get_context("spawn")  # PyMOL's cmd singleton is not fork-safe
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=ctx) as ex:
        rows = [r for res in ex.map(census_target, args.targets) for r in res]
    df = pd.DataFrame(rows)
    out = os.path.join(OUT_DIR, "gate_census.csv")
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print(df.drop(columns=["n_allowed_linear"]).to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
