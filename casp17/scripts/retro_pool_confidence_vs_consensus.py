"""RETRO: is model self-confidence or cross-method consensus the usable ranking signal?

Earlier this was only measured on 4 T targets. This scores EVERY pose in EVERY CASP17
candidate pool against the organizers' released answers, attaches each pose's pair_iptm
(the metric used to pre-filter) and its global mean SuCOS (the consensus score), and
reports the within-target Spearman correlation of each against ground-truth lDDT-PLI.

Within-target is the question that matters: the picker only ever compares poses of the
same target, so a correlation computed across targets would be dominated by target
difficulty rather than by ranking skill.

Read-only w.r.t. outputs/ and casp17/submissions/.
Output: tests/casp17_retro_gates/casp17_pool_scored.csv, casp17_pool_correlations.csv

Usage:
  PYTHONPATH=$PWD python casp17/scripts/retro_pool_confidence_vs_consensus.py --workers 32
"""
import argparse
import concurrent.futures
import glob
import os
import re
import sys

import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_T_answers import ROOT, run_ost  # noqa: E402
from eval_release_answers import TARGETS, prep_refs  # noqa: E402

OUT = os.path.join(ROOT, "tests/casp17_retro_gates")
POOL_RE = re.compile(r"^(?P<method>[a-z0-9]+)_model(?P<idx>\d+)_rank\d+_orig\d+_sucos(?P<sucos>[\d.]+)_pb=(?P<pb>True|False)\.sdf$")
SERIES = {"R": "casp17_R", "T": "casp17_T", "M": "casp17_M"}


def pool_dir(t):
    return os.path.join(ROOT, "outputs/ensemble_r1r2", f"{SERIES[t[0]]}_r1r2", "targets", t, "ranking_sucos")


def iptm_for(target):
    """{(method, idx): pair_iptm} using the same extractor the prefilter used."""
    from casp17_ligand.analysis.confidence_metric_analysis import collect_scores
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/model",
                                           f"ensemble_generation_r1r2_{SERIES[target[0]]}.yaml")))
    out = {}
    for meth, mc in cfg["methods"].items():
        try:
            for idx, v in collect_scores("pair_iptm", meth, target, mc["output_dirs"], "").items():
                out[(meth, idx)] = v
        except Exception:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=[t for t in TARGETS if t != "T2414"])
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    os.makedirs(os.path.join(OUT, "pool_ost"), exist_ok=True)

    jobs, meta = [], []
    for t in args.targets:
        d = pool_dir(t)
        if not os.path.isdir(d):
            print(f"{t}: no pool, skipped")
            continue
        refs = prep_refs(t, os.path.join(ROOT, "casp17/casp17_answers/derived_refs", t))
        ipt = iptm_for(t)
        n = 0
        for sdf in sorted(glob.glob(os.path.join(d, "*.sdf"))):
            m = POOL_RE.match(os.path.basename(sdf))
            if not m:
                continue
            pdb = re.sub(r"_pb=(True|False)\.sdf$", ".pdb", sdf)
            if not os.path.exists(pdb):
                continue
            n += 1
            for ref_pdb, ref_sdf, tag in refs:
                jobs.append((pdb, sdf, ref_pdb, ref_sdf,
                             os.path.join(OUT, "pool_ost", f"{t}_{m['method']}_{m['idx']}_ref{tag}.json")))
                meta.append(dict(target=t, method=m["method"], idx=int(m["idx"]),
                                 sucos=float(m["sucos"]), pb=m["pb"] == "True",
                                 pair_iptm=ipt.get((m["method"], int(m["idx"])))))
        print(f"{t}: {n} poses x {len(refs)} ref(s)")

    with concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(run_ost, jobs))
    df = pd.DataFrame([dict(m, lddt_pli=l, rmsd=r) for m, (l, r, _) in zip(meta, res)])
    df = df.groupby(["target", "method", "idx", "sucos", "pb", "pair_iptm"], dropna=False).agg(
        lddt_pli=("lddt_pli", "max"), rmsd=("rmsd", "min")).reset_index()
    df.to_csv(os.path.join(OUT, "casp17_pool_scored.csv"), index=False)

    rows = []
    for t, g in df.groupby("target"):
        g = g.dropna(subset=["lddt_pli"])
        r = dict(target=t, n_poses=len(g))
        for col in ["pair_iptm", "sucos"]:
            s = g.dropna(subset=[col])
            r[f"rho_{col}"] = s[col].corr(s.lddt_pli, method="spearman") if len(s) > 5 else None
        rows.append(r)
    c = pd.DataFrame(rows)
    c.to_csv(os.path.join(OUT, "casp17_pool_correlations.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\nWithin-target Spearman vs ground-truth lDDT-PLI")
    print(c.round(3).to_string(index=False))
    print(f"\npair_iptm: negative on {(c.rho_pair_iptm < 0).sum()}/{c.rho_pair_iptm.notna().sum()} targets, "
          f"median {c.rho_pair_iptm.median():.3f}")
    print(f"SuCOS    : positive on {(c.rho_sucos > 0).sum()}/{c.rho_sucos.notna().sum()} targets, "
          f"median {c.rho_sucos.median():.3f}")


if __name__ == "__main__":
    main()
