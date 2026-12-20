"""RETRO gate ablation — score each arm's top-5 against the released answers.

Reads outputs/ensemble_retro/<arm>/cluster_experiment_detail_latest.csv (written by
retro_stage3.py), scores MODEL 1-5 of every target with OST against the references in
casp17/casp17_answers/derived_refs/ (confidential, git-ignored), and puts them next to
what was actually submitted (group LG531, from tests/casp17_release_eval/work/).

Nothing under outputs/ensemble_r1r2/ or casp17/submissions/ is written.
Output: tests/casp17_retro_gates/retro_scores_long.csv, retro_scores_summary.csv

Usage:
  python casp17/scripts/retro_score_arms.py [--arms nogates relaxonly allgates]
"""
import argparse
import concurrent.futures
import glob
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_T_answers import ROOT, run_ost  # noqa: E402

RETRO = os.path.join(ROOT, "outputs/ensemble_retro")
OUT = os.path.join(ROOT, "tests/casp17_retro_gates")
REFS = os.path.join(ROOT, "casp17/casp17_answers/derived_refs")
SUBMITTED = os.path.join(ROOT, "tests/casp17_release_eval/work/scores_groups.csv")
OURS = "531"


def submitted_model_names(target):
    """MODEL i -> pool model name, matched on ligand coordinates of the submitted LG file."""
    series = {"R": "casp17_R", "T": "casp17_T", "M": "casp17_M"}[target[0]]
    d = os.path.join(ROOT, "casp17/submissions", series, f"{target}_files")
    key = {}
    for sdf in glob.glob(os.path.join(d, "*.sdf")):
        lines = open(sdf).read().splitlines()
        if len(lines) > 4:
            key[lines[4][:30]] = re.sub(r"_rank.*", "", os.path.basename(sdf))
    names = {}
    for i in range(1, 6):
        txt = os.path.join(d, f"{target}_model{i}.txt")
        if not os.path.exists(txt):
            continue
        lines = open(txt).read().splitlines()
        k = next((j for j, l in enumerate(lines) if "V2000" in l), None)
        names[i] = key.get(lines[k + 1][:30], "?") if k is not None else "?"
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["nogates", "relaxonly", "allgates"])
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(os.path.join(OUT, "ost"), exist_ok=True)

    jobs, meta = [], []
    for arm in args.arms:
        csv = os.path.join(RETRO, arm, "cluster_experiment_detail_latest.csv")
        if not os.path.exists(csv):
            continue
        for _, r in pd.read_csv(csv).iterrows():
            t = r["target"]
            ref_pdb = os.path.join(REFS, t, "ref_receptor.pdb")
            ref_sdfs = sorted(glob.glob(os.path.join(REFS, t, "ref_*_lig.sdf")))
            if not ref_sdfs:
                continue
            reps, sdfs = r["top5_reps"].split(";"), r["top5_sdf_paths"].split(";")
            sizes = str(r["top5_sizes"]).split(",")
            for i, (name, sdf) in enumerate(zip(reps, sdfs), 1):
                sdf = os.path.join(ROOT, sdf)
                pdb = re.sub(r"_pb=(True|False)\.sdf$", ".pdb", sdf)
                for ref_sdf in ref_sdfs:
                    tag = os.path.basename(ref_sdf)[4:-8]
                    jobs.append((pdb, sdf, ref_pdb, ref_sdf, os.path.join(OUT, "ost", f"{arm}_{t}_M{i}_{name}_ref{tag}.json")))
                    meta.append(dict(arm=arm, target=t, model=i, name=name, pool=int(r["num_models"]),
                                     n_clusters=int(r["num_clusters"]), cluster_size=int(sizes[i - 1]) if i <= len(sizes) else None,
                                     pb=sdf.endswith("pb=True.sdf")))
    with concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(run_ost, jobs))
    df = pd.DataFrame([dict(m, lddt_pli=l, rmsd=r) for m, (l, r, _) in zip(meta, res)])
    df = df.groupby(["arm", "target", "model", "name", "pool", "n_clusters", "cluster_size", "pb"], dropna=False).agg(
        lddt_pli=("lddt_pli", "max"), rmsd=("rmsd", "min")).reset_index()

    sub = pd.read_csv(SUBMITTED, dtype={"group": str})
    sub = sub[sub.group == OURS].groupby(["target", "model"]).agg(lddt_pli=("lddt_pli", "max"), rmsd=("rmsd", "min")).reset_index()
    sub = sub[sub.target.isin(df.target.unique())]
    sub["arm"] = "submitted"
    sub["name"] = [submitted_model_names(t).get(m, "?") for t, m in zip(sub.target, sub.model)]
    long = pd.concat([sub, df], ignore_index=True)
    long.to_csv(os.path.join(OUT, "retro_scores_long.csv"), index=False)

    rows = []
    for (t, arm), d in long.groupby(["target", "arm"]):
        m1 = d[d.model == 1].iloc[0]
        rows.append(dict(target=t, arm=arm, M1_name=m1["name"], M1_lddt=m1.lddt_pli, M1_rmsd=m1.rmsd,
                         best5_lddt=d.lddt_pli.max(), best5_rmsd=d.rmsd.min(),
                         pool=m1.get("pool"), n_clusters=m1.get("n_clusters"), M1_cluster=m1.get("cluster_size")))
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(OUT, "retro_scores_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    order = ["submitted"] + args.arms
    s["arm"] = pd.Categorical(s.arm, order)
    print(s.sort_values(["target", "arm"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
