"""Check the backfill by rescoring poses that already have a published score.

rnp_fill_labels.py computes lDDT-PLI / BiSyRMSD for the 8% of poses Runs N' Poses never
published a score for. Before trusting those numbers, run the identical procedure on
poses that DO have a published score and compare: if our value reproduces theirs, the
procedure is sound and the filled values can be used alongside the published ones.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_fill_validate.py --per-method 40
"""
import argparse
import concurrent.futures
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rnp_core_score import PRED_CSV  # noqa: E402
from rnp_fill_labels import fill_system, published  # noqa: E402
OUT = os.path.join(ROOT, "tests/rnp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+",
                    default=["af3", "protenix", "boltz", "boltz1x", "chai", "boltz2"])
    ap.add_argument("--per-method", type=int, default=40, help="systems sampled per method")
    ap.add_argument("--poses-per-system", type=int, default=3)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    rows = []
    for m in args.methods:
        d = pd.read_csv(os.path.join(PRED_CSV, f"{m}.csv"), low_memory=False)
        d["ligand_is_proper"] = d.ligand_is_proper.astype(str).str.lower().eq("true")
        d = d[d.ligand_is_proper]
        keep = d.groupby("target").model_ligand_chain_lddt_pli.transform(
            lambda s: s == s.value_counts().index[0])
        d = d[keep].copy()
        d["pose"] = "seed-" + d.seed.astype(str) + "_sample-" + d["sample"].astype(str)
        _, chain = published(m)
        systems = [s for s in d.target.unique() if s in chain]
        pick = rng.choice(systems, min(args.per_method, len(systems)), replace=False)
        jobs, ref = [], {}
        for s in pick:
            g = d[d.target == s].drop_duplicates("pose")
            poses = list(g.pose)[:args.poses_per_system]
            if not poses:
                continue
            mc, ic, smi = chain[s]
            jobs.append((m, s, poses, mc, ic, smi))
            for _, r in g[g.pose.isin(poses)].iterrows():
                ref[(s, r.pose)] = (r.rmsd, r.lddt_pli)
        with concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
            for res in ex.map(fill_system, jobs):
                for rec in res:
                    key = (rec["system"], rec["pose"])
                    if key in ref:
                        rows.append(dict(method=m, system=rec["system"], pose=rec["pose"],
                                         ours_rmsd=rec.get("rmsd"), ours_lddt=rec.get("lddt_pli"),
                                         pub_rmsd=ref[key][0], pub_lddt=ref[key][1],
                                         note=rec.get("note")))
        print(f"[{m}] {len(jobs)} systems sampled", flush=True)

    t = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    t.to_csv(os.path.join(OUT, "fill_validation.csv"), index=False)
    ok = t.dropna(subset=["ours_rmsd", "pub_rmsd", "ours_lddt", "pub_lddt"])
    print(f"\n{len(ok)}/{len(t)} poses rescored successfully "
          f"({(len(t)-len(ok))/max(len(t),1)*100:.1f}% failed)")
    if "note" in t:
        bad = t[~t.note.astype(str).str.startswith("ok")]
        if len(bad):
            print("failures:", bad.note.value_counts().head(4).to_dict())
    if len(ok) < 10:
        return
    for a, b, name, tol in [("ours_rmsd", "pub_rmsd", "BiSyRMSD", 0.1),
                            ("ours_lddt", "pub_lddt", "lDDT-PLI", 0.01)]:
        d = ok[a] - ok[b]
        print(f"\n{name}: Pearson {ok[a].corr(ok[b]):.5f}  Spearman {ok[a].corr(ok[b], method='spearman'):.5f}")
        print(f"  ours - published: mean {d.mean():+.4f}  median {d.median():+.4f}  "
              f"sd {d.std():.4f}  max|diff| {d.abs().max():.4f}")
        print(f"  |diff| <= {tol}: {(d.abs() <= tol).mean()*100:.1f}%")
    # the only thing that matters downstream is the success label
    a = (ok.ours_rmsd < 2.0) & (ok.ours_lddt > 0.8)
    b = (ok.pub_rmsd < 2.0) & (ok.pub_lddt > 0.8)
    print(f"\nsuccess label agreement: {(a == b).mean()*100:.2f}%  "
          f"(ours says correct {a.mean()*100:.1f}%, published {b.mean()*100:.1f}%, "
          f"disagree on {int((a != b).sum())} of {len(ok)})")
    print(f"\nwrote {OUT}/fill_validation.csv")


if __name__ == "__main__":
    main()
