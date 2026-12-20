"""Runs N' Poses: how often is a candidate pool homogeneous (all-correct or all-wrong)?

CORE Score (arXiv 2611.27058) reports 74.6% homogeneity for *within-model* ensembles and
uses that to argue a within-model consensus score can only help on the remaining quarter.
Our picker pools several co-folding methods instead, so the number that bounds *our*
method is the cross-method one. This script computes both from the Runs N' Poses
per-model score tables (no structures needed).

A pool is homogeneous when every pose in it is correct, or none is. --crit core uses the
CORE Score paper's own definition, RMSD < 2 A AND lDDT-PLI > 0.8, so our numbers are
directly quotable against theirs; --crit rmsd and --crit lddt apply one condition only.

Only "proper" ligands are scored (ligand_is_proper). --single-copy additionally drops any
system holding more than one copy of the ligand being scored, which CORE Score also does.

Usage:
  python casp17/scripts/rnp_homogeneity.py \
      --pred_dir /bml/Lyuwei/runs_n_poses/extract/predictions/predictions \
      --annotations /bml/Lyuwei/runs_n_poses/annotations.csv
"""
import argparse
import itertools
import os

import pandas as pd

KEY = ["target", "ligand_instance_chain"]
# methods whose published training cutoff is <= 2021-09-30, i.e. usable on this set
LEGAL = ["af3", "protenix", "boltz", "chai"]


def load(pred_dir, methods):
    out = {}
    for m in methods:
        p = os.path.join(pred_dir, f"{m}.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, low_memory=False,
                        usecols=KEY + ["method", "ligand_is_proper", "rmsd", "lddt_pli",
                                       "ranking_score", "prot_lig_chain_iptm_average_lddt_pli"])
        d["ligand_is_proper"] = d.ligand_is_proper.astype(str).str.lower().eq("true")
        d = d[d.ligand_is_proper].copy()
        d["src"] = m
        out[m] = d
    return out


def correct_mask(df, crit):
    if crit == "rmsd":
        return df.rmsd < 2.0
    if crit == "lddt":
        return df.lddt_pli > 0.8
    return (df.rmsd < 2.0) & (df.lddt_pli > 0.8)      # CORE Score's definition


def homogeneity(df, crit):
    """Per pool: n poses, frac correct, homogeneous flag, oracle flag."""
    ok = correct_mask(df, crit)
    g = ok.groupby([df[k] for k in KEY])
    r = pd.DataFrame({"n": g.size(), "n_ok": g.sum()})
    r["frac_ok"] = r.n_ok / r.n
    r["homog"] = (r.n_ok == 0) | (r.n_ok == r.n)
    r["all_ok"] = r.n_ok == r.n
    r["none_ok"] = r.n_ok == 0
    r["oracle"] = r.n_ok > 0
    return r


def report(label, r, n_min=2):
    r = r[r.n >= n_min]
    print(f"{label:34s} pools={len(r):5d}  poses/pool={r.n.median():5.0f}  "
          f"homogeneous={r.homog.mean()*100:5.1f}%  (all-correct {r.all_ok.mean()*100:5.1f}%, "
          f"all-wrong {r.none_ok.mean()*100:5.1f}%)  mixed={100-r.homog.mean()*100:5.1f}%  "
          f"oracle-has-correct={r.oracle.mean()*100:5.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--annotations")
    ap.add_argument("--methods", nargs="+",
                    default=["af3", "protenix", "boltz", "chai", "boltz1x", "boltz2", "af3_no_template"])
    ap.add_argument("--pool", nargs="+", default=LEGAL, help="methods in the cross-method pool")
    ap.add_argument("--crit", choices=["rmsd", "lddt", "core"], default="core")
    ap.add_argument("--single-copy", action="store_true",
                    help="drop systems with >1 copy of the scored ligand, as CORE Score does")
    ap.add_argument("--out", default="tests/rnp/homogeneity.csv")
    args = ap.parse_args()

    print({"rmsd": "correct = RMSD < 2 A",
           "lddt": "correct = lDDT-PLI > 0.8",
           "core": "correct = RMSD < 2 A and lDDT-PLI > 0.8   (CORE Score's definition)"}[args.crit])
    print(f"single-copy ligands only: {args.single_copy}\n")

    data = load(args.pred_dir, args.methods)
    if args.single_copy:
        # boltz1x.csv lacks ligand_ccd_code, so take copy counts from the annotation file,
        # which is also the source CORE Score used
        a = pd.read_csv(args.annotations, low_memory=False,
                        usecols=["system_id", "ligand_ccd_code", "ligand_instance_chain"]).drop_duplicates()
        n = a.groupby(["system_id", "ligand_ccd_code"]).ligand_instance_chain.transform("nunique")
        keep = set(map(tuple, a.loc[n == 1, ["system_id", "ligand_instance_chain"]].values))
        for m, d in data.items():
            data[m] = d[[t in keep for t in zip(d.target, d.ligand_instance_chain)]].copy()

    print("--- within-method (one method's own 25 models; CORE Score's setting) ---")
    within = {}
    for m, d in data.items():
        within[m] = homogeneity(d, args.crit)
        report(m, within[m])

    pool_methods = [m for m in args.pool if m in data]
    cat = pd.concat([data[m] for m in pool_methods])
    # restrict to ligands every pooled method predicted, so the comparison is apples-to-apples
    counts = cat.groupby(KEY).src.nunique()
    shared = set(counts[counts == len(pool_methods)].index)
    cat_s = cat.set_index(KEY).loc[list(shared)].reset_index()

    print(f"\n--- cross-method pool = {'+'.join(pool_methods)} ---")
    cross = homogeneity(cat_s, args.crit)
    report("cross-method (shared ligands)", cross)
    print("  same ligand subset, each method alone:")
    for m in pool_methods:
        sub = data[m].set_index(KEY).loc[list(shared & set(data[m].set_index(KEY).index))].reset_index()
        report(f"    {m}", homogeneity(sub, args.crit))

    # every pool size, to show whether heterogeneity grows with the number of methods
    print("\n--- heterogeneity vs number of methods pooled (shared ligands) ---")
    for k in range(1, len(pool_methods) + 1):
        vals = []
        for combo in itertools.combinations(pool_methods, k):
            c = pd.concat([data[m] for m in combo]).set_index(KEY)
            c = c.loc[list(shared & set(c.index))].reset_index()
            h = homogeneity(c, args.crit)
            h = h[h.n >= 2]
            vals.append((h.homog.mean(), h.oracle.mean()))
        hm = sum(v[0] for v in vals) / len(vals)
        om = sum(v[1] for v in vals) / len(vals)
        print(f"  {k} method(s): mean homogeneous {hm*100:5.1f}%  mean oracle-has-correct {om*100:5.1f}%"
              f"   ({len(vals)} combination(s))")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cross.reset_index().assign(pool="+".join(pool_methods)).to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")

    if args.annotations:
        ann = pd.read_csv(args.annotations, low_memory=False,
                          usecols=["system_id", "ligand_instance_chain", "pli_qcov",
                                   "ligand_num_heavy_atoms", "ligand_num_rings"])
        ann = ann.groupby(["system_id", "ligand_instance_chain"], as_index=False).max()
        ann.columns = KEY + ["pli_qcov", "n_heavy", "n_rings"]
        j = cross.reset_index().merge(ann, on=KEY, how="left")
        print("\n--- cross-method homogeneity by training-set similarity (pli_qcov) ---")
        j["bin"] = pd.cut(j.pli_qcov, [-1, 25, 50, 75, 101],
                          labels=["<=25 (novel)", "25-50", "50-75", ">75 (close analogue)"])
        t = j.groupby("bin", observed=True).agg(
            pools=("homog", "size"), homogeneous=("homog", "mean"),
            all_correct=("all_ok", "mean"), all_wrong=("none_ok", "mean"),
            oracle=("oracle", "mean"))
        print((t.assign(**{c: (t[c] * 100).round(1) for c in
                           ["homogeneous", "all_correct", "all_wrong", "oracle"]})).to_string())


if __name__ == "__main__":
    main()
