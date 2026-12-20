"""Rank CASP17 groups on the released ligand answers (CASP16-style).

Input: tests/casp17_release_eval/work/scores_groups.csv from eval_release_answers.py.
Per model: best lDDT-PLI / lowest RMSD over reference ligand copies and altlocs
(CASP16 scored all permutations and kept the best lDDT-PLI).
Per group and category: mean MODEL 1 lDDT-PLI with skipped targets = 0, success = RMSD <= 2.5 A,
and the same for best-of-5. T2414 (superseded by T2414v1) is reported but not ranked.

Usage:
  python casp17/scripts/rank_release_groups.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_T_answers import ROOT  # noqa: E402

WORK = os.path.join(ROOT, "tests/casp17_release_eval/work")
NAMES = os.path.join(ROOT, "tests/casp17_T_answers/casp17_groups.csv")
OURS = "531"
CATEGORIES = {
    "RNA (R)": ["R2314", "R2317", "R2318", "R2326", "R2327", "R2329", "R2330", "R2365", "R2387", "R2390"],
    "protein (T)": ["T2383", "T2409", "T2410", "T2411", "T2412", "T2414v1", "T2455"],
    "hybrid (M2415)": ["M2415"],
}
CATEGORIES["all 18"] = sum(CATEGORIES.values(), [])


def per_model(df):
    return df.groupby(["target", "group", "model"]).agg(lddt=("lddt_pli", "max"), rmsd=("rmsd", "min")).reset_index()


def per_target(pm):
    rows = []
    for (t, g), d in pm.groupby(["target", "group"]):
        m1 = d[d.model == 1]
        rows.append(dict(target=t, group=g,
                         m1=m1.lddt.iloc[0] if len(m1) else None, m1_rmsd=m1.rmsd.iloc[0] if len(m1) else None,
                         b5=d.lddt.max(), b5_rmsd=d.rmsd.min()))
    return pd.DataFrame(rows)


def rank_category(pt, targets, names):
    groups = sorted(pt[pt.target.isin(targets)].group.unique())
    rows = []
    for g in groups:
        d = pt[(pt.group == g) & pt.target.isin(targets)].set_index("target")
        m1 = [d.m1.get(t) if t in d.index and pd.notna(d.m1.get(t)) else 0.0 for t in targets]
        b5 = [d.b5.get(t) if t in d.index else 0.0 for t in targets]
        ok1 = sum(1 for t in targets if t in d.index and pd.notna(d.m1_rmsd.get(t)) and d.m1_rmsd[t] <= 2.5)
        ok5 = sum(1 for t in targets if t in d.index and d.b5_rmsd[t] <= 2.5)
        rows.append(dict(group=g, name=names.get(g, "?"), n_sub=len(d), M1=sum(m1) / len(targets), M1_ok=ok1,
                         Best5=sum(b5) / len(targets), Best5_ok=ok5))
    r = pd.DataFrame(rows)
    r["rank_M1"] = r.M1.rank(ascending=False, method="min").astype(int)
    r["rank_B5"] = r.Best5.rank(ascending=False, method="min").astype(int)
    return r.sort_values("M1", ascending=False)


def main():
    names = pd.read_csv(NAMES, dtype={"group": str}).set_index("group").name.to_dict()
    df = pd.read_csv(os.path.join(WORK, "scores_groups.csv"), dtype={"group": str})
    pm = per_model(df)
    pt = per_target(pm)
    pt.to_csv(os.path.join(WORK, "per_target_group.csv"), index=False)

    # per-target view of our group
    rows = []
    for t, d in pt.groupby("target"):
        d = d.dropna(subset=["m1"]).copy()
        d["rk"] = d.m1.rank(ascending=False, method="min").astype(int)
        us = d[d.group == OURS]
        rows.append(dict(target=t, groups=len(d), ours_m1=us.m1.iloc[0] if len(us) else None,
                         ours_rmsd=us.m1_rmsd.iloc[0] if len(us) else None, ours_rank=us.rk.iloc[0] if len(us) else None,
                         ours_b5=us.b5.iloc[0] if len(us) else None, best_m1=d.m1.max(),
                         best_group=names.get(d.loc[d.m1.idxmax(), "group"], "?"), median_m1=d.m1.median(),
                         n_ok=(d.m1_rmsd <= 2.5).sum()))
    tv = pd.DataFrame(rows)
    tv.to_csv(os.path.join(WORK, "ours_per_target.csv"), index=False)
    pd.set_option("display.width", 250)
    print(tv.round(3).to_string(index=False))

    for cat, targets in CATEGORIES.items():
        r = rank_category(pt, targets, names)
        r.to_csv(os.path.join(WORK, f"rank_{cat.split()[0]}.csv"), index=False)
        us = r[r.group == OURS].iloc[0]
        print(f"\n##### {cat}: {len(targets)} targets, {len(r)} groups | ours M1 {us.M1:.3f} rank {us.rank_M1} "
              f"(ok {us.M1_ok}/{len(targets)}), Best5 {us.Best5:.3f} rank {us.rank_B5}")
        fam = r[r.name.str.startswith("MULTICOM")]
        top = r.head(10)
        print(pd.concat([top, fam[~fam.group.isin(top.group)]])[
            ["rank_M1", "group", "name", "n_sub", "M1", "M1_ok", "Best5", "Best5_ok", "rank_B5"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
