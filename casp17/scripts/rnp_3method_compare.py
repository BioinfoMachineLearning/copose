"""Three-method pool (AF3 + Boltz-2 + our Protenix-v1) against two methods, same systems.

Our Protenix-v1 run only covers 735 of the 868 systems the AF3+Boltz-2 pool covers, so
the two pools cannot be compared on their own headline numbers: the 735 are measurably
easier (AF3's own ipTM top-1 is 67.3% there against 66.8% over all 868). Everything below
is therefore restricted to the systems being compared and tested pairwise.

Three system sets:
  three-method  systems all three methods cover                         (735)
  single-iface  ... of those, systems with exactly one scored interface (336)
  published-415 AF3 n Boltz-2 n single-interface, the subset the OpenFold3-p2 tables
                report, kept so our numbers can be read next to theirs       (415)

Single-method baselines use each method's **published overall ipTM**, not the
protein-ligand chain-pair ipTM our pre-filter ranks on: pair_iptm is our quantity, not
the methods' own convention, and it costs AF3 about two points. For AF3 and Boltz-2 the
overall ipTM comes from the OpenFold3-p2 collation of the Runs N' Poses release
(existing_results_other_models_rnp_with_PxV1.csv, joined per pose on seed+sample, which
matches exactly); for our Protenix-v1 it comes from our own
protenix_v1_cif/confidence.csv. Ground truth always comes from load_labels (the release's
scores plus our validated backfill), never from the external table, so every row in a
column is scored the same way.

Tests: Wilcoxon signed-rank on the continuous lDDT-PLI of the chosen pose (with win /
loss / tie counts and mean / median differences), and McNemar's exact test on the binary
success label, which is what a sign-rank test cannot handle properly.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/rnp_3method_compare.py \
      --three 3method_pf50 --two audit_af3_boltz2_pf50
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rnp_core_score import RNP, cif_dir  # noqa: E402
from rnp_pipeline_eval import load_labels  # noqa: E402

TESTS = os.path.join(ROOT, "tests/rnp")
EXT = "/bml/Lyuwei/of3p2_benchmarking"
EXT_SCORES = os.path.join(EXT, "existing_results_other_models_rnp_with_PxV1.csv")
EXT_META = os.path.join(EXT, "prepared_benchmarks_rnp_metadata.csv")
OUTDIR = os.path.join(RNP, "compare3")
# our method name -> the name the external collation uses
EXT_NAME = {"af3": "alphafold3", "boltz2": "boltz2", "protenix": "protenix"}


def single_interface_systems():
    """Systems with exactly one scored protein-ligand interface in the benchmark."""
    m = pd.read_csv(EXT_META, usecols=["query"])
    n = m.groupby("query").size()
    return set(n[n == 1].index)


def overall_iptm(methods):
    """{(method, system, pose): published overall ipTM}."""
    out = {}
    need = {EXT_NAME[m]: m for m in methods if m in EXT_NAME}
    if need:
        d = pd.read_csv(EXT_SCORES, usecols=["model", "pdbid", "seed_number",
                                             "sample_number", "iptm"])
        d = d[d.model.isin(need)]
        for mod, sysid, sd, sa, v in zip(d.model, d.pdbid, d.seed_number,
                                         d.sample_number, d.iptm):
            out[(need[mod], sysid, f"seed-{sd}_sample-{sa}")] = v
    if "protenix_v1" in methods:
        c = pd.read_csv(os.path.join(cif_dir("protenix_v1"), "confidence.csv"))
        for sysid, pose, v in zip(c.system, c.pose, c.iptm):
            out[("protenix_v1", sysid, pose)] = v
    return out


def single_method(method, iptm, lab, systems):
    """Per system: that method's own ipTM top-1 and its own pool oracle.

    Two forms of top-1, because AlphaFold3 publishes ipTM to two decimals and that makes
    its own baseline partly a coin flip: 66% of systems have several poses tied at the
    maximum (median 3, mean 8.2), and which one a script happens to take moves the
    success rate by about four points. Boltz-2 and Protenix report full precision and
    tie in 1-4% of systems.
      top1       first tied pose in sorted pose order -- deterministic, one pose, so it
                 can go into McNemar, and it is what a published number effectively is
      top1_exp   mean over the tied poses, i.e. the expected result of an unbiased
                 tie-break. Fractional, so it needs a paired bootstrap rather than
                 McNemar, and it is the number to trust.
    """
    by_sys = {}
    for (m, s, p), rec in lab.items():
        if m != method or s not in systems:
            continue
        if rec["rmsd"] is None or pd.isna(rec["rmsd"]) or pd.isna(rec["lddt_pli"]):
            continue
        by_sys.setdefault(s, []).append((p, float(rec["rmsd"]), float(rec["lddt_pli"])))
    rows = []
    for s, poses in by_sys.items():
        ok = [(p, (r < 2.0) and (l > 0.8), l) for p, r, l in sorted(poses)]
        have = [(p, c, l, iptm[(method, s, p)]) for p, c, l in ok
                if (method, s, p) in iptm and not pd.isna(iptm[(method, s, p)])]
        best = max((x[3] for x in have), default=None)
        tied = [x for x in have if x[3] == best]
        rows.append(dict(system=s, n_poses=len(poses), n_with_iptm=len(have),
                         n_tied_at_max=len(tied),
                         top1=tied[0][1] if tied else None,
                         lddt_top1=tied[0][2] if tied else None,
                         top1_exp=float(np.mean([x[1] for x in tied])) if tied else None,
                         lddt_top1_exp=float(np.mean([x[2] for x in tied])) if tied else None,
                         oracle=bool(any(c for _, c, _ in ok)),
                         lddt_oracle=max(l for _, _, l in ok)))
    return pd.DataFrame(rows).set_index("system")


def paired_bootstrap(a, b, label, n_boot=20000, seed=0):
    """Mean difference with a percentile CI, resampling systems. Handles a fractional
    baseline (the tie-averaged top-1), which McNemar cannot."""
    m = a.notna() & b.notna()
    d = (a[m].astype(float) - b[m].astype(float)).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return dict(label=label, n=int(m.sum()), mean_diff=float(d.mean()) * 100,
                ci_lo=float(lo) * 100, ci_hi=float(hi) * 100,
                p=float(min(p, 1.0)))


def external_reference(systems, models=("alphafold3", "boltz2", "protenix_v1")):
    """The external collation's own top-1 / oracle, their labels and their pools.

    Only for reading our table next to the published one: their Protenix-v1 ran ~41
    poses per system to our 25, so its oracle is not on our scale.
    """
    d = pd.read_csv(EXT_SCORES, usecols=["model", "pdbid", "seed_number", "sample_number",
                                         "lddt_pli", "rmsd", "iptm"])
    d = d[d.model.isin(models) & d.pdbid.isin(systems)].dropna(subset=["rmsd", "lddt_pli"])
    d["correct"] = (d.rmsd < 2.0) & (d.lddt_pli > 0.8)
    d["pose"] = ("seed-" + d.seed_number.astype(str) + "_sample-"
                 + d.sample_number.astype(str))
    rows = []
    for mod, g in d.groupby("model"):
        per = []
        for _s, gg in g.groupby("pdbid"):
            t = gg[gg.iptm == gg.iptm.max()]
            per.append(dict(n_tied=len(t), n_poses=len(gg),
                            first_row=bool(t.iloc[0].correct),
                            first_pose=bool(t.sort_values("pose").iloc[0].correct),
                            tie_avg=float(t.correct.mean()),
                            tie_best=bool(t.correct.any()),
                            tie_worst=bool(t.correct.all()),
                            oracle=bool(gg.correct.any())))
        p = pd.DataFrame(per)
        rows.append(dict(model=mod, n=len(p), poses_per_system=p.n_poses.mean(),
                         tied_at_max=p.n_tied.mean(),
                         top1_first_row=p.first_row.mean() * 100,
                         top1_first_pose=p.first_pose.mean() * 100,
                         top1_tie_avg=p.tie_avg.mean() * 100,
                         top1_tie_best=p.tie_best.mean() * 100,
                         top1_tie_worst=p.tie_worst.mean() * 100,
                         oracle=p.oracle.mean() * 100))
    return pd.DataFrame(rows)


def wilcoxon(a, b, label):
    """Signed-rank on paired continuous values, with the counts behind it."""
    m = a.notna() & b.notna()
    x, y = a[m].astype(float), b[m].astype(float)
    d = x - y
    win, loss, tie = int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())
    if win + loss == 0:
        return dict(label=label, n=int(m.sum()), win=win, loss=loss, tie=tie,
                    mean_diff=0.0, median_diff=0.0, p=np.nan)
    p = stats.wilcoxon(x, y, zero_method="wilcox").pvalue
    return dict(label=label, n=int(m.sum()), win=win, loss=loss, tie=tie,
                mean_diff=float(d.mean()), median_diff=float(d[d != 0].median()),
                p=float(p))


def mcnemar(a, b, label):
    """Exact McNemar (binomial on the discordant pairs) for a 0/1 outcome."""
    m = a.notna() & b.notna()
    x, y = a[m].astype(bool), b[m].astype(bool)
    n10, n01 = int((x & ~y).sum()), int((~x & y).sum())
    p = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else np.nan
    return dict(label=label, n=int(m.sum()), ours_only=n10, theirs_only=n01,
                net=n10 - n01, rate_diff=float(x.mean() - y.mean()) * 100,
                p=float(p) if n10 + n01 else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--three", default="3method_pf50")
    ap.add_argument("--two", default="audit_af3_boltz2_pf50")
    ap.add_argument("--methods", nargs="+", default=["af3", "boltz2", "protenix_v1"])
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)

    t3 = pd.read_csv(os.path.join(TESTS, f"pipeline_{args.three}.csv")).set_index("system")
    t2 = pd.read_csv(os.path.join(TESTS, f"pipeline_{args.two}.csv")).set_index("system")
    print(f"three-method pools {len(t3)} | two-method pools {len(t2)}")

    lab = load_labels(args.methods)
    iptm = overall_iptm(args.methods)
    print(f"overall ipTM for {len(iptm)} poses")

    base = sorted(set(t3.index) & set(t2.index))
    sm = {m: single_method(m, iptm, lab, set(base)) for m in args.methods}
    for m in args.methods:
        cov = sm[m].n_with_iptm.sum() / max(sm[m].n_poses.sum(), 1)
        print(f"  {m}: {len(sm[m])} systems, ipTM on {cov*100:.1f}% of scored poses, "
              f"{sm[m].n_poses.mean():.1f} scored poses/system")

    single = single_interface_systems()
    # systems where the three caches do not all hold the same molecule: the cross-method
    # SuCOS there is comparing two different ligands. Some are false alarms (a bond-order
    # fallback changes the canonical SMILES without changing the molecule), so this is a
    # robustness row, not the headline.
    mism = set(t3.index[t3.lig_mismatch.fillna(False)]) | \
        set(t2.index[t2.lig_mismatch.fillna(False)])
    sets = [("three-method", set(base)),
            ("single-iface", set(base) & single),
            ("three-method, drop lig-mismatch", set(base) - mism)]

    wide = pd.DataFrame(index=base)
    wide["ours3_model1"] = t3.model1
    wide["ours3_best5"] = t3.best_of_5
    wide["ours3_oracle"] = t3.oracle
    wide["ours2_model1"] = t2.model1
    wide["ours2_best5"] = t2.best_of_5
    wide["ours2_oracle"] = t2.oracle
    for c in ["lddt_model1", "lddt_best_of_5", "lddt_oracle"]:
        wide[f"ours3_{c}"] = t3[c]
        wide[f"ours2_{c}"] = t2[c]
    for m in args.methods:
        for c in ["top1", "top1_exp", "oracle", "lddt_top1", "lddt_top1_exp",
                  "lddt_oracle", "n_tied_at_max"]:
            wide[f"{m}_{c}"] = sm[m][c]
    wide["single_iface"] = [s in single for s in base]
    wide.to_csv(os.path.join(OUTDIR, "per_system.csv"))

    summary, tests = [], []
    for name, keep in sets:
        d = wide[wide.index.isin(keep)]
        print(f"\n================ {name}: n={len(d)} ================")
        rows = [("我们 3 方法池 MODEL 1", "ours3_model1", "ours3_lddt_model1"),
                ("我们 3 方法池 MODEL 1-5 最好", "ours3_best5", "ours3_lddt_best_of_5"),
                ("我们 3 方法池 池内上限", "ours3_oracle", "ours3_lddt_oracle"),
                ("我们 2 方法池 MODEL 1", "ours2_model1", "ours2_lddt_model1"),
                ("我们 2 方法池 MODEL 1-5 最好", "ours2_best5", "ours2_lddt_best_of_5"),
                ("我们 2 方法池 池内上限", "ours2_oracle", "ours2_lddt_oracle")]
        for m in args.methods:
            rows.append((f"单方法 {m}：整体 ipTM top-1（并列取第一个）",
                         f"{m}_top1", f"{m}_lddt_top1"))
            rows.append((f"单方法 {m}：整体 ipTM top-1（并列取平均，更可信）",
                         f"{m}_top1_exp", f"{m}_lddt_top1_exp"))
            rows.append((f"单方法 {m}：自己 25 个的上限", f"{m}_oracle", f"{m}_lddt_oracle"))
        print(f"{'':38s} {'成功率':>8s} {'平均 lDDT':>10s}  n")
        for label, bc, lc in rows:
            v = d[bc].dropna()
            lv = d[lc].dropna() if lc in d else pd.Series(dtype=float)
            print(f"{label:38s} {v.mean()*100:7.1f}% {lv.mean():10.3f}  {len(v)}")
            summary.append(dict(subset=name, n=len(d), row=label,
                                success=float(v.mean()) * 100 if len(v) else None,
                                mean_lddt=float(lv.mean()) if len(lv) else None,
                                n_scored=len(v)))

        tied = {m: d[f"{m}_n_tied_at_max"].mean() for m in args.methods}
        print("\n  并列在 ipTM 最高处的位姿数（平均）: "
              + "  ".join(f"{m} {v:.2f}" for m, v in tied.items()))
        strongest = max(args.methods, key=lambda m: d[f"{m}_top1_exp"].dropna().mean())
        print(f"  最强单方法（按并列取平均的整体 ipTM top-1）= {strongest}")
        pairs = [("ours3_model1", "ours2_model1", "3方法 MODEL 1 vs 2方法 MODEL 1"),
                 ("ours3_model1", f"{strongest}_top1",
                  f"3方法 MODEL 1 vs 最强单方法 {strongest} top-1"),
                 ("ours3_best5", "ours2_best5", "3方法 前5 vs 2方法 前5"),
                 ("ours3_oracle", "ours2_oracle", "3方法 池内上限 vs 2方法 池内上限")]
        print("\n  -- 成功率（McNemar 精确检验）--")
        for a, b, lb in pairs:
            r = mcnemar(d[a], d[b], lb)
            r.update(subset=name, test="mcnemar")
            tests.append(r)
            print(f"    {lb:48s} 差 {r['rate_diff']:+5.1f} 点  "
                  f"我们对/它错 {r['ours_only']:3d}  我们错/它对 {r['theirs_only']:3d}  "
                  f"净 {r['net']:+4d}  p={r['p']:.3g}  (n={r['n']})")
        print("\n  -- 选中位姿的 lDDT-PLI（Wilcoxon 符号秩）--")
        lmap = {"ours3_model1": "ours3_lddt_model1", "ours2_model1": "ours2_lddt_model1",
                "ours3_best5": "ours3_lddt_best_of_5", "ours2_best5": "ours2_lddt_best_of_5",
                "ours3_oracle": "ours3_lddt_oracle", "ours2_oracle": "ours2_lddt_oracle"}
        for m in args.methods:
            lmap[f"{m}_top1"] = f"{m}_lddt_top1"
        for a, b, lb in pairs:
            r = wilcoxon(d[lmap[a]], d[lmap[b]], lb)
            r.update(subset=name, test="wilcoxon")
            tests.append(r)
            print(f"    {lb:48s} 均值差 {r['mean_diff']:+.4f}  中位差 {r['median_diff']:+.4f}  "
                  f"赢 {r['win']:3d} 输 {r['loss']:3d} 平 {r['tie']:3d}  p={r['p']:.3g}")
        print("\n  -- 成功率，对并列取平均的单方法基线（配对 bootstrap，20000 次重采样）--")
        for m in args.methods:
            r = paired_bootstrap(d["ours3_model1"], d[f"{m}_top1_exp"],
                                 f"3方法 MODEL 1 vs {m} 整体 ipTM top-1(并列平均)")
            r.update(subset=name, test="bootstrap")
            tests.append(r)
            print(f"    {r['label']:48s} 差 {r['mean_diff']:+5.1f} 点  "
                  f"95% CI [{r['ci_lo']:+.1f}, {r['ci_hi']:+.1f}]  p={r['p']:.3g}")
        r = paired_bootstrap(d["ours3_model1"], d["ours2_model1"],
                             "3方法 MODEL 1 vs 2方法 MODEL 1")
        r.update(subset=name, test="bootstrap")
        tests.append(r)
        print(f"    {r['label']:48s} 差 {r['mean_diff']:+5.1f} 点  "
              f"95% CI [{r['ci_lo']:+.1f}, {r['ci_hi']:+.1f}]  p={r['p']:.3g}")

    # the published subset, for reading our numbers next to theirs
    pub = set(t2.index) & single
    print(f"\n================ 已发表的 415 子集 (af3∩boltz2∩单界面): n={len(pub)} ===========")
    d = wide[wide.index.isin(pub)]
    print(f"  我们 3 方法池覆盖其中 {len(d)} 个")
    d2 = t2[t2.index.isin(pub)]
    print(f"  我们 2 方法池 MODEL 1 {d2.model1.mean()*100:.1f}%  前5 {d2.best_of_5.mean()*100:.1f}%  "
          f"上限 {d2.oracle.mean()*100:.1f}%  (n={len(d2)})")
    ext = external_reference(pub)
    print("\n  外部收录表（他们的标签、他们的池子、他们自己的整体 ipTM），"
          "按并列如何打破分列:")
    print("   " + ext.round(2).to_string(index=False).replace("\n", "\n   "))
    print("   AF3 的 ipTM 只保留两位小数，415 个体系平均有 9.5 个位姿并列在最高处，"
          "所以它的 top-1 取决于并列怎么打破；\n   已发表的那个数恰好等于最幸运的那种取法。"
          "Boltz-2 和 Protenix-v1 是满精度，基本不并列。")

    pd.DataFrame(summary).to_csv(os.path.join(OUTDIR, "summary.csv"), index=False)
    pd.DataFrame(tests).to_csv(os.path.join(OUTDIR, "tests.csv"), index=False)
    ext.to_csv(os.path.join(OUTDIR, "external_reference_415.csv"), index=False)
    print(f"\nwrote {OUTDIR}/{{per_system,summary,tests,external_reference_415}}.csv")


if __name__ == "__main__":
    main()
