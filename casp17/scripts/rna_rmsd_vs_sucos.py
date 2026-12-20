"""Does the CASP17 RNA-ligand pool rank better on RMSD than on SuCOS?

During the competition every RNA target was ranked on pairwise SuCOS, because the
pairwise *RMSD* cache was silently empty: `rmsd_consensus_rank` superposes the two
receptors on `r["CA"]`, RNA residues have no CA, fewer than three anchors means the
pair is skipped, and every RNA entry came out 0.00. Arm D rebuilt those matrices with
a CA -> C1' -> P anchor fallback (tests/casp17_retro_gates/arm_d_rna_rmsd_cache/), so
for the first time the RNA pool can be ranked on distance.

Four arms, same 9 targets, same poses, same ground truth. Only the distance source and
whether clustering runs change:

  A  cluster SuCOS      + consensus SuCOS   = what we submitted
  B  cluster SuCOS      + consensus RMSD    = is the gain from the *score* or the clustering?
  C  cluster RMSD       + consensus RMSD    = full distance mode
  D  no clustering      + consensus RMSD    = MULTICOM_ligand's published rule (arm D)
  E  no clustering      + consensus SuCOS   = control for D, isolates the score from the rule

Clustering, cluster ordering, the PoseBusters + sp3 representative gate and the
five-representative fill all come from `evaluate_topn_clusters.process_target`
unchanged; arms reach in through the same `parse_ranking_sucos` seam
`consensus_knn_scan.py` and `retro_stage3.py` use.

Arm C needs process_target's distance branch, which triggers on `max_ha <= 2` and reads
`pairwise_rmsd_cache.json` from the target dir. Rather than touch the production cache we
build a shadow target dir of symlinks whose only real file is the rebuilt RMSD matrix.

Nothing is written under outputs/.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/rna_rmsd_vs_sucos.py
"""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import casp17_ligand.analysis.evaluate_topn_clusters as etc  # noqa: E402

OUT = os.path.join(ROOT, "tests/casp17_retro_gates")
RNA_RMSD = os.path.join(OUT, "arm_d_rna_rmsd_cache")
SHADOW = os.path.join(OUT, "rna_rmsd_shadow")
POOL_SCORES = os.path.join(OUT, "casp17_pool_scored.csv")
R_DIR = os.path.join(ROOT, "outputs/ensemble_r1r2/casp17_R_r1r2/targets")

MAXCLUST = {"type": "maxclust", "start": 0.80, "max_clusters": 60, "step": 0.05, "floor": 0.30}

TARGETS = ["R2314", "R2317", "R2318", "R2326", "R2327", "R2329", "R2330", "R2365", "R2390"]


def global_mean(pairwise, higher_is_better):
    """{model: mean distance/similarity to every other pose}, mapped so higher = better."""
    out = {}
    for m, row in pairwise.items():
        vals = np.array([v for mb, v in row.items() if mb != m and v is not None], dtype=float)
        vals = vals[~np.isnan(vals)]
        if vals.size == 0:
            out[m] = -1e9 if not higher_is_better else 0.0
            continue
        mu = float(vals.mean())
        out[m] = mu if higher_is_better else -mu
    return out


def truth_table():
    d = pd.read_csv(POOL_SCORES)
    t = {}
    for tg, me, ix, v in zip(d.target, d.method, d.idx, d.lddt_pli):
        t.setdefault(tg, {})[f"{me}_model{ix}"] = v
    return t


def make_shadow(target, target_dir, rmsd_matrix):
    """Symlink farm over target_dir whose pairwise_rmsd_cache.json is the rebuilt matrix."""
    dst = os.path.join(SHADOW, target)
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    for name in os.listdir(target_dir):
        if name == "pairwise_rmsd_cache.json":
            continue
        os.symlink(os.path.join(target_dir, name), os.path.join(dst, name))
    with open(os.path.join(dst, "pairwise_rmsd_cache.json"), "w") as f:
        json.dump(rmsd_matrix, f)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="rna_rmsd_vs_sucos")
    args = ap.parse_args()

    truth = truth_table()
    orig_parse = etc.parse_ranking_sucos
    orig_ha = etc.get_max_heavy_atoms

    rows = []
    for target in TARGETS:
        target_dir = os.path.join(R_DIR, target)
        sucos_path = os.path.join(target_dir, "pairwise_sucos_cache.json")
        rmsd_path = os.path.join(RNA_RMSD, f"{target}.json")
        if not (os.path.exists(sucos_path) and os.path.exists(rmsd_path)):
            print(f"[skip] {target}: missing cache")
            continue
        with open(sucos_path) as f:
            pw_sucos = json.load(f)
        with open(rmsd_path) as f:
            pw_rmsd = json.load(f)
        base_info = orig_parse(target_dir)          # PoseBusters flags only
        tt = truth.get(target, {})

        cons_sucos = global_mean(pw_sucos, higher_is_better=True)
        cons_rmsd = global_mean(pw_rmsd, higher_is_better=False)

        shadow = make_shadow(target, target_dir, pw_rmsd)

        arms = [
            ("A_clustSuCOS_consSuCOS", cons_sucos, target_dir, False, True),
            ("B_clustSuCOS_consRMSD",  cons_rmsd,  target_dir, False, True),
            ("C_clustRMSD_consRMSD",   cons_rmsd,  shadow,     True,  True),
            ("D_noclust_consRMSD",     cons_rmsd,  target_dir, False, False),
            ("E_noclust_consSuCOS",    cons_sucos, target_dir, False, False),
        ]
        for name, cons, tdir, force_distance, do_cluster in arms:
            patched = {m: (cons.get(m, -1e9), pb) for m, (_, pb) in base_info.items()}
            etc.parse_ranking_sucos = lambda _td, _p=patched: dict(_p)
            etc.get_max_heavy_atoms = (lambda _t: 1) if force_distance else orig_ha
            try:
                if do_cluster:
                    res = etc.process_target((tdir, name, MAXCLUST, "consensus_pb"))
                    if res is None:
                        continue
                    reps = [r for r in res["top5_reps"].split(";") if r]
                    extra = dict(n_clusters=res["num_clusters"], threshold=res["threshold"])
                else:
                    # No clustering: rank the whole pool by consensus, PoseBusters-valid first.
                    geom = etc.build_geom_ok(tdir, patched)
                    ok = [(s, m) for m, (s, pb) in patched.items()
                          if pb and geom.get(m, True)]
                    bad = [(s, m) for m, (s, pb) in patched.items()
                           if not (pb and geom.get(m, True))]
                    ok.sort(key=lambda x: x[0], reverse=True)
                    bad.sort(key=lambda x: x[0], reverse=True)
                    reps = [m for _, m in ok + bad][:5]
                    extra = dict(n_clusters=None, threshold=None)
                scored = [tt[r] for r in reps if r in tt]
                rows.append(dict(target=target, arm=name,
                                 top1=reps[0] if reps else "",
                                 top1_lddt=tt.get(reps[0]) if reps else None,
                                 top5_best=max(scored) if scored else None,
                                 n_reps=len(reps), **extra))
            except Exception as e:                                   # noqa: BLE001
                rows.append(dict(target=target, arm=name, error=str(e)[:200]))
            finally:
                etc.parse_ranking_sucos = orig_parse
                etc.get_max_heavy_atoms = orig_ha
        print(f"[done] {target}")

    d = pd.DataFrame(rows)
    long_p = os.path.join(OUT, f"{args.tag}_long.csv")
    d.to_csv(long_p, index=False)
    print(f"\nwrote {long_p}")

    if "top1_lddt" in d:
        piv = d.pivot_table(index="target", columns="arm", values="top1_lddt")
        print("\n=== MODEL 1 lDDT-PLI, 逐靶点 ===")
        print(piv.to_string(float_format=lambda x: f"{x:.3f}"))
        print("\n=== 各臂均值 ===")
        for c in piv.columns:
            p5 = d[d.arm == c].top5_best
            print(f"  {c:26s} MODEL 1 {piv[c].mean():.4f}   交五个中最好 {p5.mean():.4f}   n={piv[c].notna().sum()}")
        base = "A_clustSuCOS_consSuCOS"
        if base in piv:
            print(f"\n=== 相对比赛时那一臂（{base}）逐靶点 ===")
            for c in piv.columns:
                if c == base:
                    continue
                diff = (piv[c] - piv[base]).dropna()
                print(f"  {c:26s} 赢 {int((diff>1e-6).sum()):2d} 输 {int((diff<-1e-6).sum()):2d} "
                      f"平 {int((diff.abs()<=1e-6).sum()):2d}  均值差 {diff.mean():+.4f}  中位差 {diff.median():+.4f}")


if __name__ == "__main__":
    main()
