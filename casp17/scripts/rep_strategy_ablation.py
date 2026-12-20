"""Cluster representative: highest global agreement vs the cluster's geometric centre.

Methods claimed this choice was "worth 0.006--0.012 lDDT" with a TODO conceding the pool
and n were unknown. Measured on the shipped configuration over the CASP16 r1r2 pools it is
worth +0.0031 on the first-choice model (95% CI -0.0038 to +0.0104, 116/86/25, P = 0.068)
and +0.0010 on the best of five (P = 0.83). Neither is significant, so the claim was both
too large and overstated in confidence.

Nothing is written under outputs/.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/rep_strategy_ablation.py
"""
import concurrent.futures as cf, glob, os, sys
import numpy as np, pandas as pd
from scipy import stats
ROOT = "/bmlfast/Lyuwei/0.Projects/CASP17_ligand"
sys.path.insert(0, ROOT); os.chdir(ROOT)
import casp17_ligand.analysis.evaluate_topn_clusters as etc

CFG = {"type": "maxclust", "start": 0.80, "max_clusters": 60, "step": 0.05, "floor": 0.30}
DS = ["casp16_l1000_r1r2", "casp16_l2000_r1r2", "casp16_l3000_r1r2", "casp16_l4000_r1r2"]

def run(job):
    strat, td = job
    try:
        r = etc.process_target((td, "mc60", CFG, strat))
    except Exception:
        return None
    if r is None: return None
    return dict(strategy=strat, target=os.path.basename(td),
                model1=r.get("top1_lddt"), best5=r.get("top5_best_lddt"))

tds = []
for d in DS:
    tds += sorted(glob.glob(os.path.join("outputs/ensemble_r1r2", d, "targets", "*")))
jobs = [(s, t) for s in ("consensus_pb", "center") for t in tds]
rows = []
with cf.ProcessPoolExecutor(max_workers=32) as ex:
    for r in ex.map(run, jobs):
        if r: rows.append(r)
d = pd.DataFrame(rows)
piv = {k: g.set_index("target") for k, g in d.groupby("strategy")}
common = sorted(set(piv["consensus_pb"].index) & set(piv["center"].index))
A, B = piv["consensus_pb"].loc[common], piv["center"].loc[common]
rng = np.random.default_rng(20261210)
out = []
for col in ("model1", "best5"):
    a, b = A[col].astype(float).values, B[col].astype(float).values
    diff = a - b; diff = diff[~np.isnan(diff)]; n = len(diff)
    boot = diff[rng.integers(0, n, size=(10000, n))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    try: p = stats.wilcoxon(diff).pvalue
    except ValueError: p = 1.0
    out.append(dict(metric=col, n=n, consensus=round(np.nanmean(a),4),
        center=round(np.nanmean(b),4), mean_diff=round(diff.mean(),4),
        ci_lo=round(lo,4), ci_hi=round(hi,4), median_diff=round(np.median(diff),4),
        win=int((diff>1e-9).sum()), lose=int((diff<-1e-9).sum()),
        tie=int((abs(diff)<=1e-9).sum()), wilcoxon_p=float(f"{p:.3g}")))
t = pd.DataFrame(out)
print(t.to_string(index=False))
t.to_csv("tests/casp17_retro_gates/rep_strategy_paired.csv", index=False)
print("\n写出 rep_strategy_paired.csv")
