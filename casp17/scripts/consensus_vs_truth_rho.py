import json, os, glob, numpy as np, pandas as pd
from scipy import stats
def gm(pw, hib):
    out={}
    for m,row in pw.items():
        v=np.array([x for k,x in row.items() if k!=m and x is not None],float); v=v[~np.isnan(v)]
        out[m]= (v.mean() if hib else -v.mean()) if v.size else np.nan
    return out
pool=pd.read_csv("tests/casp17_retro_gates/casp17_pool_scored.csv")
truth={}
for t,me,ix,v in zip(pool.target,pool.method,pool.idx,pool.lddt_pli):
    truth.setdefault(t,{})[f"{me}_model{ix}"]=v
rows=[]
for t in ["R2314","R2317","R2318","R2326","R2327","R2329","R2330","R2365","R2390"]:
    td=f"outputs/ensemble_r1r2/casp17_R_r1r2/targets/{t}"
    s=gm(json.load(open(f"{td}/pairwise_sucos_cache.json")),True)
    r=gm(json.load(open(f"tests/casp17_retro_gates/arm_d_rna_rmsd_cache/{t}.json")),False)
    tt=truth[t]
    ms=[m for m in s if m in tt and m in r and tt[m] is not None and not pd.isna(tt[m]) and not pd.isna(r[m])]
    y=[tt[m] for m in ms]
    rows.append(dict(set="CASP17_RNA",target=t,n=len(ms),
        rho_sucos=stats.spearmanr([s[m] for m in ms],y).statistic,
        rho_rmsd=stats.spearmanr([r[m] for m in ms],y).statistic))
for ds in ["casp16_l1000_r1r2","casp16_l2000_r1r2","casp16_l3000_r1r2","casp16_l4000_r1r2"]:
    for td in sorted(glob.glob(f"outputs/ensemble_r1r2/{ds}/targets/*")):
        t=os.path.basename(td)
        sp,rp,scp=f"{td}/pairwise_sucos_cache.json",f"{td}/pairwise_rmsd_cache.json",f"{td}/score_cache_docker.json"
        if not all(os.path.exists(x) for x in (sp,rp,scp)): continue
        s=gm(json.load(open(sp)),True); r=gm(json.load(open(rp)),False)
        raw=json.load(open(scp))
        tt={k:v["lddt_pli"] for k,v in raw.items() if isinstance(v,dict) and v.get("lddt_pli") is not None}
        ms=[m for m in s if m in tt and m in r and not pd.isna(r[m]) and not pd.isna(s[m])]
        if len(ms)<20: continue
        y=[tt[m] for m in ms]
        rows.append(dict(set="CASP16_protein",target=t,n=len(ms),
            rho_sucos=stats.spearmanr([s[m] for m in ms],y).statistic,
            rho_rmsd=stats.spearmanr([r[m] for m in ms],y).statistic))
d=pd.DataFrame(rows)
d.to_csv("tests/casp17_retro_gates/consensus_vs_truth_rho.csv",index=False)
print("=== 共识分 vs 真实 lDDT-PLI 的 Spearman（每靶点在自己池内算）===")
for k,g in d.groupby("set"):
    print(f"\n{k}  (n={len(g)})")
    print(f"  SuCOS 共识: 均值 {g.rho_sucos.mean():+.3f} 中位 {g.rho_sucos.median():+.3f}")
    print(f"  RMSD  共识: 均值 {g.rho_rmsd.mean():+.3f} 中位 {g.rho_rmsd.median():+.3f}")
    diff=(g.rho_rmsd-g.rho_sucos).dropna()
    print(f"  RMSD 更强: {int((diff>0).sum())}/{len(diff)}  平均差 {diff.mean():+.3f}  p={stats.wilcoxon(diff).pvalue:.3g}")
print("\n=== RNA 逐靶点 ===")
print(d[d.set=="CASP17_RNA"][["target","n","rho_sucos","rho_rmsd"]].to_string(index=False,float_format=lambda x:f"{x:+.3f}"))
