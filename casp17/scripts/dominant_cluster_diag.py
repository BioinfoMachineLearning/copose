"""共识能不能帮上忙，取决于池子里的错是"各错各的"还是"一起错到同一个地方"。
对每个靶点量三件事：
  dom_frac   最大的那个构象簇占池子的比例（簇用生产的 Butina 设置，SuCOS 相似度）
  dom_lddt   最大簇的代表位姿的真实 lDDT-PLI
  oracle_in_dom  池子里最准的那个位姿是否落在最大簇里
"""
import json, os, glob, sys, numpy as np, pandas as pd
sys.path.insert(0,"."); os.chdir(".")
import casp17_ligand.analysis.evaluate_topn_clusters as etc
MC={"type":"maxclust","start":0.80,"max_clusters":60,"step":0.05,"floor":0.30}

def one(td, truth, label):
    sp=f"{td}/pairwise_sucos_cache.json"
    if not os.path.exists(sp): return None
    pw=json.load(open(sp)); models=list(pw)
    tt={m:truth[m] for m in models if m in truth and truth[m] is not None and not pd.isna(truth[m])}
    if len(tt)<20: return None
    th=MC["start"]; cl=etc.butina_cluster(models,pw,th,mode="similarity")
    while len(cl)>MC["max_clusters"] and th>MC["floor"]:
        th-=MC["step"]; cl=etc.butina_cluster(models,pw,th,mode="similarity")
    cl=sorted(cl,key=lambda c:len(c['members']),reverse=True)
    dom=cl[0]['members']
    best=max(tt,key=tt.get)
    dom_scored=[tt[m] for m in dom if m in tt]
    # 方法构成：最大簇里有几个方法
    meth=lambda m:m.split("_model")[0]
    return dict(set=label,target=os.path.basename(td),n=len(models),n_clusters=len(cl),
        dom_frac=len(dom)/len(models),
        dom_mean_lddt=float(np.mean(dom_scored)) if dom_scored else None,
        dom_best_lddt=float(np.max(dom_scored)) if dom_scored else None,
        oracle_lddt=tt[best], oracle_in_dom=best in dom,
        n_methods_pool=len({meth(m) for m in models}),
        n_methods_dom=len({meth(m) for m in dom}))
rows=[]
pool=pd.read_csv("tests/casp17_retro_gates/casp17_pool_scored.csv")
tr={}
for t,me,ix,v in zip(pool.target,pool.method,pool.idx,pool.lddt_pli): tr.setdefault(t,{})[f"{me}_model{ix}"]=v
for sub,lab in [("casp17_R_r1r2","CASP17_RNA"),("casp17_T_r1r2","CASP17_protein")]:
    for td in sorted(glob.glob(f"outputs/ensemble_r1r2/{sub}/targets/*")):
        t=os.path.basename(td)
        if t not in tr: continue
        r=one(td,tr[t],lab)
        if r: rows.append(r)
for ds in ["casp16_l1000_r1r2","casp16_l2000_r1r2","casp16_l3000_r1r2","casp16_l4000_r1r2"]:
    for td in sorted(glob.glob(f"outputs/ensemble_r1r2/{ds}/targets/*")):
        scp=f"{td}/score_cache_docker.json"
        if not os.path.exists(scp): continue
        raw=json.load(open(scp))
        tt={k:v["lddt_pli"] for k,v in raw.items() if isinstance(v,dict) and v.get("lddt_pli") is not None}
        r=one(td,tt,"CASP16_protein")
        if r: rows.append(r)
d=pd.DataFrame(rows); d.to_csv("tests/casp17_retro_gates/dominant_cluster_diag.csv",index=False)
print("=== 最大构象簇的性质 ===")
for k,g in d.groupby("set"):
    print(f"\n{k}  n={len(g)}")
    print(f"  最大簇占池子比例      均值 {g.dom_frac.mean():.1%}  中位 {g.dom_frac.median():.1%}")
    print(f"  簇数                  中位 {g.n_clusters.median():.0f}")
    print(f"  最大簇成员平均 lDDT   {g.dom_mean_lddt.mean():.3f}")
    print(f"  池内最优 lDDT         {g.oracle_lddt.mean():.3f}")
    print(f"  最优位姿落在最大簇里  {g.oracle_in_dom.mean():.1%}")
    print(f"  最大簇里的方法数      中位 {g.n_methods_dom.median():.0f} / 池内 {g.n_methods_pool.median():.0f}")
