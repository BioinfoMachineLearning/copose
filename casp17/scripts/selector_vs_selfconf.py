"""Our selector vs each method's own confidence ranking, on the CASP16 r1r2 pools.

THE QUESTION
    pool_vs_selection.py showed that adding methods to the pool lifts the ceiling
    (+0.0496 oracle) but almost none of it reaches MODEL 1 (+0.0008). That kills
    "a multi-method pool helps" as a claim. What is still untested on the main
    benchmark is the other half: given a pool, does our consensus/cluster selector
    beat simply trusting the generator's own confidence score?

    Per method, on the identical 50 poses that method contributed to the pool:
      self top-1      the pose that method's own confidence ranks first
      self best-of-5  best ground truth among its own top five
      ours            the same two numbers for our full pipeline restricted to that
                      single method's pool, read from pool_vs_selection.csv (not recomputed)

    Then the four-method pool under our pipeline vs the strongest single method's
    self-ranking.

TWO CONFIDENCE DEFINITIONS, BOTH REPORTED
    pair_iptm      protein-ligand cross-chain ipTM, the metric our prefilter used.
    ranking_score  each method's own published overall score: ranking_score for
                   AF3/Protenix, confidence_score for Boltz-2/SeedFold
                   (confidence_metric_analysis._extract_ranking_score).
    Reporting only pair_iptm would risk crediting our selector for beating a
    deliberately weak baseline.

WHY THE INDEX MAPPING IS THE HARD PART (and how it is verified)
    iptm_all_models.csv records source JSON paths, not the pool's canonical
    {method}_model{N} names. N is the position in the sorted CIF glob over the
    method's inference dirs, so it depends on which dirs were used and in what order.
    The CASP16 r1r2 ensemble configs are absent from the repo, and
    iptm_all_models.csv is missing the boltz2 and af3 r2 halves entirely, so neither
    source states the dir list. It is recovered physically by
    _resolve_r1r2_dirs.py (CA coordinates of each pooled pose's exported receptor vs
    the candidate source CIF; right order 24/24, wrong order 0/24) into
    tests/casp17_retro_gates/r1r2_method_dirs.json.

    This script re-checks the mapping before using it, and refuses to run on any
    (dataset, method) that fails:
      1. every pooled pose must receive a confidence score;
      2. our pair_iptm values must reproduce the pipeline's own iptm_all_models.csv
         value multiset, which independently confirms both the dir list and the
         chain arguments (defaults reproduce it exactly, including the L4000 dimer).

Nothing is written under outputs/.

Usage:
  PYTHONPATH=$PWD python -I casp17/scripts/selector_vs_selfconf.py --workers 32
  PYTHONPATH=$PWD python -I casp17/scripts/selector_vs_selfconf.py --verify-only
"""
import argparse
import collections
import concurrent.futures as cf
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

OUT = os.path.join(ROOT, "tests/casp17_retro_gates")
DIRMAP = os.path.join(OUT, "r1r2_method_dirs.json")
POOLSEL = os.path.join(OUT, "pool_vs_selection.csv")
DATASETS = ["casp16_l1000_r1r2", "casp16_l2000_r1r2",
            "casp16_l3000_r1r2", "casp16_l4000_r1r2"]
METHODS = ["af3", "boltz2", "protenix", "seedfold"]
METRICS = ["pair_iptm", "ranking_score"]
ALL4 = "af3+boltz2+protenix+seedfold"
# Input JSONs give extract_pair_chains_iptm the chain layout. l3000 has none on disk,
# which is also what the pipeline saw; the iptm cross-check below confirms it.
INPUT_BASE = {"casp16_l1000_r1r2": "data/test_cases/casp16_l1000",
              "casp16_l2000_r1r2": "data/test_cases/casp16_l2000_struct",
              "casp16_l3000_r1r2": "",
              "casp16_l4000_r1r2": "data/test_cases/casp16_l4000"}


def input_dir(dataset, method):
    base = INPUT_BASE.get(dataset, "")
    if not base or method == "boltz2":     # boltz2 input is YAML, never used
        return ""
    d = os.path.join(base, f"{method}_inputs")
    return d if os.path.isdir(d) else ""


def sibling_json(method, cif):
    """The confidence file written next to a prediction CIF.

    Needed because confidence_metric_analysis._iter_confidence_jsons has no
    multi-seed (Layout B) branch for boltz2, while _get_ensemble_cif_list does: for
    the r2 half of every boltz2 pool it therefore yields no JSON at all and ~40-48%
    of pooled boltz2 poses come back unscored, even though the confidence JSONs are
    on disk (outputs/boltz2/<ds>_r2/seed_*/.../confidence_B_model_*.json). Walking
    the canonical CIF list and deriving each sibling keeps the index mapping exactly
    as _get_ensemble_cif_list defines it while reaching every pose. The package is
    left untouched -- changing it would alter the production prefilter.
    """
    d, b = os.path.dirname(cif), os.path.basename(cif)
    if method == "boltz2":                       # B_model_7.cif
        return os.path.join(d, f"confidence_{b[:-4]}.json")
    if method == "af3":                          # ..._model.cif
        if b.endswith("_model.cif"):
            return os.path.join(d, b[:-len("_model.cif")] + "_summary_confidences.json")
        return None
    if method == "protenix":                     # L3045_sample_3.cif
        if "_sample_" in b:
            return os.path.join(d, b[:-4].replace("_sample_", "_summary_confidence_sample_")
                                + ".json")
        return None
    if method == "seedfold":                     # L1001_model_41_model_0.cif
        return os.path.join(d, f"confidence_{b[:-4]}.json")
    return None


def scores_from_siblings(metric, method, target, dirs, input_path):
    """{canonical idx: score} over the full canonical CIF list."""
    from casp17_ligand.analysis.confidence_metric_analysis import (
        _extract_ranking_score, extract_pair_chains_iptm)
    from casp17_ligand.analysis.self_ranking_comparison import _get_ensemble_cif_list
    out = {}
    for i, cif in enumerate(_get_ensemble_cif_list(method, target, dirs)):
        jf = sibling_json(method, cif)
        if not jf or not os.path.isfile(jf):
            continue
        try:
            with open(jf) as f:
                data = json.load(f)
            if metric == "pair_iptm":
                v = extract_pair_chains_iptm(data, method, input_path)
            else:
                v = _extract_ranking_score(data, method, input_path)
        except Exception:
            continue
        if v is not None:
            out[i] = float(v)
    return out


def load_dirmap():
    if not os.path.exists(DIRMAP):
        sys.exit(f"missing {DIRMAP} -- run casp17/scripts/_resolve_r1r2_dirs.py first")
    return json.load(open(DIRMAP))


def pool_of(tdir):
    """{method: [canonical idx]} for the poses actually in this target's pool."""
    from casp17_ligand.analysis.evaluate_topn_clusters import parse_ranking_sucos
    out = collections.defaultdict(list)
    for name in parse_ranking_sucos(tdir):
        m, _, i = name.partition("_model")
        if i.isdigit():
            out[m].append(int(i))
    return {m: sorted(v) for m, v in out.items()}


def truth_of(tdir):
    p = os.path.join(tdir, "score_cache_docker.json")
    if not os.path.exists(p):
        return {}
    try:
        raw = json.load(open(p))
    except Exception:
        return {}
    return {k: float(v["lddt_pli"]) for k, v in raw.items()
            if isinstance(v, dict) and v.get("lddt_pli") is not None}


def one_target(job):
    dataset, target, dirmap = job
    tdir = os.path.join("outputs/ensemble_r1r2", dataset, "targets", target)
    pool, truth = pool_of(tdir), truth_of(tdir)
    if not truth:
        return []
    rows = []
    for method in METHODS:
        idxs = pool.get(method)
        if not idxs:
            continue
        dirs = dirmap.get(f"{dataset}|{method}")
        if not dirs:
            continue
        lddt = {i: truth.get(f"{method}_model{i}") for i in idxs}
        n_truth = sum(1 for v in lddt.values() if v is not None)
        ij = input_dir(dataset, method)
        ipath = os.path.join(ij, f"{target}.json") if ij else ""
        if ipath and not os.path.isfile(ipath):
            ipath = ""
        for metric in METRICS:
            try:
                sc = scores_from_siblings(metric, method, target, dirs, ipath)
            except Exception as e:
                rows.append(dict(dataset=dataset, target=target, method=method,
                                 metric=metric, error=str(e)[:90]))
                continue
            inpool = {i: sc[i] for i in idxs if i in sc}
            # descending score, index as a deterministic tie-break
            order = sorted(inpool, key=lambda i: (-inpool[i], i))
            vals = [lddt[i] for i in order if lddt[i] is not None]
            rows.append(dict(
                dataset=dataset, target=target, method=method, metric=metric,
                n_pool=len(idxs), n_scored=len(inpool), n_truth=n_truth,
                self_top1=vals[0] if vals else None,
                self_best5=max(vals[:5]) if vals else None,
                self_top1_model=f"{method}_model{order[0]}" if order else None,
                pool_oracle=max([v for v in lddt.values() if v is not None], default=None),
                error=None))
    return rows


def verify(dirmap, probe_per_dataset=4):
    """Three independent checks per (dataset, method). Returns ok?

      coverage  every pooled pose gets a pair_iptm from the sibling resolver
      vs pkg    where collect_scores also has a value, it must be the same value
                (so the sibling resolver is a strict superset, not a different metric)
      vs csv    the smaller of {our values, iptm_all_models.csv values} must be fully
                contained in the larger. Containment rather than equality because the
                CSV is itself incomplete: it lacks the boltz2 r2 half everywhere and
                the af3 r2 half on l2000/l3000, and carries one extra af3 row per
                target (the flat top-level model the canonical glob excludes).
    """
    from casp17_ligand.analysis.confidence_metric_analysis import collect_scores
    ok = True
    for dataset in DATASETS:
        troot = os.path.join("outputs/ensemble_r1r2", dataset, "targets")
        targets = sorted(os.path.basename(p) for p in glob.glob(os.path.join(troot, "*"))
                         if os.path.isdir(p))
        ipath = os.path.join("outputs/ensemble_r1r2", dataset, "iptm_all_models.csv")
        ref = pd.read_csv(ipath) if os.path.exists(ipath) else None
        print(f"\n=== {dataset}  ({len(targets)} targets)")
        for method in METHODS:
            dirs = dirmap.get(f"{dataset}|{method}")
            if not dirs:
                print(f"  {method:9s} NO DIRS")
                ok = False
                continue
            ij = input_dir(dataset, method)
            miss = cov = 0
            shared = disagree = 0
            olap = tot_mine = tot_ref = 0
            for t in targets[:probe_per_dataset]:
                tdir = os.path.join(troot, t)
                idxs = pool_of(tdir).get(method, [])
                if not idxs:
                    continue
                ipath_in = os.path.join(ij, f"{t}.json") if ij else ""
                if ipath_in and not os.path.isfile(ipath_in):
                    ipath_in = ""
                sc = scores_from_siblings("pair_iptm", method, t, dirs, ipath_in)
                pkg = collect_scores("pair_iptm", method, t, dirs, ij)
                cov += len(idxs)
                miss += sum(1 for i in idxs if i not in sc)
                for i in set(sc) & set(pkg):
                    shared += 1
                    disagree += int(abs(sc[i] - pkg[i]) > 1e-9)
                if ref is not None:
                    r = sorted(np.round(ref[(ref.target == t) & (ref.method == method)]
                                        .pair_iptm.values, 6))
                    m = sorted(round(v, 6) for v in sc.values())
                    cm, cr = collections.Counter(m), collections.Counter(r)
                    olap += sum((cm & cr).values())
                    tot_mine += len(m)
                    tot_ref += len(r)
            cov_ok = (miss == 0)
            pkg_ok = (disagree == 0)
            csv_ok = (tot_mine == 0) or (olap == min(tot_mine, tot_ref))
            good = cov_ok and pkg_ok and csv_ok
            ok &= good
            tag = "OK" if good else ",".join(
                x for x, b in [("COVERAGE", cov_ok), ("VS-PKG", pkg_ok), ("VS-CSV", csv_ok)]
                if not b)
            print(f"  {method:9s} pool {cov:4d} unscored {miss:3d} | vs pkg "
                  f"{shared - disagree}/{shared} agree | vs csv {olap}/"
                  f"{min(tot_mine, tot_ref)} (ours {tot_mine}, csv {tot_ref}) | {tag}"
                  f"  dirs={[os.path.basename(d) for d in dirs]}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="selector_vs_selfconf.csv")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    dirmap = load_dirmap()
    print("MAPPING VERIFICATION (refuses to proceed on failure)")
    if not verify(dirmap):
        sys.exit("\nmapping verification FAILED -- stopping rather than reporting "
                 "numbers built on a misaligned index map")
    print("\nmapping verified.")
    if args.verify_only:
        return

    out_path = os.path.join(OUT, args.out)
    if os.path.exists(out_path) and not args.force:
        sys.exit(f"refusing to overwrite {out_path} (pass --force or --out)")

    jobs = []
    for dataset in DATASETS:
        troot = os.path.join("outputs/ensemble_r1r2", dataset, "targets")
        for p in sorted(glob.glob(os.path.join(troot, "*"))):
            if os.path.isdir(p):
                jobs.append((dataset, os.path.basename(p), dirmap))
    print(f"\n{len(jobs)} targets")

    rows = []
    with cf.ProcessPoolExecutor(args.workers) as ex:
        for n, r in enumerate(ex.map(one_target, jobs, chunksize=1), 1):
            rows.extend(r)
            if n % 40 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)}", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(out_path, index=False)
    print(f"\nwrote {out_path}  ({len(d)} rows)")
    report(d)


def report(d):
    from scipy import stats
    ps = pd.read_csv(POOLSEL)
    ours = {(r.methods, r.target): (r.top1_lddt, r.top5_best, r.oracle)
            for r in ps.itertuples()}

    errs = d[d.error.notna()] if "error" in d else d.iloc[:0]
    if len(errs):
        print(f"\n{len(errs)} rows errored, e.g.:")
        for r in errs.head(3).itertuples():
            print(f"  {r.target}/{r.method}/{r.metric}: {r.error}")

    d = d[d.error.isna()] if "error" in d else d
    for metric in METRICS:
        sub = d[d.metric == metric]
        print("\n" + "=" * 104)
        print(f"自排序依据 = {metric}")
        print("=" * 104)
        print(f"{'方法':10s} {'n':>4s} {'自排序top1':>11s} {'我们top1':>10s} {'差':>8s} "
              f"{'赢/输/平':>14s} {'p':>9s} | {'自best5':>9s} {'我们best5':>10s} "
              f"{'差':>8s} {'p':>9s}")
        print("-" * 104)
        for method in METHODS:
            g = sub[sub.method == method].copy()
            g["ours_top1"] = [ours.get((method, t), (None, None, None))[0] for t in g.target]
            g["ours_best5"] = [ours.get((method, t), (None, None, None))[1] for t in g.target]
            k = g.dropna(subset=["self_top1", "ours_top1", "self_best5", "ours_best5"])
            if k.empty:
                print(f"{method:10s} (no paired data)")
                continue
            a, b = k.ours_top1 - k.self_top1, k.ours_best5 - k.self_best5
            wa = stats.wilcoxon(k.ours_top1, k.self_top1) if (a != 0).any() else None
            wb = stats.wilcoxon(k.ours_best5, k.self_best5) if (b != 0).any() else None
            print(f"{method:10s} {len(k):4d} {k.self_top1.mean():11.4f} "
                  f"{k.ours_top1.mean():10.4f} {a.mean():+8.4f} "
                  f"{f'{(a>1e-9).sum()}/{(a<-1e-9).sum()}/{(a.abs()<=1e-9).sum()}':>14s} "
                  f"{(wa.pvalue if wa else float('nan')):9.3g} | "
                  f"{k.self_best5.mean():9.4f} {k.ours_best5.mean():10.4f} "
                  f"{b.mean():+8.4f} {(wb.pvalue if wb else float('nan')):9.3g}")

        # four-method pool vs the strongest single method's self-ranking
        means = {m: sub[sub.method == m].self_top1.mean() for m in METHODS}
        best_m = max(means, key=lambda m: means[m] if means[m] == means[m] else -1)
        g = sub[sub.method == best_m].copy()
        g["pool4_top1"] = [ours.get((ALL4, t), (None, None, None))[0] for t in g.target]
        g["pool4_best5"] = [ours.get((ALL4, t), (None, None, None))[1] for t in g.target]
        k = g.dropna(subset=["self_top1", "pool4_top1", "self_best5", "pool4_best5"])
        if not k.empty:
            a, b = k.pool4_top1 - k.self_top1, k.pool4_best5 - k.self_best5
            wa = stats.wilcoxon(k.pool4_top1, k.self_top1)
            wb = stats.wilcoxon(k.pool4_best5, k.self_best5)
            print("-" * 104)
            print(f"{'四方法池':10s} {len(k):4d} {k.self_top1.mean():11.4f} "
                  f"{k.pool4_top1.mean():10.4f} {a.mean():+8.4f} "
                  f"{f'{(a>1e-9).sum()}/{(a<-1e-9).sum()}/{(a.abs()<=1e-9).sum()}':>14s} "
                  f"{wa.pvalue:9.3g} | {k.self_best5.mean():9.4f} "
                  f"{k.pool4_best5.mean():10.4f} {b.mean():+8.4f} {wb.pvalue:9.3g}")
            print(f"  (基线 = 最强单方法自排序 = {best_m})")


if __name__ == "__main__":
    main()
