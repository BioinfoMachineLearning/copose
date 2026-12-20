"""RETRO experiment wrapper around Stage 3 (evaluate_topn_clusters.main).

Not used for any submission. RETRO_REP_SP3=off disables the sp3 check that bars a
pose from representing a cluster, without editing production code. Always pass
--base-dir outputs/ensemble_retro/<arm> so the cluster CSVs of real submissions
(outputs/ensemble_r1r2/cluster_experiment_detail_latest_*.csv) are never overwritten.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import casp17_ligand.analysis.evaluate_topn_clusters as etc  # noqa: E402

if __name__ == "__main__":  # spawn workers re-import this file; never re-run main() in them
    args = sys.argv[1:]
    if "--base-dir" not in args or not args[args.index("--base-dir") + 1].startswith("outputs/ensemble_retro/"):
        sys.exit("retro_stage3.py refuses to run without --base-dir outputs/ensemble_retro/<arm>")

    # RETRO_PREFILTER_SP3_SIM=1 simulates the *prefilter* placement of the sp3 gate (the one
    # that moved T2455's MODEL 1): a collapsed pose is removed from the pool entirely, so it
    # cannot vote for consensus or shape the clusters. The rep-stage gate only bars it from
    # being a cluster's face, which is a much weaker intervention.
    if os.environ.get("RETRO_PREFILTER_SP3_SIM") == "1":
        _orig_parse = etc.parse_ranking_sucos

        def _parse_drop_sp3(target_dir):
            info = _orig_parse(target_dir)
            geom = etc.build_geom_ok(target_dir, info)
            dropped = [m for m in info if not geom.get(m, True)]
            for m in dropped:
                info.pop(m, None)
            if dropped:
                print(f"[retro] {os.path.basename(target_dir)}: prefilter-sim dropped "
                      f"{len(dropped)} sp3-collapsed pose(s) from the pool", flush=True)
            return info

        etc.parse_ranking_sucos = _parse_drop_sp3
        print("[retro] sp3 gate simulated at PREFILTER (poses removed from pool)", flush=True)

    if os.environ.get("RETRO_REP_SP3", "on") == "off":
        etc.build_geom_ok = lambda target_dir, ranking_info: {name: True for name in ranking_info}
        print("[retro] representative-stage sp3 check DISABLED", flush=True)
    else:
        print("[retro] representative-stage sp3 check enabled", flush=True)

    etc.main()
