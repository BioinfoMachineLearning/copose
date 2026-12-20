"""RETRO experiment wrapper around Stage 1 (ensemble_generation.main).

Not used for any submission. Lets the retrospective gate ablation switch the two
prefilter gates off WITHOUT editing production code:
  RETRO_PREFILTER_GATES=off  -> _cif_has_misplaced_atoms / _cif_ligand_has_broken_sp3 always pass
The early-stop relax already has its own switch (DISABLE_EARLYSTOP_RELAX=1).
All other arguments are passed through to Hydra unchanged; always pass
ensemble_output_dir=outputs/ensemble_retro/<arm>/... so nothing under
outputs/ensemble_r1r2/ is touched. See casp17/scripts/retro_run_arm.sh.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import casp17_ligand.models.ensemble_generation as eg  # noqa: E402

if __name__ == "__main__":  # spawn workers re-import this file; never re-run main() in them
    if not any(a.startswith("ensemble_output_dir=outputs/ensemble_retro/") for a in sys.argv[1:]):
        sys.exit("retro_stage1.py refuses to run without ensemble_output_dir=outputs/ensemble_retro/...")

    if os.environ.get("RETRO_PREFILTER_GATES", "on") == "off":
        eg._cif_has_misplaced_atoms = lambda *a, **k: False
        eg._cif_ligand_has_broken_sp3 = lambda *a, **k: False
        print("[retro] prefilter gates (misplaced atoms, sp3) DISABLED", flush=True)
    else:
        print("[retro] prefilter gates (misplaced atoms, sp3) enabled", flush=True)

    eg.main()
