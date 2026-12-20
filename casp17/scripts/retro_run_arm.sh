#!/bin/bash
# RETRO gate ablation — Stage 1 for one target under one arm. Not a submission tool.
#
#   bash casp17/scripts/retro_run_arm.sh <TARGET> <ARM> [conv_workers=8] [relax_workers=8]
#
# Arms:
#   nogates    relax off, prefilter gates off          (pipeline as it was before 2026-06-17)
#   relaxonly  relax on,  prefilter gates off          (pipeline between 2026-06-17 and 2026-07-06)
#   allgates   relax on,  prefilter gates on           (pipeline today)
# Output: outputs/ensemble_retro/<ARM>/<series>_r1r2/targets/<TARGET>/ — never outputs/ensemble_r1r2/.
# Stage 3 is run per arm afterwards with retro_stage3.py.
set -euo pipefail
TARGET="${1:?target}"; ARM="${2:?arm: nogates|gatesonly|relaxonly|allgates}"
NW="${3:-8}"; RW="${4:-8}"
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
case "$TARGET" in R*) SERIES=casp17_R;; T*) SERIES=casp17_T;; M*) SERIES=casp17_M;; *) echo "bad target"; exit 2;; esac
case "$ARM" in
  nogates)   RELAX=off; PRE=off;;
  relaxonly) RELAX=on;  PRE=off;;
  allgates)  RELAX=on;  PRE=on;;
  gatesonly) RELAX=off; PRE=on;;   # isolates the two prefilter gates; correct control for targets
                                   # submitted before relax existed (T2383, all R before R2387)
  *) echo "bad arm $ARM"; exit 2;;
esac
BASE="outputs/ensemble_retro/${ARM}"
mkdir -p "$BASE/logs"
export OPENMM_CPU_THREADS=1            # workers x threads <= cores; see run_ensemble_r1r2_pipeline.sh
export RELAX_WORKERS="$RW"
# Parallelism comes from processes; stop numpy/BLAS/OpenMP from fanning out hundreds of threads each.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# Production relax ran in the PoseBench env on aster; lily has no PoseBench, FlowDock here carries
# the same stack (OpenMM 8 + OpenFF + AmberTools sqm + PoseBusters 0.2.13). R2387/R2390 are re-run as
# positive controls to check this substitution reproduces the submitted picks.
export RELAX_ENV="${RELAX_ENV:-FlowDock}"
export RETRO_PREFILTER_GATES="$PRE"
if [ "$RELAX" = off ]; then export DISABLE_EARLYSTOP_RELAX=1; else unset DISABLE_EARLYSTOP_RELAX || true; fi
export PYTHONPATH="$PWD"
# Per-target input CSV derived into the retro tree (never written under data/test_cases/).
mkdir -p outputs/ensemble_retro/inputs
INPUT_CSV="outputs/ensemble_retro/inputs/ensemble_inputs_${TARGET}.csv"
FULL_CSV="data/test_cases/${SERIES}/ensemble_inputs.csv"
{ head -1 "$FULL_CSV"; awk -F, -v t="$TARGET" 'NR>1 && $1==t {print; exit}' "$FULL_CSV"; } > "$INPUT_CSV.$$" && mv "$INPUT_CSV.$$" "$INPUT_CSV"
[ "$(wc -l < "$INPUT_CSV")" = 2 ] || { echo "target $TARGET not found in $FULL_CSV"; exit 2; }
echo "[retro] $TARGET arm=$ARM relax=$RELAX prefilter_gates=$PRE -> $BASE/${SERIES}_r1r2  ($(date))"
conda run --no-capture-output -n casp17_ligand python casp17/scripts/retro_stage1.py \
    --config-path="$PWD/configs/model" --config-name="ensemble_generation_r1r2_${SERIES}" num_workers="$NW" \
    input_csv="$INPUT_CSV" \
    ensemble_output_dir="outputs/ensemble_retro/${ARM}/${SERIES}_r1r2" \
    hydra.run.dir="outputs/ensemble_retro/${ARM}/hydra/${TARGET}" \
    > "$BASE/logs/${TARGET}_stage1.log" 2>&1
echo "[retro] $TARGET arm=$ARM stage1 exit=$? ($(date))"
