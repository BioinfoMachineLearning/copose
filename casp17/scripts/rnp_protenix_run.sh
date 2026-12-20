#!/bin/bash
# Protenix-v1 (protenix_base_default_v1.0.0, 2021-09-30 cutoff) on the Runs N' Poses
# systems AF3 and Boltz-2 both cover. 5 seeds x 5 samples = 25 models per system, the
# same budget the benchmark gave every other method.
# One system per invocation: the model reload costs ~2 min but a crash then loses one
# system instead of a batch (see the batch core-dump note in AGENTS.md).
set -u
ROOT=/bmlfast/Lyuwei/0.Projects/CASP17_ligand
IN=$ROOT/data/test_cases/runs_n_poses/protenix_v1_inputs
OUT=/bml/Lyuwei/runs_n_poses/protenix_v1_out
GPU=${GPU:-0}
SHARD=${SHARD:-0}       # this worker handles systems where index %% NSHARD == SHARD
NSHARD=${NSHARD:-2}
SEEDS=${SEEDS:-101,102,103,104,105}
NSAMPLE=${NSAMPLE:-5}

mkdir -p "$OUT"
i=-1
for f in "$IN"/*.json; do
  i=$((i+1))
  [ $((i % NSHARD)) -eq "$SHARD" ] || continue
  s=$(basename "$f" .json)
  # 25 cif files means this system is already done
  n=$(find "$OUT/$s" -name '*.cif' 2>/dev/null | wc -l)
  if [ "$n" -ge 25 ]; then continue; fi
  echo "[$(date +%H:%M:%S)] GPU$GPU shard$SHARD -> $s (已有 $n cif)"
  PROTENIX_ROOT_DIR=$ROOT/weights/protenix CUDA_VISIBLE_DEVICES=$GPU \
    conda run --no-capture-output -n protenix protenix pred \
    --input="$f" --out_dir="$OUT/$s" \
    --model_name=protenix_base_default_v1.0.0 \
    --seeds="$SEEDS" --sample=$NSAMPLE \
    --cycle=10 --step=200 --use_msa=true --use_template=false --enable_cache=true \
    > "$OUT/$s.log" 2>&1
  rc=$?
  n=$(find "$OUT/$s" -name '*.cif' 2>/dev/null | wc -l)
  echo "[$(date +%H:%M:%S)]   rc=$rc cif=$n"
done
echo "[$(date +%H:%M:%S)] SHARD $SHARD DONE"
