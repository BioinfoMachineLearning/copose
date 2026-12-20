# CASP17_ligand

Official implementation of **MULTICOM_Ligand** for *Multi-predictor structural consensus with PIoU-SuCOS and adaptive clustering for protein–ligand pose selection in CASP17*.

This repository provides a training-free, multi-predictor pose-selection pipeline that pools structures from independent co-folding models—**AlphaFold3**, **Boltz-2**, **Protenix-v1**, and **SeedFold** (web server)—applies confidence pre-filtering and geometry checks, scores pairwise structural agreement with **PIoU-SuCOS**, groups poses via **adaptive Butina clustering**, and exports PoseBusters-validated cluster representatives as the top-five predictions.

## Method Overview

1. **Multi-predictor pose generation**: Generate independent pose ensembles from multiple co-folding models (100 poses per model on CASP15, CASP16, and CASP17; 25 poses per model on Runs N' Poses).
2. **Confidence pre-filter & geometry gates**: Retain the top 50% of poses per model by `pair_iptm`, skipping structures with detached polymer heavy atoms (`> 2.5 Å` from nearest same-residue heavy neighbor) or linearized ligand $sp^3$ centers (bond angle `> 150°`).
3. **Pairwise PIoU-SuCOS agreement**: Score every pair $(i, j)$ in the pooled ensemble by multiplying binding-site residue intersection-over-union ($\mathrm{IoU}$ over receptor residues within `6 Å` of the ligand) by Open3DAlign-superposed ligand SuCOS shape-and-pharmacophore overlap, invariant to ligand atom ordering and global receptor superposition.
4. **Adaptive Butina clustering**: Cluster directly on pairwise PIoU-SuCOS starting at cutoff `0.80`, lowering in `0.05` steps (floor `0.30`) while `> 60` clusters remain and raising if `< 5` clusters form.
5. **Representative selection**: Rank clusters by size (breaking ties by highest global agreement) and select the highest-agreement PoseBusters-valid pose from each of the top five clusters (falling back to the highest-agreement member with a flag if none pass).

## Benchmark Summary

| Benchmark | Scope | Protocol | PIoU-SuCOS Consensus | Reference / Single-Model Best |
| :--- | :--- | :--- | :--- | :--- |
| **CASP16** | 227 complexes (4 targets) | 4 models (200 pooled poses) | **0.825** M1 / **0.886** B5 mean lDDT-PLI | 0.817 M1 / 0.845 B5 (AF3); 0.815 B5 (`MULTICOM_ligand` rule) |
| **CASP15** | 18 complexes (11 targets) | 3–4 models (150–200 pooled poses) | **0.795** M1 / **0.844** B5 mean lDDT-PLI | 0.771 M1 / 0.786 B5 (Protenix-v1); 0.776 M1 / 0.822 B5 (Clustered RMSD) |
| **Runs N' Poses** | 868 post-cutoff complexes | 3 open-weights models (39 pooled poses) | **76.7%** M1 success (lDDT-PLI > 0.8 & RMSD < 2 Å) | 73.1% AF3, 71.1% Protenix-v1, 69.7% Boltz-2 (`+3.6` to `+7.0` pp) |
| **CASP17 (blind)** | 9 protein–ligand / 20 incidental / 119 combined PL | Official `MULTICOM_Ligand` submission | **#1 B5** (0.746 PL; 0.517 all 20); **#5 M1** (0.645 PL; 0.405 all 20); **tied #2** across all 119 PL targets (0.48) | — |

## Requirements

Each co-folding model runs in its own isolated environment; this package orchestrates input preparation, inference dispatch, consensus clustering, validation, and analysis.

```bash
conda create -n casp17_ligand python=3.10
conda activate casp17_ligand
conda install -c conda-forge pymol-open-source   # pip has no working build
pip install -e .
```

External inference dependencies (installed separately):

- **Boltz-2** and **Protenix-v1** in their own conda environments (`boltz`, `protenix`); `casp17_ligand/utils/env_utils.py` resolves executables via `conda info --base`.
- **AlphaFold3** as a Docker image, with databases and model weights obtained from [google-deepmind/alphafold3](https://github.com/google-deepmind/alphafold3).
- **PoseBench** environment (optional) if running OpenMM relaxation via `casp17_ligand/utils/relax_pose.py` or `casp17_ligand/utils/minimal_relax.py`.

Copy `env.example` to `.env` and set local paths for databases, weights, and CASP group ID:

```bash
cp env.example .env
set -a; source .env; set +a
```

`CASP_GROUP_ID` has no default—submission scripts refuse to guess to prevent misfiled group codes.

Boltz-2 downloads its own weights on first run; `bash scripts/setup_weights.sh` links them into `weights/boltz/`. Protenix expects its checkpoints under `weights/protenix/` (override with `protenix_root_dir` in the model config).

## Running One Target End to End

A target needs two files from the Prediction Center (sequence and ligand SMILES) and one row in `ensemble_inputs.csv`.

```bash
TGT=T2409
SERIES=CASP17_T

mkdir -p data/casp17_data/sequences/$SERIES data/casp17_data/smiles/$SERIES

# Sequence (verify view=sequence against view=all before running)
curl -s "https://predictioncenter.org/casp17/target.cgi?target=$TGT&view=sequence" \
  > data/casp17_data/sequences/$SERIES/$TGT.txt

# Ligand SMILES (tab-separated: ID, Name, SMILES, Task)
curl -s "https://predictioncenter.org/download_area/CASP17/extra_experiments/ligands/$TGT.smiles.txt" \
  > data/casp17_data/smiles/$SERIES/$TGT.tsv
```

Add one row to `data/test_cases/casp17_T/ensemble_inputs.csv`:

```csv
target,entity_type,protein_sequence,ligand_name,ligand_smiles,experimental_affinity,notes
T2409,protein,MNTSGLGWMSATEMAAQ...,U04,CCOC(=O)NC1=CC=CC=C1,,472 aa amidase
```

RNA targets use `rna_sequence` in place of `protein_sequence`, `entity_type=rna`, and `CASP17_R`.

```bash
# 1. Prepare per-method inputs (YAML for Boltz-2, JSON for AF3 and Protenix)
python casp17_ligand/data/boltz2_input_preparation.py   --config-name boltz2_input_preparation_casp17_T
python casp17_ligand/data/af3_input_preparation.py      --config-name af3_input_preparation_casp17_T
python casp17_ligand/data/protenix_input_preparation.py --config-name protenix_input_preparation_casp17_T

# 2. Run inference: 2 rounds x 50 models per method
bash casp17/scripts/run_local_pipeline_T.sh $TGT        # Boltz-2 + Protenix
bash casp17/scripts/run_af3_casp17_T.sh $TGT            # AlphaFold3 (MSA once, then r1 & r2)

# 3. Pre-filter, geometry-gate, PIoU-SuCOS cluster, and rank
bash scripts/run_ensemble_r1r2_pipeline.sh $TGT 16 --yes

# 4. Export CASP LG submission files
python casp17/scripts/generate_submission.py \
  --cluster-csv outputs/ensemble_r1r2/cluster_experiment_detail_latest_$TGT.csv \
  --output-dir casp17/submissions/casp17_T \
  --smiles-dir data/casp17_data/smiles/CASP17_T
```

Step 2 defaults to the AF3 image `alphafold3-3.0.3_casp17` (override via `AF3_IMAGE`). RNA targets use `run_local_pipeline_R.sh` and `run_protenix_rna_dualckpt.sh`.

Multi-chain complexes (the `M` series) use hand-written input templates (`data/test_cases/casp17_M/boltz2_inputs/M2415_input.yaml` and corresponding Protenix JSON), validated with `python casp17/scripts/verify_target_inputs.py`, and executed via `run_boltz2_r1r2_casp17_M.sh` and `run_protenix_dualckpt_casp17_M.sh`.

For visual inspection of the top-five representatives aligned on the receptor in PyMOL:

```bash
python casp17_ligand/analysis/generate_alignment_zips.py --targets $TGT
```

## Reproducing Paper Analyses & Figures

Benchmark ablation, statistical comparison, and figure-generation scripts live under `casp17/scripts/`:

- **CASP16 & CASP15 ablations and baselines**: `arm_d_multicom_baseline.py`, `audit_casp16_rmsd_atomorder.py`, `casp15_r1r2_table1_baselines.py`, `prefilter_ablation_and_ci.py`, `pooled_confidence_baseline.py`, `retro_noclust_ablation.py`, `rep_strategy_ablation.py`, `threshold_policy_scan.py`, `retro_sp3_scan_casp16.py`, `retro_gate_census.py`.
- **Mechanistic & boundary analyses**: `consensus_vs_truth_rho.py`, `casp16_iptm_within_method.py`, `method_error_correlation.py`, `dominant_cluster_diag.py`, `pool_vs_selection.py`, `selector_vs_selfconf.py`, `rna_rmsd_vs_sucos.py`.
- **Runs N' Poses (868 complexes)**: `rnp_protenix_prep.py`, `rnp_protenix_run.sh`, `rnp_protenix_v1_link.py`, `rnp_3method_compare.py`, `rnp_pooled_confidence.py`, `rnp_core_score.py`, `rnp_homogeneity.py`, `rnp_posebusters.py`.
- **Figures**: `make_paper_figures.py` (generates vector figures Fig. 1–4 from saved CSVs).

Run unit tests with:

```bash
pytest scripts/tests/
```

## Repository Layout

```
casp17_ligand/       core Python package (input prep, inference dispatch, PIoU-SuCOS ensemble, analysis)
casp17/scripts/      inference drivers, CASP submission/validation tools, and paper ablation/figure scripts
scripts/             end-to-end ensemble runner, weight symlink helper
scripts/tests/       unit tests (pytest)
configs/             Hydra configs for CASP15, CASP16, and CASP17 datasets
data/test_cases/     per-target input manifests (CSV/TSV) and M-series templates
```

## Upstream Checkouts

We executed upstream predictors from their own checkouts rather than vendoring them:

| Method / Tool | Repository | Commit |
| :--- | :--- | :--- |
| AlphaFold3 | `google-deepmind/alphafold3` | `4ca8a65` |
| Boltz-2 | `jwohlwend/boltz` | `cb04aec` |
| Protenix | `bytedance/Protenix` | `21c0b8b` |
| PoseBench | `BioinfoMachineLearning/PoseBench` | `c5d728d` |
| RTMScore | `sc8668/RTMScore` | `3280de1` |

`casp17/scripts/LG_validation.py` is the CASP organizers' format checker, adapted to accept receptor records and read paths from environment variables.
