# CoPose

**Multi-predictor structural consensus with PIoU-SuCOS and adaptive clustering for protein–ligand pose selection**

`CoPose` is a **training-free, model-agnostic pose-selection framework** for biomolecular–ligand co-folding. Instead of trusting any single co-folding model's self-reported confidence score, it pools candidate complexes from independent predictors (**AlphaFold3**, **Boltz-2**, **Protenix-v1**, and **SeedFold**), filters physically defective geometries, scores pairwise pose agreement with **PIoU-SuCOS** (pocket residue overlap $\times$ ligand 3D shape/pharmacophore overlap), and selects **PoseBusters-validated** representatives from the five largest **adaptive Butina clusters**.

---

## Key Results of CoPose (under predictor name MULTICOM_ligand) in CASP17 Blind Benchmark and Assessment

> **Quick metric guide**
> - **lDDT-PLI** (0–1, higher is better): local distance difference test for protein–ligand interfaces (official CASP accuracy metric).
> - **Top-1 (MODEL 1)**: accuracy of the single highest-ranked model submitted for each target.
> - **Best-of-5**: accuracy of the best model among the five submitted candidates for each target.

### Official CASP17 Blind Evaluation (`MULTICOM_Ligand`, Group 531)

- **#1 overall in Best-of-5 accuracy** on CASP17 incidental protein–ligand targets (**0.746** mean lDDT-PLI across 9 official targets) and **#1 overall** across all 20 CASP17 incidental ligand targets (**0.517** across protein, RNA, and hybrid complexes).
- **Tied #2 overall** across all **119 official CASP17 protein–ligand targets** combining incidental complexes and Stage 2 pharmaceutical fragment series (L01 + L02; **0.48** mean lDDT-PLI; **#3** on L01 at **0.50**).
- **#5 overall in Top-1 (MODEL 1) accuracy** on both CASP17 incidental protein–ligand targets (**0.645**) and all 20 incidental targets (**0.405**).

### Summary Across All Four Benchmarks

| Benchmark | Evaluation Scope | Candidate Pool | **PIoU-SuCOS Consensus (Ours)** | Strongest Single Model / Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **CASP17 (blind)** | 9 official protein–ligand targets | 4 models (200 pooled poses) | **#1 Best-of-5 (0.746)** / **#5 Top-1 (0.645)** | Official multi-group blind leaderboard |
| **CASP17 (blind, all tracks)** | 20 incidental targets / 119 combined PL targets | 4 models (200 pooled poses) | **#1 Best-of-5 (0.517)** on 20; **tied #2 (0.48)** on 119 PL | Official CASP17 ligand assessment |
| **CASP16** | 227 complexes across 4 pharmaceutical targets | 4 models (200 pooled poses) | **0.825 Top-1** / **0.886 Best-of-5** mean lDDT-PLI | 0.817 Top-1 / 0.845 Best-of-5 (AlphaFold3); 0.815 Best-of-5 (CASP16 `MULTICOM_ligand` rule) |
| **CASP15** | 18 diverse complexes across 11 targets | 3–4 models (150–200 pooled poses) | **0.795 Top-1** / **0.844 Best-of-5** mean lDDT-PLI | 0.771 Top-1 / 0.786 Best-of-5 (Protenix-v1); 0.776 / 0.822 (Clustered RMSD) |
| **Runs N' Poses** | 868 post-cutoff protein–ligand complexes | 3 open-weights models (39 pooled poses) | **76.7% Top-1 success** (lDDT-PLI > 0.8 & RMSD < 2 Å) | 73.1% AlphaFold3, 71.1% Protenix-v1, 69.7% Boltz-2 (**+3.6 to +7.0 pp**, $P \le 7.5 \times 10^{-5}$) |

---

## How the Pipeline Works

```text
  AlphaFold3 (100)   Boltz-2 (100)   Protenix-v1 (100)   SeedFold (100)
          \               |                 |                 /
           v              v                 v                v
   [1] Per-model top-50% pre-filter by interface ipTM (pair_iptm)
       + Geometry gates (skip detached heavy atoms > 2.5 A & sp3 angles > 150 deg)
                                  |
                                  v
   [2] Pairwise PIoU-SuCOS structural agreement (200 x 200 matrix)
       a(i, j) = Pocket_IoU(6 A receptor residues) x Open3DAlign SuCOS(ligand i, j)
                                  |
                                  v
   [3] Adaptive Butina clustering
       Start cutoff = 0.80 -> step -0.05 (floor 0.30) until <= 60 clusters;
       raise if < 5 clusters form
                                  |
                                  v
   [4] Rank top 5 clusters by size -> pick highest-agreement PoseBusters-valid pose
       -> Output MODEL 1 .. MODEL 5
```

- **Why PIoU-SuCOS?** Ligand-only superposition ignores whether two poses occupy the same binding pocket, while global receptor superposition + RMSD breaks on flexible/multi-chain targets or mismatched atom orders. Multiplying pocket residue IoU (`6 Å` cutoff) by Open3DAlign-superposed ligand SuCOS makes pairwise comparison invariant to atom ordering, chain order, and global receptor placement.
- **Why adaptive clustering?** Fixed similarity cutoffs shatter flexible large-ligand pools into dozens of singletons. Stepping the Butina threshold down until $\le 60$ clusters remain preserves multi-predictor consensus basins across ligands of all sizes without extra tuning.

---

## Installation & Quickstart (Verified Clean Environment)

The orchestration and consensus package runs in a lightweight conda environment (`Python 3.10`). Individual co-folding models stay in their own isolated environments or containers and are only needed if you generate new poses from scratch.

```bash
git clone https://github.com/BioinfoMachineLearning/CASP17_ligand.git
cd CASP17_ligand

conda create -n casp17_ligand -c conda-forge python=3.10 pymol-open-source -y
conda activate casp17_ligand
pip install -e ".[dev]"
```

### Verify Your Installation Immediately (No GPU or Databases Needed)

Run the bundled unit test suite against the included `L1001` protein–ligand poses:

```bash
pytest scripts/tests/
```

You can also run **PIoU-SuCOS scoring**, the **$sp^3$ geometry gate**, **PoseBusters validation**, and **Butina clustering** directly on the bundled example complex:

```python
import pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem
from posebusters import PoseBusters
from casp17_ligand.utils.pocket_metrics import pocket_align_complex_to_reference, read_ligand_positions
from casp17_ligand.analysis.evaluate_topn_clusters import check_sp3_geometry, butina_cluster

# Bundled CASP16 L1001 example poses
smi = pd.read_csv("data/test_cases/casp16_l1000/ensemble_inputs.csv").query("target == 'L1001'")["ligand_smiles"].iloc[0]
d = Path("data/test_cases/casp16_l1000/ensemble_outputs/L1001/cif_converted")
pdb0, sdf0 = str(d / "L1001_model_0_protein.pdb"), str(d / "L1001_model_0_ligand.sdf")
pdb1, sdf1 = str(d / "L1001_model_1_protein.pdb"), str(d / "L1001_model_1_ligand.sdf")

# 1. Restore canonical bond orders from SMILES
mol0 = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(smi), Chem.MolFromMolFile(sdf0, sanitize=False))
Chem.SanitizeMol(mol0)
w = Chem.SDWriter("/tmp/l1001_m0_fixed.sdf"); w.write(mol0); w.close()

# 2. Pairwise PIoU-SuCOS agreement + geometry & physical validity checks
res = pocket_align_complex_to_reference(pdb0, "/tmp/l1001_m0_fixed.sdf", pdb1, sdf1, read_ligand_positions(sdf1))
ok_sp3, max_angle = check_sp3_geometry(mol0)
pb_df = PoseBusters(config="dock").bust(["/tmp/l1001_m0_fixed.sdf"], None, pdb0)
pb_pass = bool(pb_df.select_dtypes(include="bool").all(axis=1).iloc[0])

# 3. Butina clustering on pairwise PIoU-SuCOS similarity
pairwise = {"m0": {"m1": res["p_sucos"]}, "m1": {"m0": res["p_sucos"]}}
clusters = butina_cluster(["m0", "m1"], pairwise, threshold=0.80)
print(f"PIoU-SuCOS={res['p_sucos']:.4f} | pocket IoU={res['pocket_iou']:.4f} | SuCOS={res['l_sucos']:.4f}")
print(f"sp3 gate pass={ok_sp3} (max angle={max_angle:.1f} deg) | PoseBusters pass={pb_pass}")
print(f"Clusters @ 0.80: {clusters}")
```

---

## Running the Full Multi-Predictor Pipeline

### External Predictor Environments (For Generating New Poses)

Install the co-folding models you want to pool in their own environments:

- **Boltz-2** (`boltz` conda env) and **Protenix-v1** (`protenix` conda env): auto-detected via `conda info --base` in `casp17_ligand/utils/env_utils.py`.
- **AlphaFold3** (Docker image + databases + weights from [google-deepmind/alphafold3](https://github.com/google-deepmind/alphafold3)).
- **PoseBench** conda env *(optional)*: only needed if enabling OpenMM relaxation (`casp17_ligand/utils/relax_pose.py`); benchmark ablations run without relaxation (`DISABLE_EARLYSTOP_RELAX=1`).

Configure local database/weight paths and (for CASP submission) group ID:

```bash
cp env.example .env
# Edit .env with your AF3_DB_DIR, AF3_WEIGHTS_DIR, and (optionally) CASP_GROUP_ID
set -a; source .env; set +a

# Link Boltz-2 weights into weights/boltz/
bash scripts/setup_weights.sh
```

### End-to-End Example on One Target (`T2409`)

Each target requires a FASTA sequence file, a tab-separated ligand SMILES file (`ID`, `Name`, `SMILES`, `Task`), and one row in `data/test_cases/<dataset>/ensemble_inputs.csv`:

```bash
TGT=T2409
SERIES=CASP17_T

mkdir -p data/casp17_data/sequences/$SERIES data/casp17_data/smiles/$SERIES

# Fetch sequence and ligand SMILES from CASP17 Prediction Center
curl -s "https://predictioncenter.org/casp17/target.cgi?target=$TGT&view=sequence" \
  > data/casp17_data/sequences/$SERIES/$TGT.txt
curl -s "https://predictioncenter.org/download_area/CASP17/extra_experiments/ligands/$TGT.smiles.txt" \
  > data/casp17_data/smiles/$SERIES/$TGT.tsv
```

Then run the four stages:

```bash
# 1. Generate per-method inputs (Boltz-2 YAML, AlphaFold3 JSON, Protenix JSON)
python casp17_ligand/data/boltz2_input_preparation.py   --config-name boltz2_input_preparation_casp17_T
python casp17_ligand/data/af3_input_preparation.py      --config-name af3_input_preparation_casp17_T
python casp17_ligand/data/protenix_input_preparation.py --config-name protenix_input_preparation_casp17_T

# 2. Run multi-predictor inference (2 rounds x 50 models per predictor)
bash casp17/scripts/run_local_pipeline_T.sh $TGT        # Boltz-2 + Protenix-v1
bash casp17/scripts/run_af3_casp17_T.sh $TGT            # AlphaFold3 (MSA once, then r1 & r2)

# 3. Pre-filter, geometry-gate, compute PIoU-SuCOS, adaptively cluster, and rank top 5
bash scripts/run_ensemble_r1r2_pipeline.sh $TGT 16 --yes

# 4. (Optional) Export CASP LG submission files & PyMOL visual inspection bundle
python casp17/scripts/generate_submission.py \
  --cluster-csv outputs/ensemble_r1r2/cluster_experiment_detail_latest_$TGT.csv \
  --output-dir casp17/submissions/casp17_T \
  --smiles-dir data/casp17_data/smiles/CASP17_T
python casp17_ligand/analysis/generate_alignment_zips.py --targets $TGT
```

- **RNA–ligand targets (`R` series)**: use `boltz2/af3/protenix_input_preparation_casp17_R`, `run_local_pipeline_R.sh`, and `run_protenix_rna_dualckpt.sh`.
- **Multi-chain hybrid complexes (`M` series)**: adapt the templates in `data/test_cases/casp17_M/` (`M2415_input.yaml` and `M2415.json`), validate cross-method consistency with `python casp17/scripts/verify_target_inputs.py`, and run `run_boltz2_r1r2_casp17_M.sh` and `run_protenix_dualckpt_casp17_M.sh`.

---

## Repository Structure

```text
CASP17_ligand/
├── casp17_ligand/
│   ├── data/            Input preparation for AlphaFold3, Boltz-2, and Protenix-v1
│   ├── models/          Predictor dispatchers + core PIoU-SuCOS ensemble & ranking engine
│   ├── analysis/        Adaptive Butina clustering, sp3 geometry gate, evaluation & PyMOL export
│   └── utils/           PIoU-SuCOS metrics, structure I/O, chemistry & PoseBusters utilities
├── configs/             Hydra configs for CASP15, CASP16, and CASP17 datasets
├── scripts/
│   ├── run_ensemble_r1r2_pipeline.sh   End-to-end ensemble & clustering entry point
│   ├── setup_weights.sh                Weight symlink helper
│   └── tests/                          Unit tests (pytest)
├── casp17/scripts/      CASP17 inference drivers, input verifier, and LG submission validator
├── data/test_cases/     Target manifests (CASP15, CASP16, CASP17) and L1001 quickstart fixture
├── env.example          Environment variable template
└── setup.py             Package metadata and dependencies
```

> **Benchmark data archive**: Full multi-predictor pose pools, pairwise agreement caches, per-complex score tables, and retrospective ablation scripts from the manuscript will be archived with a permanent DOI upon publication.

---

## Upstream Versions Used in Benchmarks

| Method / Tool | Repository | Commit |
| :--- | :--- | :--- |
| AlphaFold3 | `google-deepmind/alphafold3` | `4ca8a65` |
| Boltz-2 | `jwohlwend/boltz` | `cb04aec` |
| Protenix-v1 | `bytedance/Protenix` | `21c0b8b` |
| PoseBench | `BioinfoMachineLearning/PoseBench` | `c5d728d` |
| RTMScore | `sc8668/RTMScore` | `3280de1` |

`casp17/scripts/LG_validation.py` is adapted from the official CASP ligand format validator to support receptor records and environment-configured paths.
