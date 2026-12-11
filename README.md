# CONTINUUM

**Data-Driven Discovery of Latent Neuropathological Progression Structure**

CONTINUUM is a continuous, variational deep generative framework for joint subtype-and-stage inference from regional Alzheimer's disease neuropathology measurements. It identifies latent neuropathological subtypes and models their biomarker trajectories along a continuous stage axis without incorporating genetic or clinical information during model training.

The framework is independently fitted to two non-overlapping autopsy cohorts from the University of Kentucky Alzheimer's Disease Research Center (UK-ADRC):

- **NEW cohort (n = 259):** regional lesion densities derived from digital whole-slide image analysis.
- **OLD cohort (n = 226):** regional lesion measures obtained through manual light-microscopic counts.

Cross-cohort trajectory correspondence and post-hoc genetic association analyses are used to assess the consistency and biological relevance of the inferred neuropathological subgroups.

## Associated paper

**Quantitative neuropathologic lesion measures enable identification of subgroups with frontal- or occipital-biased neurofibrillary tangle distributions and candidate genetic modifiers in Alzheimer's disease**

Lakmali Nadeesha Kumari Rathukohe Mudiyanselage, Jiangyue Zhu, Yuriko Katsumata, David W. Fardo, Ryan K. Shahidehpour, Sen-Ching S. Cheung, and Peter T. Nelson.

**Preprint:** [arXiv:2612.15587](https://arxiv.org/abs/2612.15587) (2026)

This repository provides the model implementation, cohort-specific training pipelines, cross-cohort correspondence analysis, and downstream genetic association and validation procedures accompanying the study.

## Model overview

![CONTINUUM model architecture showing the biomarker matrix, inference network, latent subtype and continuous disease stage, trajectory network, and training objective](overview.png)

*Overview of the CONTINUUM framework for joint subtype-and-stage inference from regional Aβ and NFT measurements.*

## Pipeline overview

Run the scripts in the order shown below. The NEW and OLD cohort models are trained independently. The cross-cohort correspondence analysis and subsequent genetic validation use the outputs of these training runs.

| Step | Script | Cohort | Outputs and purpose |
| --- | --- | --- | --- |
| 1a | `src/continuum_train_new_cohort.py` | NEW | Trained model, `subject_results_full.csv`, trajectory and diagnostic figures, and cohort-specific post-hoc SNP tests |
| 1b | `src/continuum_train_old_cohort.py` | OLD | Corresponding outputs from independent training on the OLD cohort |
| 2 | `src/cross_cohort_correspondence.py` | Both | Harmonized joint UMAP and NEW–OLD subtype correspondence table using composite-similarity and centroid-distance matching |
| 3 | `src/snp_hypothesis_validation.py` | Both | Confirmatory testing of the fixed eight-hypothesis cross-cohort genetic family using the correspondence from Step 2 |
| 4a | `src/new_cohort_s4_vs_s5_full_snp_scan.py` | NEW | Full 19-SNP scan comparing the occipital-biased (S4) and frontal-predominant (S5) subtypes; nominates the four-SNP candidate family |
| 4b | `src/old_cohort_pathology_scatter_plot.py` | OLD | Pathology-defined frontal/occipital scatter plot, styled consistently with the NEW-cohort figure |
| 4c | `src/old_pathology_defined_frontal_occipital_test.py` | OLD | Independent pathology-defined testing of the four candidate SNPs in an ADNC-enriched OLD-cohort subgroup, without using CONTINUUM subtype assignments |

Steps 4a–4c implement an independent, pathology-defined validation of the frontal/occipital neurofibrillary tangle (NFT) signature and its candidate genetic modifiers. This analysis is independent of Steps 2–3 and can be performed once the NEW-cohort training results are available and the required OLD-cohort data are in place. The candidate SNP family is nominated in the NEW cohort before testing in the non-overlapping OLD cohort.

## Data availability and preparation

The raw neuropathology and genetic workbooks contain subject-level human research data and are not distributed through this repository. Trained-model outputs and generated analysis results are also excluded from version control (see `.gitignore`). Access to the underlying research data is subject to applicable institutional approvals and data-use requirements.

Researchers with authorized access to the required datasets should place their local copies in the following directory structure:

```text
data/
  new_cohort/
    Uber_NP.xlsx                        # Sheet: "Uber NP"
    snp_panel.xlsx                      # Sheet: "uky.25snps"
  old_cohort/
    NP_manual_count_and_SNP_data.xlsx   # Sheet: "Connected and refined"
```

The NEW-cohort workbooks contain digital neuropathological lesion density measurements and SNP data. The OLD-cohort workbook contains manual neuropathological lesion counts and corresponding SNP data.

All scripts support environment-variable overrides for paths without requiring changes to the source code. Refer to the `CONFIGURATION` section of each script for the corresponding variable names, including:

- `CONTINUUM_NEW_NP_XLSX`
- `CONTINUUM_OLD_XLSX`
- `CONTINUUM_NEW_OUTPUT_DIR`

By default, the scripts use the data directory structure above and write results under `outputs/`.

## Environment setup

Clone the repository and navigate to its root directory:

```bash
git clone https://github.com/lakmali240/continuum.git
cd continuum
```

Two environment setup options are provided.

### Option A: Conda environment (recommended)

The `environment.yml` file contains a snapshot of the environment used for the original analysis, including the Python version, PyTorch/CUDA build, and installed Conda and pip packages. This option is recommended when attempting to reproduce the original computational results as closely as possible.

```bash
conda env create -f environment.yml -n continuum
conda activate continuum
```

The original environment may contain platform- or CUDA-specific dependencies. Adjustments may be necessary on systems with different operating systems, hardware, or driver configurations.

### Option B: Python virtual environment

The `requirements.txt` file provides pinned versions of the Python packages imported by the repository scripts. This is a lighter-weight alternative but does not fully specify the original Python, CUDA, or system-library environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Hardware requirements

A GPU is optional. CUDA availability is detected automatically using `torch.cuda.is_available()`. Each full training run uses 5,000 epochs of full-batch AdamW optimization. Given the cohort sizes (NEW: 259; OLD: 226), training can also be performed on a CPU, although execution time may vary with hardware.

## Running the pipeline

Run the following commands from the repository root after setting up the environment and placing the required data files in their expected locations.

### Step 1: Independent cohort training

```bash
python src/continuum_train_new_cohort.py
python src/continuum_train_old_cohort.py
```

These scripts fit separate CONTINUUM models to the two cohorts and generate trained-model outputs, subject-level inference results, trajectory visualizations, diagnostic figures, and post-hoc SNP analyses.

### Step 2: Cross-cohort subtype correspondence

```bash
python src/cross_cohort_correspondence.py
```

This script evaluates the correspondence between independently inferred subtypes across cohorts using harmonized joint UMAP representations, composite-similarity matching, and centroid-distance matching.

### Step 3: Cross-cohort genetic hypothesis validation

```bash
python src/snp_hypothesis_validation.py
```

This script evaluates the predefined eight-hypothesis genetic family using the subtype correspondence established in Step 2.

### Step 4: Independent pathology-defined validation

```bash
python src/new_cohort_s4_vs_s5_full_snp_scan.py
python src/old_cohort_pathology_scatter_plot.py
python src/old_pathology_defined_frontal_occipital_test.py
```

These scripts nominate candidate SNPs through a 19-SNP discovery scan comparing the frontal- and occipital-biased NEW-cohort subtypes, visualize regional pathology in the OLD cohort, and independently test the four nominated candidates in a pathology-defined OLD-cohort subgroup without relying on model-derived subtype assignments for the validation grouping.

The eight-hypothesis analysis in Step 3 and the four-candidate pathology-defined validation in Step 4 represent distinct analysis families and should not be treated as interchangeable.

## Model architecture

The CONTINUUM model is implemented in `continuum_train_new_cohort.py` and `continuum_train_old_cohort.py` and consists of three main components:

- **`TrajectoryNetwork`** — Models subtype-specific, monotone, piecewise-linear biomarker trajectories over a continuous latent stage axis, φ ∈ [0, 1].
- **`InferenceNetwork`** — Uses a shared encoder for amortized inference of a categorical subtype posterior and a subtype-conditional Beta stage posterior.
- **`CONTINUUM`** — Combines the trajectory and inference networks under a uniform subtype prior. The model is optimized using an evidence lower bound (ELBO) with additional diversity, entropy, and coverage-weighted shrinkage regularization terms.

Genetic and clinical covariates are not incorporated into the subtype prior or model training. Genetic association analyses are conducted after neuropathological subtype-and-stage inference.

The latent stage axis represents an inferred ordering of neuropathological severity along a subtype-specific trajectory. Because the model is fitted to cross-sectional autopsy data, these trajectories should not be interpreted as directly observed longitudinal disease progression, elapsed disease time, or individual prognoses.

### Trajectory-tail regularization

The monotone trajectory parameterization introduces a potential failure mode in stage regions with limited posterior support. In these regions, poorly constrained trajectory increments may default to positive values rather than zero, producing artificial late-stage increases. Standard weight decay can further reinforce this behavior by pulling trajectory parameters toward their positive-increment default.

CONTINUUM incorporates two complementary strategies to mitigate this issue:

1. **Inference-network-only weight decay.** Weight decay (`WD`) is applied to the inference network, while the trajectory network's weight decay (`TRAJ_WD`) is set to zero.
2. **Coverage-weighted shrinkage.** The coverage-weighted regularization penalty (`LAMBDA_COV`) shrinks trajectory increments in proportion to the lack of posterior stage support in the corresponding subtype and stage region, while allowing well-supported regions to exhibit increasing trajectories.

These strategies reduce unsupported trajectory growth without removing the monotonicity constraint. The resulting trajectories should still be interpreted in conjunction with the available posterior stage support.

## Repository structure

```text
continuum/
├── src/
│   ├── continuum_train_new_cohort.py
│   ├── continuum_train_old_cohort.py
│   ├── cross_cohort_correspondence.py
│   ├── snp_hypothesis_validation.py
│   ├── new_cohort_s4_vs_s5_full_snp_scan.py
│   ├── old_cohort_pathology_scatter_plot.py
│   └── old_pathology_defined_frontal_occipital_test.py
├── data/                       # Local research data (not committed)
│   ├── new_cohort/
│   └── old_cohort/
├── outputs/                    # Generated results (not committed)
├── requirements.txt           # Pinned Python dependencies
├── environment.yml             # Original Conda environment snapshot
├── overview.png                # Model architecture overview
├── .gitignore
└── README.md
```

The `data/` and `outputs/` directories describe the expected local working layout and may not be present immediately after cloning the repository.

## Reproducibility

For the closest reproduction of the original analyses:

- Use the original authorized cohort workbooks with the expected sheet names and data structure.
- Prefer the Conda environment in `environment.yml` where compatible with your system.
- Retain the original model hyperparameters, preprocessing settings, and random seed settings defined in the scripts.
- Train the NEW and OLD cohort models independently before conducting cross-cohort correspondence or downstream validation.
- Preserve the distinction between discovery analyses and independent validation analyses, including the predefined hypothesis and candidate SNP families.

Numerical results may vary across operating systems, CPU/GPU hardware, PyTorch/CUDA versions, and nondeterministic operations. The provided environment files support computational reproducibility but do not guarantee bit-for-bit identical results across platforms.

Full reproduction of the reported empirical results requires access to the underlying cohort data, which are not included in this repository.

## Citation

If you use CONTINUUM or the associated analysis code in your research, please cite the following preprint:

```bibtex
@article{rathukohemudiyanselage2026continuum,
  title   = {Quantitative neuropathologic lesion measures enable identification
             of subgroups with frontal- or occipital-biased neurofibrillary
             tangle distributions and candidate genetic modifiers in
             {Alzheimer's} disease},
  author  = {Rathukohe Mudiyanselage, Lakmali Nadeesha Kumari and
             Zhu, Jiangyue and
             Katsumata, Yuriko and
             Fardo, David W. and
             Shahidehpour, Ryan K. and
             Cheung, Sen-Ching S. and
             Nelson, Peter T.},
  journal = {arXiv preprint arXiv:2612.15587},
  year    = {2026},
  eprint  = {2612.15587},
  archivePrefix = {arXiv},
  primaryClass  = {q-bio.PE},
  url     = {https://arxiv.org/abs/2612.15587}
}
```

## Contact

For questions about the CONTINUUM framework, implementation, or reproducibility, please contact Lakmali Nadeesha Kumari Rathukohe Mudiyanselage through the [GitHub repository](https://github.com/lakmali240/continuum).
