# CONTINUUM

*"CONTINUUM: Data-Driven Discovery of Latent Neuropathological Progression Structure"*: a
continuous, variational deep-generative reformulation of joint
subtype-and-stage inference for regional Alzheimer's disease
neuropathology, fit independently on two non-overlapping autopsy cohorts
(NEW: digital density measures; OLD: manual light-microscopic counts) and
validated through cross-cohort trajectory correspondence and model-blind
genetic association.

This README documents how the pieces fit together. Section references
below (e.g. *"Constraining Unsupported Trajectory Tails"*) refer to
sections of the dissertation chapter.

## Pipeline overview

Run the scripts in this order. Each stage's output feeds the next.

| # | Script | Cohort | Produces |
|---|--------|--------|----------|
| 1 | `src/continuum_train_new_cohort.py` | NEW | Trained model, `subject_results_full.csv`, trajectory/diagnostic figures, per-cohort post-hoc SNP tests |
| 1 | `src/continuum_train_old_cohort.py` | OLD | Same, independently, on the OLD cohort |
| 2 | `src/cross_cohort_correspondence.py` | both | Harmonized joint UMAP, the NEW\<->OLD subtype correspondence table (composite-similarity and centroid-distance matching) |
| 3 | `src/snp_hypothesis_validation.py` | both | Confirmatory testing of the fixed 8-hypothesis cross-cohort genetic family, using the correspondence from step 2 |
| 4a | `src/new_cohort_s4_vs_s5_full_snp_scan.py` | NEW | Full 19-SNP scan, occipital-biased (S4) vs. frontal-predominant (S5) subtype; nominates the 4-SNP candidate family |
| 4b | `src/old_cohort_pathology_scatter_plot.py` | OLD | OLD-cohort pathology-defined frontal/occipital scatter plot, styled to match the NEW figure |
| 4c | `src/old_pathology_defined_frontal_occipital_test.py` | OLD | Independent, pathology-defined (no CONTINUUM subtype) test of the 4 candidate SNPs in an ADNC-enriched OLD subgroup |

Steps 4a-4c implement dissertation Section *"Independent Pathology-Defined
Validation of the Frontal/Occipital Signature"* and are independent of
steps 2-3; you can run them as soon as step 1 has produced NEW-cohort
results.

## Data

Neither the raw neuropathology/genetic workbooks nor any trained-model
output is committed to this repository (see `.gitignore`) -- this is
subject-level human data and does not belong in version control. Place
your own copies locally:

```
data/
  new_cohort/
    Uber_NP.xlsx        # digital density measures, sheet "Uber NP"
    snp_panel.xlsx       # SNP panel, sheet "uky.25snps"
  old_cohort/
    NP_manual_count_and_SNP_data.xlsx   # sheet "Connected and refined"
```

Every script's paths are overridable with environment variables instead of
editing the source (see each script's `CONFIGURATION` section for the
exact variable names, e.g. `CONTINUUM_NEW_NP_XLSX`,
`CONTINUUM_OLD_XLSX`, `CONTINUUM_NEW_OUTPUT_DIR`). Defaults assume the
layout above and write results under `outputs/`.

## Setup

Two ways to reproduce the environment, in order of preference:

**Option A -- `environment.yml` (recommended, exact reproduction).** This
is a full conda snapshot: Python version, CUDA/cuDNN build of PyTorch, and
every conda- and pip-installed package as they were actually run. Prefer
this if you're trying to match prior results exactly (see
"Reproducibility" below).

```bash
conda env create -f environment.yml -n continuum
conda activate continuum
```

**Option B -- `requirements.txt` (lighter, pip-only).** Pinned versions of
just the packages this repo imports. Faster to set up, portable off
conda, but does not pin the Python version or the CUDA build of PyTorch --
acceptable if you don't need bit-for-bit reproduction of a specific past
run.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A GPU is optional (`torch.cuda.is_available()` is checked automatically);
each full training run (Section "Model Configuration and Training
Details": 5,000 epochs, full-batch AdamW) is small enough to run on CPU in
a reasonable time for cohorts of this size (NEW n=259, OLD n=226).

## Model architecture, in brief

`continuum_train_new_cohort.py` / `continuum_train_old_cohort.py` define
three components (Section "Generative Model and Design Rationale"):

- **`TrajectoryNetwork`** -- per-subtype, monotone, piecewise-linear
  biomarker trajectories over a stage axis phi in [0, 1].
- **`InferenceNetwork`** -- shared encoder amortizing inference of a
  categorical subtype and a per-subtype Beta stage posterior.
- **`CONTINUUM`** -- combines the two under a uniform subtype prior (no
  covariate network anywhere), trained by maximizing an ELBO plus
  diversity/entropy/coverage-shrinkage regularization terms (Section
  "Learning Objective").

### Trajectory-tail regularization

Section *"Constraining Unsupported Trajectory Tails"* documents a failure
mode specific to this monotone parameterization: in stage regions a
subtype has no posterior support, the untrained trajectory increment
defaults to a substantial *positive* step rather than zero, and ordinary
weight decay pulls the model back toward that positive default --
manufacturing spurious late-stage rise in exactly the least-supported
subtypes. The adopted fix (both measures active in this code):

1. Weight decay (`WD`) is applied to the inference network only; the
   trajectory network's own weight decay (`TRAJ_WD`) is fixed at 0.
2. A coverage-weighted shrinkage penalty (`LAMBDA_COV`) shrinks
   trajectory increments in proportion to how little posterior stage mass
   a subtype places near that region, leaving well-supported regions free
   to rise.

## Repository layout

```
src/
  continuum_train_new_cohort.py              # Stage 1 (NEW)
  continuum_train_old_cohort.py              # Stage 1 (OLD)
  cross_cohort_correspondence.py             # Stage 2
  snp_hypothesis_validation.py               # Stage 3
  new_cohort_s4_vs_s5_full_snp_scan.py       # Stage 4a
  old_cohort_pathology_scatter_plot.py       # Stage 4b
  old_pathology_defined_frontal_occipital_test.py  # Stage 4c
data/
  new_cohort/    # place your NEW-cohort workbooks here (not committed)
  old_cohort/    # place your OLD-cohort workbook here (not committed)
outputs/         # pipeline writes here by default (not committed)
requirements.txt
environment.yml  # exact conda snapshot; see "Setup" above
```
