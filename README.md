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

### Regenerating `environment.yml` / `requirements.txt` from your own conda env

If you already have a working environment (e.g. an existing conda env
used for prior runs of this pipeline), regenerate both files from it
directly rather than trusting whatever is currently committed:

```bash
conda activate /path/to/your/conda/env

# Full, exact snapshot -- the authoritative one for reproducing a specific
# past run. Captures the Python version and the CUDA/cuDNN build of
# PyTorch, which pip freeze alone cannot.
conda env export > environment.yml

# Lighter pip-only pin, for portability off conda
pip freeze | grep -iE "^(numpy|pandas|scipy|statsmodels|scikit-learn|joblib|torch|matplotlib|seaborn|umap-learn|openpyxl)==" > requirements.txt

# Record the exact CUDA/cuDNN build actually used -- worth pasting into
# this README's Reproducibility section, since it can shift training
# numerics even with a fixed seed
python -c "import torch; print('torch', torch.__version__, '| CUDA', torch.version.cuda, '| cuDNN', torch.backends.cudnn.version())"
```

Commit both files. If they ever disagree, `environment.yml` is the one to
trust -- it's the more complete snapshot.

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

A third candidate (`INC_BIAS`, a fixed negative bias on the pre-softplus
increment) was explored during development and explicitly **not adopted**
in the dissertation's final model; it remains in the code, defaulted to
`0.0` (disabled), only so that history is reproducible if you want it.

## Reproducibility -- please read before treating this as the exact source of any published figure

This repository was assembled from six scripts handed off at different
points in a long iterative project, and reconstructing it surfaced three
concrete gaps between what's here and what most likely produced the
dissertation's published NEW_TEST7 / OLD_NP_TEST9 figures:

1. **`LAMBDA_COV` mismatch.** Both training scripts default to
   `LAMBDA_COV = 0.02`, explicitly labeled in the original source as an
   *ablation* setting ("FIX 2 only"). The dissertation chapter's own
   reported configuration (Section "Model Configuration and Training
   Details") is `LAMBDA_COV = 0.05`. If you need to reproduce the
   published figures, change this value and confirm the result against
   your own `tail_artifact_report.csv` (Section 26 of the training
   script) before trusting it.
2. **Output-directory naming.** The training scripts as handed off wrote
   to directories named `New_TEST9` / `Old_NP_TEST9`, while the
   downstream comparison and hypothesis-validation scripts were pointed
   at `New_TEST7` / `Old_NP_TEST9` -- i.e., the NEW-cohort run that
   actually fed the rest of the pipeline was a *different* run (TEST7)
   than the training script here is configured to produce (TEST9) by
   default.
3. **A missing "restage fix" step.** `cross_cohort_correspondence.py`'s
   original hardcoded input paths referenced
   `New_TEST7_S245_restage_fix_7_include_S13_try2` and
   `Old_NP_TEST9_HYBRID_frozen_plus_restage_fix_6` -- directory names that
   indicate a post-processing step ("restage fix") was applied to the raw
   training output *before* cross-cohort comparison, and that step is not
   present in any of the files this repository was built from.

None of this means the *method* isn't reproducible -- the random seed
(`SEED = 42`) is fixed and applied identically (`torch.manual_seed`,
`np.random.seed`, `torch.cuda.manual_seed_all`) in both cohorts, and each
training run saves its exact configuration alongside the model weights in
`continuum_model.pt` (`inc_bias`, `inc_scale`, `lambda_cov`,
`soft_floor`). It means that **if you have the actual `continuum_model.pt`
or `run_summary.txt` from your own New_TEST7 / Old_NP_TEST9 runs, check
those saved values first** -- they will tell you the real configuration
that produced those specific results, which you can then reproduce
exactly here. Absent that, running this repository's scripts as-is with
`LAMBDA_COV = 0.05` and no restage-fix step will very likely be *close* to
the published results (same architecture, same seed, same data) but is
not guaranteed to match them bit-for-bit until the restage-fix step is
recovered and folded back in.

## What changed when this repo was assembled

For transparency: cleaning these six files up for a public repository
involved more than adding comments. Two of the original files
(`01_NEW_S4_S5_FULL_SNP_DISCOVERY.py` and
`compare_new_old_continuum_umap_chatgpt.py`) had an entire earlier,
complete draft of the *same* script pasted in as a commented-out block
below the live, final version, and a third
(`02_OLD_ORIGINAL_DIRECT_ADNC_FRONTAL_OCCIPITAL_VALIDATION.py`) had a
~1,400-line superseded earlier draft appended the same way. Those dead
drafts were removed outright (that's what `git log` is for going
forward). Separately, the file named
`01_NEW_S4_S5_FULL_SNP_DISCOVERY.py` had live code that did *not* match
its filename (it was actually the OLD-cohort pathology plot); the real
NEW S4-vs-S5 discovery script matching that filename was recovered from
inside its commented-out tail, verified, and is now
`src/new_cohort_s4_vs_s5_full_snp_scan.py`. No functional/numerical logic
was changed anywhere else -- only comments, docstrings, dead code, and
hardcoded absolute paths (replaced with environment-variable-driven
config, defaulting to this repo's own `data/` / `outputs/` layout).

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