#!/usr/bin/env python3
"""
snp_hypothesis_validation.py

Confirmatory testing of the fixed 8-hypothesis cross-cohort genetic family
(dissertation Section "Model-Blind Genetic Association: Hypothesis
Selection and Confirmatory Testing" and Section "Cross-Cohort Genetic
Reproducibility"). This script does not select hypotheses -- it tests a
pre-specified family, unchanged, against both cohorts independently.

Pipeline stage
--------------
Consumes the `subject_results_full.csv` outputs of
`continuum_train_new_cohort.py` and `continuum_train_old_cohort.py` (via
`NEW_BASE_DIR` / `OLD_BASE_DIR` below) together with the subtype
correspondence established by `cross_cohort_correspondence.py`, and
produces the confirmatory statistics behind the chapter's cross-cohort
hypothesis table.

This script tests the following FIXED family of 8 cross-system hypotheses.
All inferential p-values are TWO-SIDED; the expected enriched/depleted
orientation is used only to check whether the observed effect has the
pre-specified direction.

NEW SYSTEM
----------
H1: S1 depleted rs5848_T
H2: S1 enriched rs4277405_C
H3: S2 enriched rs429358_C
H4: S3 depleted rs429358_C
H5: S3 enriched rs7412_T
H6: S4 enriched rs429358_C
H7: S4 enriched rs1990622_G
H8: S4 depleted rs7767350_T

OLD SYSTEM
----------
H1: S2 depleted rs5848_T
H2: S2 enriched rs4277405_C
H3: S4 enriched rs429358_C
H4: S3 depleted rs429358_C
H5: S3 enriched rs7412_T
H6: S1 enriched rs429358_C
H7: S1 enriched rs1990622_G
H8: S1 depleted rs7767350_T

Cross-system subtype pairs implied by the hypotheses
------------------------------------------------------
NEW S1 <-> OLD S2 : H1, H2
NEW S2 <-> OLD S4 : H3
NEW S3 <-> OLD S3 : H4, H5
NEW S4 <-> OLD S1 : H6, H7, H8

Per-hypothesis tests
--------------------
1. Mann-Whitney U, two-sided:
       SNP dosage in target subtype vs all other subjects.

2. Genotype-distribution test:
       Fisher exact for an observed 2x2 genotype table;
       otherwise chi-square for a larger valid table.

3. Bootstrap 95% CI:
       target-subtype mean dosage - overall cohort mean dosage.

4. Adjusted logistic regression:
       target subtype membership ~ SNP dosage + age + sex
       For non-rs429358_C SNPs, rs429358_C dosage is additionally included
       when available.

5. Benjamini-Hochberg FDR:
       Applied across the FIXED 8-hypothesis family, separately for NEW and OLD
       and separately for Mann-Whitney, genotype-distribution, and logistic tests.

6. Optional pathology-pair verification:
       For the four unique NEW<->OLD subtype pairs, computes Spearman similarity
       between within-system percentile-ranked regional amyloid/NFT profiles.

IMPORTANT INTERPRETATION
------------------------
If these hypotheses were selected after inspecting SNP results in both
cohorts, the resulting p/q-values are retrospective/exploratory and should
not be called independent confirmatory replication. Keep all 8 hypotheses
in the family, including non-significant ones. The dissertation's own
selection procedure (Section "Heatmap-driven hypothesis selection and
confirmatory testing") forms this family from candidates independently
top-three-ranked in *both* cohorts' own exploratory heatmaps before this
confirmatory step runs -- see `OLD_WAS_UNSEEN_WHEN_HYPOTHESES_WERE_FROZEN`
below for how this script records that provenance.

Requirements
------------
numpy
pandas
scipy
statsmodels
matplotlib

Run
---
python snp_hypothesis_validation.py
"""

import os
import glob
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import mannwhitneyu, fisher_exact, chi2_contingency, spearmanr
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm

warnings.filterwarnings("ignore")


# ======================================================================
# 1. SETTINGS
# ======================================================================

SUBTYPE_COL = "continuum_subtype"
AGE_COL = "ageatdeath"
SEX_COL = "sex_bin"

N_BOOT = 10000
SEED = 42
ALPHA = 0.05

# Separate RNG streams are created per hypothesis below so the bootstrap is
# reproducible regardless of execution order.

NEW_BASE_DIR = os.environ.get(
    "CONTINUUM_NEW_RESULTS_DIR", os.path.join("outputs", "new_cohort"))
OLD_BASE_DIR = os.environ.get(
    "CONTINUUM_OLD_RESULTS_DIR", os.path.join("outputs", "old_cohort"))

# Leave as None to recursively find exactly one subject_results_full.csv.
# If a directory contains multiple runs/seeds, set the exact file path here.
NEW_CSV = os.environ.get("NEW_SUBJECT_CSV") or None
OLD_CSV = os.environ.get("OLD_SUBJECT_CSV") or None

OUT_DIR = os.environ.get(
    "SNP_HYPOTHESIS_OUTPUT_DIR",
    os.path.join("outputs", "cross_cohort_correspondence", "fixed_8_snp_hypotheses"),
)
os.makedirs(OUT_DIR, exist_ok=True)

# Safe default. Change to True ONLY if OLD TEST9 was genuinely unseen when the
# exact 8 hypotheses were frozen.
OLD_WAS_UNSEEN_WHEN_HYPOTHESES_WERE_FROZEN = False


# ======================================================================
# 2. PATHOLOGY VARIABLES FOR PAIR-SIMILARITY CHECK
# ======================================================================

AMY_BIOMARKERS = [
    "front_amydens",
    "temp_amydens",
    "par_amydens",
    "occ_amydens",
    "hip_amydens",
    "sub_amydens",
]

NFT_BIOMARKERS = [
    "front_nftdens",
    "temp_nftdens",
    "par_nftdens",
    "occ_nftdens",
    "amy_nftdens",
    "hip_nftdens",
    "ent_nftdens",
    "sub_nftdens",
]

PATH_BIOMARKERS = AMY_BIOMARKERS + NFT_BIOMARKERS


# ======================================================================
# 3. FIXED 8-HYPOTHESIS FAMILY
# ======================================================================

HYPOTHESES = [
    {
        "hypothesis_id": "H1",
        "pair_label": "NEW S1 <-> OLD S2",
        "new_subtypes": [1],
        "old_subtypes": [2],
        "SNP": "rs5848_T",
        "gene": "GRN",
        "expected_direction": "depleted",
    },
    {
        "hypothesis_id": "H2",
        "pair_label": "NEW S1 <-> OLD S2",
        "new_subtypes": [1],
        "old_subtypes": [2],
        "SNP": "rs4277405_C",
        "gene": "",
        "expected_direction": "enriched",
    },
    {
        "hypothesis_id": "H3",
        "pair_label": "NEW S2 <-> OLD S4",
        "new_subtypes": [2],
        "old_subtypes": [4],
        "SNP": "rs429358_C",
        "gene": "APOE",
        "expected_direction": "enriched",
    },
    {
        "hypothesis_id": "H4",
        "pair_label": "NEW S3 <-> OLD S3",
        "new_subtypes": [3],
        "old_subtypes": [3],
        "SNP": "rs429358_C",
        "gene": "APOE",
        "expected_direction": "depleted",
    },
    {
        "hypothesis_id": "H5",
        "pair_label": "NEW S3 <-> OLD S3",
        "new_subtypes": [3],
        "old_subtypes": [3],
        "SNP": "rs7412_T",
        "gene": "APOE",
        "expected_direction": "enriched",
    },
    {
        "hypothesis_id": "H6",
        "pair_label": "NEW S4 <-> OLD S1",
        "new_subtypes": [4],
        "old_subtypes": [1],
        "SNP": "rs429358_C",
        "gene": "APOE",
        "expected_direction": "enriched",
    },
    {
        "hypothesis_id": "H7",
        "pair_label": "NEW S4 <-> OLD S1",
        "new_subtypes": [4],
        "old_subtypes": [1],
        "SNP": "rs1990622_G",
        "gene": "TMEM106B",
        "expected_direction": "enriched",
    },
    {
        "hypothesis_id": "H8",
        "pair_label": "NEW S4 <-> OLD S1",
        "new_subtypes": [4],
        "old_subtypes": [1],
        "SNP": "rs7767350_T",
        "gene": "",
        "expected_direction": "depleted",
    },
]


# ======================================================================
# 4. FILE HELPERS
# ======================================================================

def resolve_subject_csv(base_dir, explicit_csv=None):
    """Find exactly one subject_results_full.csv for the requested run."""
    if explicit_csv is not None:
        if not os.path.exists(explicit_csv):
            raise FileNotFoundError(f"Exact CSV not found:\n{explicit_csv}")
        return explicit_csv

    direct = os.path.join(base_dir, "subject_results_full.csv")
    if os.path.exists(direct):
        return direct

    matches = sorted(
        glob.glob(
            os.path.join(base_dir, "**", "subject_results_full.csv"),
            recursive=True,
        )
    )

    if len(matches) == 0:
        raise FileNotFoundError(
            f"No subject_results_full.csv found under:\n{base_dir}"
        )

    if len(matches) > 1:
        lines = [
            f"Multiple subject_results_full.csv files found under {base_dir}.",
            "Set NEW_CSV / OLD_CSV to the exact intended run:",
        ]
        lines.extend([f"  {x}" for x in matches])
        raise RuntimeError("\n".join(lines))

    return matches[0]


def load_system(base_dir, explicit_csv, label):
    path = resolve_subject_csv(base_dir, explicit_csv)
    df = pd.read_csv(path)

    if SUBTYPE_COL not in df.columns:
        raise KeyError(f"{label}: missing required column {SUBTYPE_COL}")

    df[SUBTYPE_COL] = pd.to_numeric(
        df[SUBTYPE_COL], errors="coerce"
    ).astype("Int64")

    if AGE_COL not in df.columns:
        raise KeyError(f"{label}: missing required column {AGE_COL}")

    if SEX_COL not in df.columns:
        if "SEX" not in df.columns:
            raise KeyError(f"{label}: missing both {SEX_COL} and SEX")

        # Same coding convention used in the supplied analysis:
        # SEX == 2 -> female=1, otherwise 0.
        df[SEX_COL] = (
            pd.to_numeric(df["SEX"], errors="coerce") == 2
        ).astype(float)

    print("\n" + "=" * 90)
    print(label)
    print("=" * 90)
    print(f"Loaded: {path}")
    print(f"N = {len(df)}")
    print("Subtype counts:")
    print(df[SUBTYPE_COL].value_counts().sort_index().to_string())

    return df, path


# ======================================================================
# 5. BASIC HELPERS
# ======================================================================

def num(s):
    return pd.to_numeric(s, errors="coerce")


def phenotype_mask(df, subtypes):
    return df[SUBTYPE_COL].isin(subtypes).fillna(False).to_numpy()


def observed_direction(effect):
    if not np.isfinite(effect):
        return "not_available"
    if effect > 0:
        return "enriched"
    if effect < 0:
        return "depleted"
    return "no_difference"


def format_subtypes(subtypes):
    return "+".join(f"S{x}" for x in subtypes)


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return np.nan


# ======================================================================
# 6. OPTIONAL PATHOLOGY PAIR VERIFICATION
# ======================================================================

def percentile_pathology(df):
    """
    Within-system percentile-rank each pathology marker.
    This reduces direct scale dependence between NEW and OLD systems.
    """
    missing = [c for c in PATH_BIOMARKERS if c not in df.columns]
    if missing:
        raise KeyError(f"Missing pathology columns: {missing}")

    X = pd.DataFrame(index=df.index)
    for c in PATH_BIOMARKERS:
        X[c] = num(df[c]).rank(method="average", pct=True)
    return X


def subtype_profile(df, subtypes):
    X = percentile_pathology(df)
    m = phenotype_mask(df, subtypes)
    return X.loc[m, PATH_BIOMARKERS].mean(axis=0)


def safe_spearman(a, b):
    a = pd.Series(a)
    b = pd.Series(b)
    ok = a.notna() & b.notna()

    if ok.sum() < 3:
        return np.nan, np.nan

    rho, p = spearmanr(a[ok], b[ok])
    return safe_float(rho), safe_float(p)


def pathology_pair_match_table(new_df, old_df):
    """Create one row per unique NEW/OLD subtype pair in the fixed family."""
    unique_pairs = []
    seen = set()

    for h in HYPOTHESES:
        key = (
            h["pair_label"],
            tuple(h["new_subtypes"]),
            tuple(h["old_subtypes"]),
        )
        if key not in seen:
            seen.add(key)
            unique_pairs.append(key)

    rows = []

    for pair_label, new_subs, old_subs in unique_pairs:
        npf = subtype_profile(new_df, list(new_subs))
        opf = subtype_profile(old_df, list(old_subs))

        rho14, p14 = safe_spearman(npf, opf)
        rhoA, pA = safe_spearman(
            npf[AMY_BIOMARKERS], opf[AMY_BIOMARKERS]
        )
        rhoN, pN = safe_spearman(
            npf[NFT_BIOMARKERS], opf[NFT_BIOMARKERS]
        )

        rows.append(
            {
                "pair_label": pair_label,
                "NEW_subtypes": format_subtypes(new_subs),
                "OLD_subtypes": format_subtypes(old_subs),
                "NEW_n": int(phenotype_mask(new_df, list(new_subs)).sum()),
                "OLD_n": int(phenotype_mask(old_df, list(old_subs)).sum()),
                "profile_rho_14markers": rho14,
                "profile_p_14markers": p14,
                "amyloid_rho_6markers": rhoA,
                "amyloid_p_6markers": pA,
                "NFT_rho_8markers": rhoN,
                "NFT_p_8markers": pN,
                "NEW_mean_amyloid_percentile": safe_float(
                    npf[AMY_BIOMARKERS].mean()
                ),
                "OLD_mean_amyloid_percentile": safe_float(
                    opf[AMY_BIOMARKERS].mean()
                ),
                "NEW_mean_NFT_percentile": safe_float(
                    npf[NFT_BIOMARKERS].mean()
                ),
                "OLD_mean_NFT_percentile": safe_float(
                    opf[NFT_BIOMARKERS].mean()
                ),
            }
        )

    return pd.DataFrame(rows)


# ======================================================================
# 7. STATISTICAL TESTS
# ======================================================================

def bootstrap_mean_vs_overall(x_sub, x_rest, seed, n_boot=N_BOOT):
    """
    Bootstrap 95% CI for:
        mean(target subtype) - mean(full cohort)

    In each bootstrap iteration the full cohort is reconstructed from the
    bootstrapped subtype and rest samples.
    """
    x_sub = np.asarray(x_sub, dtype=float)
    x_rest = np.asarray(x_rest, dtype=float)

    x_sub = x_sub[np.isfinite(x_sub)]
    x_rest = x_rest[np.isfinite(x_rest)]

    if len(x_sub) < 3 or len(x_rest) < 3:
        return np.nan, np.nan

    local_rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=float)

    for i in range(n_boot):
        bs = local_rng.choice(x_sub, size=len(x_sub), replace=True)
        br = local_rng.choice(x_rest, size=len(x_rest), replace=True)
        ball = np.concatenate([bs, br])
        diffs[i] = np.mean(bs) - np.mean(ball)

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return safe_float(lo), safe_float(hi)


def genotype_distribution_test(x_sub, x_rest):
    """
    Genotype-distribution test using rounded 0/1/2 SNP dosage.

    Fisher exact is used if the observed table is 2x2.
    Chi-square is used for larger valid tables.
    """
    x_sub = np.asarray(x_sub, dtype=float)
    x_rest = np.asarray(x_rest, dtype=float)

    x_sub = x_sub[np.isfinite(x_sub)]
    x_rest = x_rest[np.isfinite(x_rest)]

    if len(x_sub) == 0 or len(x_rest) == 0:
        return "not_tested", np.nan, "", ""

    try:
        a = pd.Series(np.rint(x_sub).astype(int).astype(str), name="genotype")
        b = pd.Series(np.rint(x_rest).astype(int).astype(str), name="genotype")

        group = pd.Series(
            ["phenotype"] * len(a) + ["rest"] * len(b),
            name="group",
        )
        geno = pd.concat([a, b], ignore_index=True)

        ct = pd.crosstab(
            group.reset_index(drop=True),
            geno.reset_index(drop=True),
        )

        # Compact count strings for auditing.
        categories = sorted(ct.columns.tolist(), key=lambda z: int(z))
        sub_counts = ";".join(
            f"{g}:{int(ct.loc['phenotype', g]) if g in ct.columns else 0}"
            for g in categories
        )
        rest_counts = ";".join(
            f"{g}:{int(ct.loc['rest', g]) if g in ct.columns else 0}"
            for g in categories
        )

        if ct.shape == (2, 2):
            _, p = fisher_exact(ct.values)
            return "Fisher_exact", safe_float(p), sub_counts, rest_counts

        if ct.shape[0] >= 2 and ct.shape[1] >= 2:
            _, p, _, _ = chi2_contingency(ct.values)
            return "Chi_square", safe_float(p), sub_counts, rest_counts

        return "not_tested", np.nan, sub_counts, rest_counts

    except Exception as e:
        return f"error:{type(e).__name__}", np.nan, "", ""


def adjusted_logistic_regression(df, subtypes, snp):
    """
    Logistic regression:
        target subtype membership ~ SNP + age + sex

    For a non-rs429358_C SNP, additionally adjust for rs429358_C dosage when
    the column is available.
    """
    dat = pd.DataFrame(
        {
            "y": phenotype_mask(df, subtypes).astype(int),
            "SNP": num(df[snp]),
            "age": num(df[AGE_COL]),
            "sex": num(df[SEX_COL]),
        },
        index=df.index,
    )

    adjustment = "age + sex"

    if snp != "rs429358_C" and "rs429358_C" in df.columns:
        dat["APOE4_dosage"] = num(df["rs429358_C"])
        adjustment += " + rs429358_C"

    dat = dat.dropna().copy()

    empty = {
        "logit_N": len(dat),
        "logit_beta": np.nan,
        "logit_OR": np.nan,
        "logit_OR_CI95_low": np.nan,
        "logit_OR_CI95_high": np.nan,
        "logit_p": np.nan,
        "logit_adjustment": adjustment,
        "logit_note": "",
    }

    if len(dat) < 20:
        empty["logit_note"] = "too_few_complete_cases"
        return empty

    if dat["y"].nunique() < 2 or dat["SNP"].nunique() < 2:
        empty["logit_note"] = "outcome_or_SNP_has_no_variation"
        return empty

    try:
        X = sm.add_constant(dat.drop(columns="y"), has_constant="add")
        fit = sm.GLM(
            dat["y"],
            X,
            family=sm.families.Binomial(),
        ).fit()

        beta = safe_float(fit.params["SNP"])
        se = safe_float(fit.bse["SNP"])

        return {
            "logit_N": len(dat),
            "logit_beta": beta,
            "logit_OR": safe_float(np.exp(beta)),
            "logit_OR_CI95_low": safe_float(np.exp(beta - 1.96 * se)),
            "logit_OR_CI95_high": safe_float(np.exp(beta + 1.96 * se)),
            "logit_p": safe_float(fit.pvalues["SNP"]),
            "logit_adjustment": adjustment,
            "logit_note": "",
        }

    except Exception as e:
        empty["logit_note"] = f"model_failed:{type(e).__name__}"
        return empty


# ======================================================================
# 8. RUN ONE HYPOTHESIS
# ======================================================================

def run_one_hypothesis(df, h, system, hypothesis_index):
    if system == "NEW":
        subtypes = h["new_subtypes"]
    elif system == "OLD":
        subtypes = h["old_subtypes"]
    else:
        raise ValueError(f"Unknown system: {system}")

    snp = h["SNP"]

    base = {
        "system": system,
        "hypothesis_id": h["hypothesis_id"],
        "pair_label": h["pair_label"],
        "subtypes": format_subtypes(subtypes),
        "SNP": snp,
        "gene": h["gene"],
        "expected_direction": h["expected_direction"],
    }

    if snp not in df.columns:
        base.update(
            {
                "note": "SNP column not found",
                "n_phenotype": np.nan,
                "n_rest": np.nan,
                "phenotype_mean_dosage": np.nan,
                "rest_mean_dosage": np.nan,
                "overall_mean_dosage": np.nan,
                "mean_difference_vs_rest": np.nan,
                "enrichment_vs_overall": np.nan,
                "observed_direction": "not_available",
                "direction_matches_expected": False,
                "bootstrap_CI95_low": np.nan,
                "bootstrap_CI95_high": np.nan,
                "CI_excludes_0": False,
                "mannwhitney_U": np.nan,
                "mannwhitney_p": np.nan,
                "genotype_dist_test": "not_tested",
                "genotype_dist_p": np.nan,
                "phenotype_genotype_counts": "",
                "rest_genotype_counts": "",
            }
        )
        base.update(
            {
                "logit_N": np.nan,
                "logit_beta": np.nan,
                "logit_OR": np.nan,
                "logit_OR_CI95_low": np.nan,
                "logit_OR_CI95_high": np.nan,
                "logit_p": np.nan,
                "logit_adjustment": "",
                "logit_note": "SNP column not found",
            }
        )
        return base

    m = phenotype_mask(df, subtypes)
    s = num(df[snp])

    x_sub = s[m].dropna().to_numpy(float)
    x_rest = s[~m].dropna().to_numpy(float)
    x_all = s.dropna().to_numpy(float)

    n_sub = len(x_sub)
    n_rest = len(x_rest)

    sub_mean = np.mean(x_sub) if n_sub else np.nan
    rest_mean = np.mean(x_rest) if n_rest else np.nan
    overall_mean = np.mean(x_all) if len(x_all) else np.nan

    diff_vs_rest = (
        sub_mean - rest_mean
        if np.isfinite(sub_mean) and np.isfinite(rest_mean)
        else np.nan
    )

    enrichment_vs_overall = (
        sub_mean - overall_mean
        if np.isfinite(sub_mean) and np.isfinite(overall_mean)
        else np.nan
    )

    if n_sub >= 3 and n_rest >= 3 and np.nanstd(x_all) > 0:
        try:
            U, mw_p = mannwhitneyu(
                x_sub,
                x_rest,
                alternative="two-sided",
            )
            U = safe_float(U)
            mw_p = safe_float(mw_p)
            mw_note = ""
        except Exception as e:
            U, mw_p = np.nan, np.nan
            mw_note = f"MW_failed:{type(e).__name__}"
    else:
        U, mw_p = np.nan, np.nan
        mw_note = "too_few_samples_or_monomorphic"

    gd_name, gd_p, sub_counts, rest_counts = genotype_distribution_test(
        x_sub, x_rest
    )

    # Stable, distinct bootstrap seed per system x hypothesis.
    system_offset = 0 if system == "NEW" else 10000
    boot_seed = SEED + system_offset + hypothesis_index
    ci_lo, ci_hi = bootstrap_mean_vs_overall(
        x_sub,
        x_rest,
        seed=boot_seed,
    )

    # Sign is equivalent whether target is compared with rest or with overall,
    # but diff_vs_rest is the most direct interpretation of enriched/depleted.
    obs_dir = observed_direction(diff_vs_rest)

    ci_excludes_0 = bool(
        np.isfinite(ci_lo)
        and np.isfinite(ci_hi)
        and ((ci_lo > 0) or (ci_hi < 0))
    )

    out = {
        **base,
        "n_phenotype": n_sub,
        "n_rest": n_rest,
        "phenotype_mean_dosage": safe_float(sub_mean),
        "rest_mean_dosage": safe_float(rest_mean),
        "overall_mean_dosage": safe_float(overall_mean),
        "mean_difference_vs_rest": safe_float(diff_vs_rest),
        "enrichment_vs_overall": safe_float(enrichment_vs_overall),
        "observed_direction": obs_dir,
        "direction_matches_expected": bool(
            obs_dir == h["expected_direction"]
        ),
        "bootstrap_CI95_low": ci_lo,
        "bootstrap_CI95_high": ci_hi,
        "CI_excludes_0": ci_excludes_0,
        "mannwhitney_U": U,
        "mannwhitney_p": mw_p,
        "genotype_dist_test": gd_name,
        "genotype_dist_p": gd_p,
        "phenotype_genotype_counts": sub_counts,
        "rest_genotype_counts": rest_counts,
        "note": mw_note,
    }

    out.update(adjusted_logistic_regression(df, subtypes, snp))
    return out


# ======================================================================
# 9. FDR ACROSS THE FIXED 8-HYPOTHESIS FAMILY
# ======================================================================

def add_fdr(df):
    df = df.copy()

    for pcol, qcol in [
        ("mannwhitney_p", "mannwhitney_FDR_q8"),
        ("genotype_dist_p", "genotype_FDR_q8"),
        ("logit_p", "logit_FDR_q8"),
    ]:
        df[qcol] = np.nan
        p = pd.to_numeric(df[pcol], errors="coerce")
        ok = p.notna()

        if ok.sum():
            df.loc[ok, qcol] = multipletests(
                p.loc[ok],
                alpha=ALPHA,
                method="fdr_bh",
            )[1]

    df["sig_MW_FDR05"] = df["mannwhitney_FDR_q8"] < ALPHA
    df["sig_genotype_FDR05"] = df["genotype_FDR_q8"] < ALPHA
    df["sig_logit_FDR05"] = df["logit_FDR_q8"] < ALPHA

    df["any_FDR05"] = (
        df["sig_MW_FDR05"]
        | df["sig_genotype_FDR05"]
        | df["sig_logit_FDR05"]
    )

    df["direction_and_any_FDR05"] = (
        df["direction_matches_expected"] & df["any_FDR05"]
    )

    return df


def run_system(df, system):
    rows = []
    for i, h in enumerate(HYPOTHESES, start=1):
        rows.append(run_one_hypothesis(df, h, system, i))
    return add_fdr(pd.DataFrame(rows))


# ======================================================================
# 10. CROSS-SYSTEM SUMMARY
# ======================================================================

def replication_summary(new_res, old_res):
    n = new_res.set_index("hypothesis_id")
    o = old_res.set_index("hypothesis_id")

    rows = []

    for h in HYPOTHESES:
        hid = h["hypothesis_id"]
        nr = n.loc[hid]
        orow = o.loc[hid]

        same_expected_direction = bool(
            nr["observed_direction"]
            == orow["observed_direction"]
            == h["expected_direction"]
        )

        new_any_fdr = bool(nr["any_FDR05"])
        old_any_fdr = bool(orow["any_FDR05"])

        both_fdr = bool(
            same_expected_direction and new_any_fdr and old_any_fdr
        )

        both_ci = bool(
            nr["CI_excludes_0"] and orow["CI_excludes_0"]
        )

        if both_fdr and both_ci:
            status = "STRONG CONCORDANT CROSS-SYSTEM SUPPORT"
        elif both_fdr:
            status = "CONCORDANT + FDR-SUPPORTED IN BOTH"
        elif same_expected_direction and old_any_fdr:
            if OLD_WAS_UNSEEN_WHEN_HYPOTHESES_WERE_FROZEN:
                status = "DIRECTIONALLY CONCORDANT + OLD VALIDATION FDR SUPPORT"
            else:
                status = "DIRECTIONALLY CONCORDANT + OLD RETROSPECTIVE FDR SUPPORT"
        elif same_expected_direction and new_any_fdr:
            status = "DIRECTIONALLY CONCORDANT + NEW FDR SUPPORT ONLY"
        elif same_expected_direction:
            status = "DIRECTIONALLY CONCORDANT; NOT FDR-SUPPORTED IN BOTH"
        else:
            status = "DIRECTION DISCORDANT / NOT REPLICATED"

        rows.append(
            {
                "hypothesis_id": hid,
                "pair_label": h["pair_label"],
                "SNP": h["SNP"],
                "gene": h["gene"],
                "expected_direction": h["expected_direction"],
                "NEW_subtypes": nr["subtypes"],
                "OLD_subtypes": orow["subtypes"],
                "NEW_n": nr["n_phenotype"],
                "OLD_n": orow["n_phenotype"],
                "NEW_mean_dosage": nr["phenotype_mean_dosage"],
                "OLD_mean_dosage": orow["phenotype_mean_dosage"],
                "NEW_rest_mean_dosage": nr["rest_mean_dosage"],
                "OLD_rest_mean_dosage": orow["rest_mean_dosage"],
                "NEW_effect_vs_rest": nr["mean_difference_vs_rest"],
                "OLD_effect_vs_rest": orow["mean_difference_vs_rest"],
                "NEW_effect_vs_overall": nr["enrichment_vs_overall"],
                "OLD_effect_vs_overall": orow["enrichment_vs_overall"],
                "NEW_direction": nr["observed_direction"],
                "OLD_direction": orow["observed_direction"],
                "same_expected_direction": same_expected_direction,
                "NEW_MW_p": nr["mannwhitney_p"],
                "NEW_MW_q8": nr["mannwhitney_FDR_q8"],
                "OLD_MW_p": orow["mannwhitney_p"],
                "OLD_MW_q8": orow["mannwhitney_FDR_q8"],
                "NEW_genotype_p": nr["genotype_dist_p"],
                "NEW_genotype_q8": nr["genotype_FDR_q8"],
                "OLD_genotype_p": orow["genotype_dist_p"],
                "OLD_genotype_q8": orow["genotype_FDR_q8"],
                "NEW_adjusted_OR": nr["logit_OR"],
                "NEW_adjusted_OR_CI95_low": nr["logit_OR_CI95_low"],
                "NEW_adjusted_OR_CI95_high": nr["logit_OR_CI95_high"],
                "NEW_adjusted_p": nr["logit_p"],
                "NEW_adjusted_q8": nr["logit_FDR_q8"],
                "OLD_adjusted_OR": orow["logit_OR"],
                "OLD_adjusted_OR_CI95_low": orow["logit_OR_CI95_low"],
                "OLD_adjusted_OR_CI95_high": orow["logit_OR_CI95_high"],
                "OLD_adjusted_p": orow["logit_p"],
                "OLD_adjusted_q8": orow["logit_FDR_q8"],
                "NEW_CI_excludes_0": nr["CI_excludes_0"],
                "OLD_CI_excludes_0": orow["CI_excludes_0"],
                "NEW_any_FDR05": new_any_fdr,
                "OLD_any_FDR05": old_any_fdr,
                "both_systems_FDR05": both_fdr,
                "status": status,
            }
        )

    return pd.DataFrame(rows)


# ======================================================================
# 11. FOREST PLOT
# ======================================================================

def forest_plot(rep, new_res, old_res, out_path):
    """
    Plot target-subtype mean dosage shift vs overall cohort.
    NEW and OLD both include bootstrap 95% CIs.
    """
    y = np.arange(len(rep))

    fig, ax = plt.subplots(figsize=(11.5, 0.95 * len(rep) + 3.2))
    ax.axvline(0, lw=1, ls="--", color="black", alpha=0.7)

    nidx = new_res.set_index("hypothesis_id")
    oidx = old_res.set_index("hypothesis_id")

    new_effect = []
    new_lo = []
    new_hi = []
    old_effect = []
    old_lo = []
    old_hi = []

    for hid in rep["hypothesis_id"]:
        nr = nidx.loc[hid]
        orow = oidx.loc[hid]

        new_effect.append(nr["enrichment_vs_overall"])
        new_lo.append(nr["bootstrap_CI95_low"])
        new_hi.append(nr["bootstrap_CI95_high"])

        old_effect.append(orow["enrichment_vs_overall"])
        old_lo.append(orow["bootstrap_CI95_low"])
        old_hi.append(orow["bootstrap_CI95_high"])

    new_effect = np.asarray(new_effect, dtype=float)
    new_lo = np.asarray(new_lo, dtype=float)
    new_hi = np.asarray(new_hi, dtype=float)
    old_effect = np.asarray(old_effect, dtype=float)
    old_lo = np.asarray(old_lo, dtype=float)
    old_hi = np.asarray(old_hi, dtype=float)

    new_xerr = np.vstack([new_effect - new_lo, new_hi - new_effect])
    old_xerr = np.vstack([old_effect - old_lo, old_hi - old_effect])

    ax.errorbar(
        new_effect,
        y - 0.12,
        xerr=new_xerr,
        fmt="o",
        ms=5,
        capsize=3,
        label="NEW TEST7 (95% bootstrap CI)",
    )

    ax.errorbar(
        old_effect,
        y + 0.12,
        xerr=old_xerr,
        fmt="s",
        ms=5,
        capsize=3,
        label="OLD NP TEST9 (95% bootstrap CI)",
    )

    labels = [
        f"{r.hypothesis_id}: {r.SNP} ({r.expected_direction})\n{r.pair_label}"
        for _, r in rep.iterrows()
    ]

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()

    ax.set_xlabel(
        "Mean allele-dosage shift vs overall cohort\n"
        "(positive = enriched; negative = depleted)"
    )
    ax.set_title(
        "NEW TEST7 vs OLD NP TEST9 — Fixed 8 SNP Hypotheses",
        fontweight="bold",
    )
    ax.legend(fontsize=9)
    ax.grid(axis="x", alpha=0.2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close()


# ======================================================================
# 12. HYPOTHESIS-DEFINITION TABLE
# ======================================================================

def hypothesis_definition_table():
    rows = []
    for h in HYPOTHESES:
        rows.append(
            {
                "hypothesis_id": h["hypothesis_id"],
                "NEW_subtype": format_subtypes(h["new_subtypes"]),
                "OLD_subtype": format_subtypes(h["old_subtypes"]),
                "SNP": h["SNP"],
                "gene": h["gene"],
                "expected_direction": h["expected_direction"],
                "pair_label": h["pair_label"],
            }
        )
    return pd.DataFrame(rows)


# ======================================================================
# 13. MAIN
# ======================================================================

def main():
    print("=" * 100)
    print("NEW TEST7 -> OLD NP TEST9 : FIXED 8-SNP HYPOTHESIS ANALYSIS")
    print("=" * 100)

    print("\nFixed hypothesis family:")
    hyp_def = hypothesis_definition_table()
    print(hyp_def.to_string(index=False))

    if not OLD_WAS_UNSEEN_WHEN_HYPOTHESES_WERE_FROZEN:
        print(
            "\nIMPORTANT: OLD NP TEST9 is treated as already inspected. "
            "Cross-system q-values are therefore retrospective/exploratory."
        )

    # --------------------------------------------------------------
    # Load data
    # --------------------------------------------------------------
    new_df, new_path = load_system(
        NEW_BASE_DIR,
        NEW_CSV,
        "NEW TEST7",
    )
    old_df, old_path = load_system(
        OLD_BASE_DIR,
        OLD_CSV,
        "OLD NP TEST9",
    )

    # --------------------------------------------------------------
    # Validate required SNP columns
    # --------------------------------------------------------------
    required_snps = sorted({h["SNP"] for h in HYPOTHESES})

    for name, df in [("NEW", new_df), ("OLD", old_df)]:
        missing = [snp for snp in required_snps if snp not in df.columns]
        if missing:
            raise KeyError(f"{name}: missing required SNP columns: {missing}")

    # --------------------------------------------------------------
    # Save fixed hypothesis definition before any tests
    # --------------------------------------------------------------
    hyp_out = os.path.join(OUT_DIR, "fixed_8_hypothesis_definition.csv")
    hyp_def.to_csv(hyp_out, index=False)

    # --------------------------------------------------------------
    # Optional pathology pair verification
    # --------------------------------------------------------------
    pathology_available_new = all(c in new_df.columns for c in PATH_BIOMARKERS)
    pathology_available_old = all(c in old_df.columns for c in PATH_BIOMARKERS)

    path_out = None
    if pathology_available_new and pathology_available_old:
        path_df = pathology_pair_match_table(new_df, old_df)
        path_out = os.path.join(OUT_DIR, "pathology_pair_match_summary.csv")
        path_df.to_csv(path_out, index=False)

        print("\n" + "=" * 100)
        print("PATHOLOGY PAIR MATCH SUMMARY")
        print("=" * 100)
        print(path_df.to_string(index=False))
    else:
        print(
            "\nPathology-pair verification skipped because one or more "
            "14-marker pathology columns are unavailable."
        )

    # --------------------------------------------------------------
    # Run fixed family in NEW and OLD independently
    # --------------------------------------------------------------
    new_results = run_system(new_df, "NEW")
    old_results = run_system(old_df, "OLD")

    new_results["source_file"] = new_path
    old_results["source_file"] = old_path

    new_out = os.path.join(OUT_DIR, "NEW_TEST7_fixed_8_hypotheses.csv")
    old_out = os.path.join(OUT_DIR, "OLD_NP_TEST9_fixed_8_hypotheses.csv")

    new_results.to_csv(new_out, index=False)
    old_results.to_csv(old_out, index=False)

    # --------------------------------------------------------------
    # Cross-system summary
    # --------------------------------------------------------------
    rep = replication_summary(new_results, old_results)

    rep_out = os.path.join(OUT_DIR, "cross_system_replication_summary.csv")
    rep.to_csv(rep_out, index=False)

    # --------------------------------------------------------------
    # Compact paper/slide table
    # --------------------------------------------------------------
    compact_cols = [
        "hypothesis_id",
        "pair_label",
        "SNP",
        "expected_direction",
        "NEW_subtypes",
        "OLD_subtypes",
        "NEW_effect_vs_rest",
        "OLD_effect_vs_rest",
        "NEW_direction",
        "OLD_direction",
        "NEW_MW_p",
        "NEW_MW_q8",
        "OLD_MW_p",
        "OLD_MW_q8",
        "NEW_genotype_p",
        "NEW_genotype_q8",
        "OLD_genotype_p",
        "OLD_genotype_q8",
        "NEW_adjusted_OR",
        "NEW_adjusted_q8",
        "OLD_adjusted_OR",
        "OLD_adjusted_q8",
        "same_expected_direction",
        "both_systems_FDR05",
        "status",
    ]

    compact = rep[compact_cols].copy()
    compact_out = os.path.join(OUT_DIR, "paper_slide_summary.csv")
    compact.to_csv(compact_out, index=False)

    # --------------------------------------------------------------
    # Forest plot
    # --------------------------------------------------------------
    forest_out = os.path.join(
        OUT_DIR,
        "NEW_TEST7_OLD_NP_TEST9_fixed_8_forest.png",
    )
    forest_plot(rep, new_results, old_results, forest_out)

    # --------------------------------------------------------------
    # README
    # --------------------------------------------------------------
    readme = os.path.join(OUT_DIR, "READ_ME_interpretation.txt")

    with open(readme, "w") as f:
        f.write(
            "NEW TEST7 -> OLD NP TEST9 fixed 8-SNP hypothesis analysis\n"
            "=========================================================\n\n"
            "FIXED FAMILY\n"
            "------------\n"
        )
        f.write(hyp_def.to_string(index=False))
        f.write("\n\n")
        f.write(
            "STATISTICS\n"
            "----------\n"
            "1. Mann-Whitney U is two-sided: target subtype vs rest.\n"
            "2. Genotype distribution uses Fisher exact for a 2x2 observed table "
            "and chi-square otherwise.\n"
            "3. Bootstrap CI estimates target-subtype mean dosage minus overall "
            "cohort mean dosage.\n"
            "4. Logistic regression models subtype membership from SNP dosage, "
            "age, and sex; non-rs429358_C models additionally adjust for "
            "rs429358_C dosage when available.\n"
            "5. BH-FDR is applied over all 8 fixed hypotheses separately for NEW "
            "and OLD and separately for MW, genotype, and logistic tests.\n"
            "6. Expected direction is NOT used to make the p-value one-sided; it "
            "is checked after the two-sided test.\n\n"
            "INTERPRETATION\n"
            "--------------\n"
        )

        if OLD_WAS_UNSEEN_WHEN_HYPOTHESES_WERE_FROZEN:
            f.write(
                "The exact hypotheses were frozen before OLD NP TEST9 was inspected. "
                "OLD focused FDR may be described as a validation-family analysis, "
                "provided this is true in the real analysis history.\n"
            )
        else:
            f.write(
                "The analysis uses the conservative default that OLD NP TEST9 had "
                "already been inspected when these hypotheses were finalized. "
                "Therefore these focused p/q-values are retrospective/exploratory "
                "and must not be described as independent confirmatory replication.\n"
            )

        f.write(
            "\nDo not remove failed hypotheses after seeing the results; all 8 "
            "belong to the fixed multiple-testing family.\n"
        )

    # --------------------------------------------------------------
    # Console summary
    # --------------------------------------------------------------
    print("\n" + "=" * 100)
    print("CROSS-SYSTEM SUMMARY")
    print("=" * 100)
    print(compact.to_string(index=False))

    print("\nSaved outputs:")
    saved = [
        hyp_out,
        new_out,
        old_out,
        rep_out,
        compact_out,
        forest_out,
        readme,
    ]
    if path_out is not None:
        saved.insert(1, path_out)

    for x in saved:
        print(f"  {x}")


if __name__ == "__main__":
    main()