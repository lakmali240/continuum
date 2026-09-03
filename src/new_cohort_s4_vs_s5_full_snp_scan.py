#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
new_cohort_s4_vs_s5_full_snp_scan.py

Discovery-cohort (NEW) full SNP scan: subtype S4 (occipital-tau dominant)
versus subtype S5 (frontal-tau dominant).

Pipeline stage
--------------
This is the *first* step of the chapter's frontal/occipital validation
pathway (dissertation Section "Independent Pathology-Defined Validation
of the Frontal/Occipital Signature"). It runs entirely within the NEW
(discovery) cohort and never looks at OLD-cohort data:

    1. Every informative SNP is tested S4-vs-S5 (mean dosage difference,
       bootstrap CI, Mann-Whitney U, genotype-distribution test).
    2. SNPs nominally suggestive in this scan (two-sided MW p < 0.10) are
       written out as a "suggestive" candidate list.
    3. SNPs previously flagged in the literature as more closely tied to
       LATE-NC/TDP-43 than to AD tau pathology (rs1990622, rs5848) are
       excluded from the primary AD-focused candidate family by default,
       but are still reported separately so the exclusion is auditable.

Four of the SNPs nominated here (rs7767350_T, rs12590654_A, rs7384878_C,
rs429358_C) are the ones carried forward, unchanged, into the independent
OLD-cohort pathology-defined test in
`old_pathology_defined_frontal_occipital_test.py`. Candidate selection is
performed using NEW data only, before OLD results are inspected, so that
the OLD-cohort test is a genuine out-of-sample replication rather than a
re-fit.

Input
-----
`subject_results_full.csv`, the per-subject CONTINUUM output produced by
`continuum_train_new_cohort.py` (must contain a `continuum_subtype` column
and one dosage column per informative SNP, named `rsID_ALLELE`).

Output
------
CSV tables and forest plots under `NEW_DISCOVERY_OUTPUT_DIR` (see the
environment variables below), including the full-scan table that underlies
the "Direct S4-versus-S5 mean-dosage difference" figure and the NEW-cohort
half of the pre-pooling comparison table.

Effect-size convention: `effect_S4_minus_S5 = mean_dosage(S4) -
mean_dosage(S5)`. Positive values indicate higher dosage in the occipital
(S4) group; negative values indicate higher dosage in the frontal (S5)
group.
"""

import glob
import os
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION
# =============================================================================
# All paths can be overridden with environment variables so the script runs
# unmodified on any machine; the defaults assume the repo's own data/output
# layout (see README.md).

NEW_RESULTS_DIR = os.environ.get(
    "CONTINUUM_NEW_RESULTS_DIR",
    os.path.join("outputs", "new_cohort"),
)
OUT_DIR = os.environ.get(
    "S4_S5_SCAN_OUTPUT_DIR",
    os.path.join("outputs", "new_cohort", "s4_vs_s5_full_snp_scan"),
)
os.makedirs(OUT_DIR, exist_ok=True)

# Set explicitly only if auto-detection under NEW_RESULTS_DIR finds more
# than one subject_results_full.csv (e.g. several training runs kept side
# by side).
NEW_SUBJECT_CSV = os.environ.get("NEW_SUBJECT_CSV") or None

# =============================================================================
# SUBTYPE / SNP DEFINITIONS
# =============================================================================

SUBTYPE_COL = "continuum_subtype"
OCC_SUBTYPE = 4    # occipital-biased subtype (cross-cohort correspondence table)
FRONT_SUBTYPE = 5  # frontal-predominant subtype

DISCOVERY_MW_P_CUTOFF = 0.10   # nominal screening threshold for "suggestive"
MAX_SUGGESTIVE_SNPS = None     # optional cap on candidate list length

# SNPs with a more established role in LATE-NC/TDP-43 pathology than in
# amyloid/tau AD pathology; kept in the full scan but excluded from the
# primary AD-focused candidate family by default (see docstring above).
LATE_TDP43_FLAG_SNPS = {"rs1990622_G", "rs5848_T"}
EXCLUDE_LATE_TDP43_FROM_PRIMARY = True

N_BOOT = 10000
SEED = 42
ALPHA = 0.05


# =============================================================================
# HELPERS
# =============================================================================

def resolve_subject_csv(base_dir, explicit=None):
    """Locate subject_results_full.csv under base_dir, or use an explicit path."""
    if explicit:
        if not os.path.isfile(explicit):
            raise FileNotFoundError(explicit)
        return explicit

    direct = os.path.join(base_dir, "subject_results_full.csv")
    if os.path.isfile(direct):
        return direct

    matches = sorted(
        glob.glob(os.path.join(base_dir, "**", "subject_results_full.csv"), recursive=True)
    )
    if not matches:
        raise FileNotFoundError(f"No subject_results_full.csv found under:\n{base_dir}")
    if len(matches) > 1:
        raise RuntimeError(
            "Multiple subject_results_full.csv files found; set NEW_SUBJECT_CSV "
            "explicitly:\n" + "\n".join(matches)
        )
    return matches[0]


def normalize_subtype(series):
    """Accept subtype labels given as numeric (4/5) or as strings (e.g. 'S4')."""
    num = pd.to_numeric(series, errors="coerce")
    missing = num.isna()
    if missing.any():
        extracted = series.astype(str).str.extract(r"(\d+)", expand=False)
        num.loc[missing] = pd.to_numeric(extracted.loc[missing], errors="coerce")
    return num


def detect_snps(df):
    """Return all dosage columns named like rs<digits>_<allele>."""
    pat = re.compile(r"^rs\d+_[ACGT]$")
    return [c for c in df.columns if pat.match(str(c))]


def bh_fdr(pvals):
    """Benjamini-Hochberg FDR, ignoring NaNs (Benjamini & Hochberg, 1995)."""
    p = np.asarray(pvals, dtype=float)
    q = np.full(len(p), np.nan, dtype=float)
    ok = np.isfinite(p)
    if ok.sum():
        q[ok] = multipletests(p[ok], alpha=ALPHA, method="fdr_bh")[1]
    return q


def bootstrap_ci(x, y, seed):
    """Percentile bootstrap 95% CI for the difference in group means."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)
    vals = np.empty(N_BOOT, dtype=float)
    for i in range(N_BOOT):
        xb = rng.choice(x, len(x), replace=True)
        yb = rng.choice(y, len(y), replace=True)
        vals[i] = xb.mean() - yb.mean()

    lo, hi = np.quantile(vals, [0.025, 0.975])
    return float(lo), float(hi)


def genotype_test(x, y):
    """Genotype-category (0/1/2 dosage) association test, choosing Fisher's
    exact test for 2x2 tables and chi-square otherwise (flagging low expected
    counts)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    cx = [int((x == g).sum()) for g in (0, 1, 2)]
    cy = [int((y == g).sum()) for g in (0, 1, 2)]

    table = np.array([cx, cy], dtype=int)
    table2 = table[:, table.sum(axis=0) > 0]

    if table2.shape[1] <= 1:
        return "Invariant", np.nan, cx, cy

    if table2.shape == (2, 2):
        try:
            _, p = fisher_exact(table2)
            return "Fisher_exact", float(p), cx, cy
        except Exception:
            return "Fisher_exact_failed", np.nan, cx, cy

    try:
        _, p, _, expected = chi2_contingency(table2, correction=False)
        name = "Chi_square_sparse" if np.any(expected < 5) else "Chi_square"
        return name, float(p), cx, cy
    except Exception:
        return "Chi_square_failed", np.nan, cx, cy


def compare_snp(occ, front, snp, i):
    """Run the full S4-vs-S5 comparison for one SNP: effect size, bootstrap
    CI, Mann-Whitney U test, and genotype-distribution test."""
    x = pd.to_numeric(occ[snp], errors="coerce").dropna().to_numpy(dtype=float)
    y = pd.to_numeric(front[snp], errors="coerce").dropna().to_numpy(dtype=float)

    row = {
        "SNP": snp,
        "n_Occipital_S4": len(x),
        "n_Frontal_S5": len(y),
        "mean_dosage_Occipital_S4": np.nan,
        "mean_dosage_Frontal_S5": np.nan,
        "effect_S4_minus_S5": np.nan,
        "Direction": "NA",
        "bootstrap_CI_low": np.nan,
        "bootstrap_CI_high": np.nan,
        "CI_excludes_0": False,
        "MW_U": np.nan,
        "MW_p": np.nan,
        "Genotype_test": "",
        "Genotype_p": np.nan,
        "S4_dosage0_n": 0, "S4_dosage1_n": 0, "S4_dosage2_n": 0,
        "S5_dosage0_n": 0, "S5_dosage1_n": 0, "S5_dosage2_n": 0,
        "LATE_TDP43_flag": snp in LATE_TDP43_FLAG_SNPS,
    }

    if len(x) == 0 or len(y) == 0:
        return row

    row["mean_dosage_Occipital_S4"] = float(x.mean())
    row["mean_dosage_Frontal_S5"] = float(y.mean())

    effect = float(x.mean() - y.mean())
    row["effect_S4_minus_S5"] = effect
    row["Direction"] = (
        "Higher in Occipital Tau" if effect > 0
        else "Higher in Frontal Tau" if effect < 0
        else "Equal"
    )

    pooled = np.r_[x, y]
    if np.unique(pooled).size <= 1:
        row["bootstrap_CI_low"] = 0.0
        row["bootstrap_CI_high"] = 0.0
        return row

    lo, hi = bootstrap_ci(x, y, SEED + i)
    row["bootstrap_CI_low"] = lo
    row["bootstrap_CI_high"] = hi
    row["CI_excludes_0"] = bool((lo > 0) or (hi < 0))

    try:
        mw = mannwhitneyu(x, y, alternative="two-sided", method="auto")
        row["MW_U"] = float(mw.statistic)
        row["MW_p"] = float(mw.pvalue)
    except Exception:
        pass

    gname, gp, cx, cy = genotype_test(x, y)
    row["Genotype_test"] = gname
    row["Genotype_p"] = gp
    row["S4_dosage0_n"], row["S4_dosage1_n"], row["S4_dosage2_n"] = cx
    row["S5_dosage0_n"], row["S5_dosage1_n"], row["S5_dosage2_n"] = cy

    return row


def forest_plot(df, filename, title):
    """Forest plot of mean-dosage differences with bootstrap 95% CIs; SNPs
    nominal on Mann-Whitney (p < 0.05) are ringed."""
    p = df[np.isfinite(df["effect_S4_minus_S5"])].copy()
    if len(p) == 0:
        return
    p = p.sort_values("effect_S4_minus_S5", ascending=False)

    y = np.arange(len(p))
    effect = p["effect_S4_minus_S5"].to_numpy(dtype=float)
    lo = p["bootstrap_CI_low"].to_numpy(dtype=float)
    hi = p["bootstrap_CI_high"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(10, max(6, len(p) * 0.36 + 2.5)))
    ax.errorbar(effect, y, xerr=np.vstack([effect - lo, hi - effect]),
                fmt="o", capsize=3, linewidth=1.2)

    nominal = (p["MW_p"] < 0.05).fillna(False).to_numpy(dtype=bool)
    if nominal.any():
        ax.scatter(effect[nominal], y[nominal], s=90, facecolors="none",
                   edgecolors="black", linewidths=1.3, zorder=5)

    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(p["SNP"])
    ax.invert_yaxis()
    ax.set_xlabel(
        "Mean allele-dosage difference: S4 Occipital - S5 Frontal\n"
        "Positive = higher in S4 Occipital; Negative = higher in S5 Frontal"
    )
    ax.set_title(title + "\nopen ring = nominal two-sided MW p < 0.05", fontweight="bold")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================

def main():
    csv_path = resolve_subject_csv(NEW_RESULTS_DIR, NEW_SUBJECT_CSV)
    df = pd.read_csv(csv_path)

    if SUBTYPE_COL not in df.columns:
        raise KeyError(f"Missing subtype column: {SUBTYPE_COL}")

    subtype = normalize_subtype(df[SUBTYPE_COL])
    occ = df.loc[subtype == OCC_SUBTYPE].copy()
    front = df.loc[subtype == FRONT_SUBTYPE].copy()

    print(f"NEW file: {csv_path}")
    print(f"S4 Occipital n = {len(occ)}")
    print(f"S5 Frontal   n = {len(front)}")

    snps = detect_snps(df)
    rows = [compare_snp(occ, front, snp, i) for i, snp in enumerate(snps)]
    res = pd.DataFrame(rows)

    res["MW_FDR_q"] = bh_fdr(res["MW_p"])
    res["Genotype_FDR_q"] = bh_fdr(res["Genotype_p"])
    res["MW_nominal_p_lt_0.05"] = res["MW_p"] < 0.05
    res["MW_FDR_q_lt_0.05"] = res["MW_FDR_q"] < 0.05

    res = res.sort_values(["MW_p", "SNP"], na_position="last").reset_index(drop=True)
    res.insert(0, "NEW_MW_rank", np.arange(1, len(res) + 1))
    res.to_csv(os.path.join(OUT_DIR, "01_NEW_full_S4_vs_S5_SNP_scan.csv"), index=False)

    polymorphic = res[np.isfinite(res["MW_p"])].copy()
    suggestive = polymorphic[polymorphic["MW_p"] < DISCOVERY_MW_P_CUTOFF].copy()
    if MAX_SUGGESTIVE_SNPS is not None:
        suggestive = suggestive.head(int(MAX_SUGGESTIVE_SNPS))
    suggestive["Candidate_rule"] = f"NEW S4 vs S5 two-sided MW p < {DISCOVERY_MW_P_CUTOFF}"
    suggestive.to_csv(os.path.join(OUT_DIR, "02_NEW_all_suggestive_candidate_SNPs.csv"), index=False)

    primary = suggestive.copy()
    if EXCLUDE_LATE_TDP43_FROM_PRIMARY:
        primary = primary[~primary["LATE_TDP43_flag"]].copy()
    primary["Primary_family_reason"] = (
        "NEW-only suggestive SNP; pre-specified LATE/TDP-43 flagged "
        "markers excluded from the primary AD-focused family"
    )
    primary.to_csv(os.path.join(OUT_DIR, "03_NEW_PRIMARY_AD_focused_candidate_family.csv"), index=False)

    suggestive[suggestive["LATE_TDP43_flag"]].to_csv(
        os.path.join(OUT_DIR, "04_NEW_flagged_LATE_TDP43_candidates.csv"), index=False
    )

    forest_plot(res, os.path.join(OUT_DIR, "05_NEW_full_S4_vs_S5_forest.png"),
                "NEW discovery: S4 Occipital vs S5 Frontal")
    forest_plot(suggestive, os.path.join(OUT_DIR, "06_NEW_suggestive_candidate_forest.png"),
                "NEW discovery: candidate SNP family nominated for OLD validation")

    print("\nNEW suggestive family:")
    print(suggestive[["SNP", "effect_S4_minus_S5", "MW_p", "MW_FDR_q", "LATE_TDP43_flag"]]
          .to_string(index=False))

    print("\nPRIMARY AD-focused candidate family frozen before OLD:")
    print(primary[["SNP", "effect_S4_minus_S5", "MW_p", "LATE_TDP43_flag"]].to_string(index=False))

    print(f"\nOutputs written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
