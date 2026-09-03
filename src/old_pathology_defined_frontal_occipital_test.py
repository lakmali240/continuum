#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
old_pathology_defined_frontal_occipital_test.py

Independent OLD-cohort validation of the frontal/occipital candidate SNPs,
using a case definition and classification rule that share no computational
machinery with CONTINUUM.

Pipeline stage
--------------
This is the second, confirmatory step of the frontal/occipital validation
pathway (dissertation Section "Independent Pathology-Defined Validation of
the Frontal/Occipital Signature"). No OLD-cohort CONTINUUM subtype label is
used anywhere in this script:

    1. OLD subjects are filtered to an ADNC-enriched subgroup (CERAD B/C
       and Braak stage >= III).
    2. Each subject is classified directly from regional NFT counts as
       frontal-biased, occipital-biased, or tied, using
       bias = log1p(A_FrontNFT) - log1p(A_OccNFT).
    3. The four candidate SNPs nominated purely from the NEW-cohort
       discovery scan (`new_cohort_s4_vs_s5_full_snp_scan.py`) are tested
       against this pathology-defined split: bootstrap CI, Mann-Whitney U,
       genotype-distribution test, and a two-sided permutation test.

Effect-size convention: `OLD_effect_Occ_minus_Frontal = mean_dosage
(Occipital-biased) - mean_dosage(Frontal-biased)`. Positive values indicate
higher dosage in the occipital-biased group.

Input
-----
The OLD-cohort neuropathology + SNP workbook (`OLD_XLSX` /
`CONTINUUM_OLD_XLSX` below), sheet `OLD_SHEET`.

Output
------
CSV tables (classified subjects, per-SNP test results, a compact "slide"
table) and two figures (a pathology scatter plot and a forest plot) under
`OUT_DIR`.
"""

import os
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION
# =============================================================================

OLD_XLSX = os.environ.get(
    "CONTINUUM_OLD_XLSX",
    os.path.join("data", "old_cohort", "NP_manual_count_and_SNP_data.xlsx"),
)
OLD_SHEET = os.environ.get("CONTINUUM_OLD_SHEET", "Connected and refined")

OUT_DIR = os.environ.get(
    "OLD_FRONTOCC_OUTPUT_DIR",
    os.path.join("outputs", "old_cohort", "pathology_defined_frontal_occipital"),
)
os.makedirs(OUT_DIR, exist_ok=True)

FRONT_NFT = "A_FrontNFT"
OCC_NFT = "A_OccNFT"
CERAD_COL = "ADCERAD"
BRAAK_COL = "braak"

# Candidate SNPs frozen from the NEW-cohort discovery scan (unchanged here).
TARGET_SNPS = ["rs7767350_T", "rs12590654_A", "rs7384878_C", "rs429358_C"]

N_BOOT = 10000
N_PERM = 20000
SEED = 42
ALPHA = 0.05


# =============================================================================
# HELPERS
# =============================================================================

def bh_fdr(p):
    """Benjamini-Hochberg FDR, ignoring NaNs."""
    p = np.asarray(p, dtype=float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        q[ok] = multipletests(p[ok], method="fdr_bh", alpha=ALPHA)[1]
    return q


def is_cerad_bc(series):
    """True where the CERAD score indicates neuritic plaque density B or C."""
    x = series.fillna("").astype(str).str.strip().str.upper()
    return x.str.startswith("B") | x.str.startswith("C")


def classify(df):
    """Assign each subject to the ADNC-enriched subgroup and, within it, to
    a frontal-biased / occipital-biased / tied NFT phenotype -- entirely
    independent of any CONTINUUM subtype label."""
    d = df.copy()
    d[FRONT_NFT] = pd.to_numeric(d[FRONT_NFT], errors="coerce")
    d[OCC_NFT] = pd.to_numeric(d[OCC_NFT], errors="coerce")
    braak = pd.to_numeric(d[BRAAK_COL], errors="coerce")

    d["ADNC_operational_included"] = is_cerad_bc(d[CERAD_COL]) & (braak >= 3)
    d["NFT_bias_log_front_minus_occ"] = (
        np.log1p(d[FRONT_NFT]) - np.log1p(d[OCC_NFT])
    )

    d["Direct_NFT_group"] = "Not_in_ADNC_set"
    in_set = d["ADNC_operational_included"] & np.isfinite(d["NFT_bias_log_front_minus_occ"])
    d.loc[in_set & (d["NFT_bias_log_front_minus_occ"] < 0), "Direct_NFT_group"] = "Occipital-biased"
    d.loc[in_set & (d["NFT_bias_log_front_minus_occ"] > 0), "Direct_NFT_group"] = "Frontal-biased"
    d.loc[in_set & (d["NFT_bias_log_front_minus_occ"] == 0), "Direct_NFT_group"] = "Tie_excluded"
    return d


def bootstrap_ci(x, y, seed):
    """Percentile bootstrap 95% CI for the difference in group means."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    rng = np.random.default_rng(seed)
    vals = np.empty(N_BOOT)
    for i in range(N_BOOT):
        vals[i] = (
            rng.choice(x, len(x), replace=True).mean()
            - rng.choice(y, len(y), replace=True).mean()
        )
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return float(lo), float(hi)


def perm_p(x, y, seed):
    """Two-sided permutation test on the difference in group means."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    observed = x.mean() - y.mean()
    pooled = np.r_[x, y]
    n_x = len(x)

    rng = np.random.default_rng(seed)
    n_as_extreme = 0
    for _ in range(N_PERM):
        shuffled = rng.permutation(pooled)
        stat = shuffled[:n_x].mean() - shuffled[n_x:].mean()
        n_as_extreme += abs(stat) >= abs(observed)

    return float((n_as_extreme + 1) / (N_PERM + 1))


def genotype_test(x, y):
    """Genotype-category (0/1/2 dosage) association test: Fisher's exact
    test for 2x2 tables, chi-square otherwise (flagging low expected
    counts)."""
    cx = [int((x == g).sum()) for g in (0, 1, 2)]
    cy = [int((y == g).sum()) for g in (0, 1, 2)]
    table = np.array([cx, cy], dtype=int)
    table = table[:, table.sum(axis=0) > 0]

    if table.shape[1] <= 1:
        return "Invariant", np.nan, cx, cy
    if table.shape == (2, 2):
        _, p = fisher_exact(table)
        return "Fisher_exact", float(p), cx, cy
    try:
        _, p, _, expected = chi2_contingency(table, correction=False)
        name = "Chi_square_sparse" if np.any(expected < 5) else "Chi_square"
        return name, float(p), cx, cy
    except Exception:
        return "Chi_square_failed", np.nan, cx, cy


def analyze(occ, front, snp, i):
    """Run the full pathology-defined comparison for one candidate SNP."""
    x = pd.to_numeric(occ[snp], errors="coerce").dropna().to_numpy(dtype=float)
    y = pd.to_numeric(front[snp], errors="coerce").dropna().to_numpy(dtype=float)

    effect = float(x.mean() - y.mean())
    lo, hi = bootstrap_ci(x, y, SEED + i)
    mw = mannwhitneyu(x, y, alternative="two-sided", method="auto")
    gname, gp, cx, cy = genotype_test(x, y)
    pp = perm_p(x, y, SEED + 1000 + i)

    return {
        "SNP": snp,
        "n_Occipital": len(x),
        "n_Frontal": len(y),
        "mean_dosage_Occipital": float(x.mean()),
        "mean_dosage_Frontal": float(y.mean()),
        "OLD_effect_Occ_minus_Frontal": effect,
        "Direction": (
            "Occipital enriched" if effect > 0
            else "Frontal enriched" if effect < 0
            else "Equal"
        ),
        "bootstrap_CI_low": lo,
        "bootstrap_CI_high": hi,
        "CI_excludes_0": bool((lo > 0) or (hi < 0)),
        "MW_U": float(mw.statistic),
        "MW_p": float(mw.pvalue),
        "Genotype_test": gname,
        "Genotype_p": gp,
        "Permutation_p": pp,
        "Occ_dosage0_n": cx[0], "Occ_dosage1_n": cx[1], "Occ_dosage2_n": cx[2],
        "Front_dosage0_n": cy[0], "Front_dosage1_n": cy[1], "Front_dosage2_n": cy[2],
    }


def sig(r):
    """Compact label summarizing which tests survive FDR vs. nominal p<0.05."""
    tags = []
    if r["MW_FDR_q"] < 0.05:
        tags.append("MW FDR")
    elif r["MW_p"] < 0.05:
        tags.append("MW nominal only")
    if r["Genotype_FDR_q"] < 0.05:
        tags.append("Genotype FDR")
    elif r["Genotype_p"] < 0.05:
        tags.append("Genotype nominal only")
    if r["Permutation_FDR_q"] < 0.05:
        tags.append("Permutation FDR")
    elif r["Permutation_p"] < 0.05:
        tags.append("Permutation nominal only")
    return "; ".join(tags) if tags else "None"


def pathology_plot(d, path):
    """Subject-level frontal-vs-occipital NFT scatter, colored by the direct
    pathology classification."""
    x = d[d["Direct_NFT_group"].isin(["Occipital-biased", "Frontal-biased", "Tie_excluded"])]
    fig, ax = plt.subplots(figsize=(8, 7))

    spec = {
        "Occipital-biased": ("o", "Occipital-biased"),
        "Frontal-biased": ("^", "Frontal-biased"),
        "Tie_excluded": ("x", "Tie"),
    }
    for group, (marker, label) in spec.items():
        s = x[x["Direct_NFT_group"] == group]
        ax.scatter(
            np.log1p(s[OCC_NFT]), np.log1p(s[FRONT_NFT]),
            marker=marker, s=38, alpha=0.75, label=f"{label} (n={len(s)})",
        )

    vals = np.r_[np.log1p(x[OCC_NFT].dropna()), np.log1p(x[FRONT_NFT].dropna())]
    if len(vals):
        lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
        ax.plot([lo, hi], [lo, hi], "--", lw=1.2, label="Frontal = Occipital")

    ax.set_xlabel(f"log1p(Occipital NFT: {OCC_NFT})")
    ax.set_ylabel(f"log1p(Frontal NFT: {FRONT_NFT})")
    ax.set_title(
        "OLD original pathology: direct frontal-vs-occipital NFT classification\n"
        "Operational ADNC filter: CERAD B/C + Braak >= III"
    )
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def forest(res, path):
    """Forest plot of mean-dosage differences with bootstrap 95% CIs; SNPs
    nominal on Mann-Whitney (p < 0.05) are ringed."""
    p = res.sort_values("OLD_effect_Occ_minus_Frontal", ascending=False).copy()
    y = np.arange(len(p))
    effect = p["OLD_effect_Occ_minus_Frontal"].to_numpy(dtype=float)
    lo = p["bootstrap_CI_low"].to_numpy(dtype=float)
    hi = p["bootstrap_CI_high"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(9, max(5, len(p) * 0.7 + 2)))
    ax.errorbar(effect, y, xerr=np.vstack([effect - lo, hi - effect]), fmt="o", capsize=3, lw=1.3)

    nominal = (p["MW_p"] < 0.05).to_numpy(dtype=bool)
    if nominal.any():
        ax.scatter(effect[nominal], y[nominal], s=105, facecolors="none",
                   edgecolors="black", lw=1.4, zorder=5)

    ax.axvline(0, ls="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(p["SNP"])
    ax.invert_yaxis()
    ax.set_xlabel(
        "OLD mean dosage difference: Occipital-biased - Frontal-biased\n"
        "Positive = Occipital enriched | Negative = Frontal enriched"
    )
    ax.set_title(
        "OLD independent validation: direct pathology-defined NFT bias\n"
        "open ring = nominal two-sided MW p < 0.05",
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================

def main():
    df = pd.read_excel(OLD_XLSX, sheet_name=OLD_SHEET)
    d = classify(df)
    d.to_csv(os.path.join(OUT_DIR, "01_OLD_ADNC_direct_NFT_classification_all_subjects.csv"), index=False)
    pathology_plot(d, os.path.join(OUT_DIR, "02_OLD_direct_NFT_pathology_scatter.png"))

    occ = d[d["Direct_NFT_group"] == "Occipital-biased"].copy()
    front = d[d["Direct_NFT_group"] == "Frontal-biased"].copy()
    tie = d[d["Direct_NFT_group"] == "Tie_excluded"].copy()
    print(f"OLD direct pathology groups: Occipital={len(occ)}, Frontal={len(front)}, Tie={len(tie)}")

    missing = [s for s in TARGET_SNPS if s not in d.columns]
    if missing:
        raise KeyError("Missing SNPs in OLD workbook: " + ", ".join(missing))

    res = pd.DataFrame([analyze(occ, front, s, i) for i, s in enumerate(TARGET_SNPS)])
    res["MW_FDR_q"] = bh_fdr(res["MW_p"])
    res["Genotype_FDR_q"] = bh_fdr(res["Genotype_p"])
    res["Permutation_FDR_q"] = bh_fdr(res["Permutation_p"])
    res.insert(0, "H", [f"H{i + 1}" for i in range(len(res))])
    res["Significant_test(s)"] = [sig(r) for _, r in res.iterrows()]
    res.to_csv(os.path.join(OUT_DIR, "03_OLD_TARGET_4_SNP_full_table.csv"), index=False)

    slide = res[[
        "H", "SNP", "Direction", "OLD_effect_Occ_minus_Frontal",
        "MW_p", "MW_FDR_q", "Genotype_p", "Genotype_FDR_q",
        "Permutation_p", "Permutation_FDR_q", "Significant_test(s)",
    ]]
    slide.to_csv(os.path.join(OUT_DIR, "04_OLD_TARGET_4_SNP_slide_table.csv"), index=False)

    forest(res, os.path.join(OUT_DIR, "05_OLD_TARGET_4_SNP_forest.png"))

    print("\nOLD slide table:\n", slide.to_string(index=False))
    print("\nOutputs:", OUT_DIR)


if __name__ == "__main__":
    main()
