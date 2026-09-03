#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
old_cohort_pathology_scatter_plot.py

Subject-level frontal-vs-occipital NFT scatter plot for the validation
(OLD) cohort, restricted to ADNC-enriched cases and classified directly
from pathology -- no CONTINUUM subtype or stage is used anywhere in this
script.

Pipeline stage
--------------
Produces the OLD-cohort companion figure to the discovery-cohort
frontal/occipital scatter plot (dissertation Section "Independent
Pathology-Defined Validation of the Frontal/Occipital Signature"),
drawn in the same visual convention (colors, marker shapes, axis
geometry) as the NEW-cohort figure so the two are directly comparable
side by side.

ADNC-enriched case definition: CERAD B/C and Braak stage >= III (standard
criteria for substantial AD neuropathologic change).

Classification (independent of any model output):
    A_OccNFT   > A_FrontNFT  -> Occipital-biased
    A_FrontNFT > A_OccNFT    -> Frontal-biased
    A_FrontNFT == A_OccNFT   -> Tie

Plotted coordinates are log1p-transformed regional NFT counts.

Input
-----
The OLD-cohort neuropathology + SNP workbook (`OLD_XLSX` /
`CONTINUUM_OLD_XLSX` below), sheet `OLD_SHEET`.

Output
------
- A PNG scatter plot (`OUT_PNG`)
- A CSV of the classified subject-level cases (`OUT_CSV`)
"""

import os
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    "OLD_PATHOLOGY_PLOT_OUTPUT_DIR",
    os.path.join("outputs", "old_cohort", "pathology_defined_frontal_occipital"),
)
os.makedirs(OUT_DIR, exist_ok=True)

OUT_PNG = os.path.join(OUT_DIR, "OLD_direct_NFT_classification_NEW_matching_style.png")
OUT_CSV = os.path.join(OUT_DIR, "OLD_direct_NFT_classification_cases.csv")

# =============================================================================
# COLUMNS
# =============================================================================

FRONT_COL = "A_FrontNFT"
OCC_COL = "A_OccNFT"
CERAD_COL = "ADCERAD"
BRAAK_COL = "braak"

# =============================================================================
# VISUAL STYLE -- matched to the NEW-cohort figure
# =============================================================================

OCC_COLOR = "#C95746"    # red: Occipital-biased
FRONT_COLOR = "#8E5AAF"  # purple: Frontal-biased
TIE_COLOR = "#2ca02c"    # green x: tie
REF_COLOR = "#777777"    # gray dashed y = x reference line

POINT_SIZE = 42
ALPHA = 0.90


# =============================================================================
# HELPERS
# =============================================================================

def parse_braak_value(v):
    """Convert numeric or Roman-numeral Braak stage entries to a numeric stage."""
    if pd.isna(v):
        return np.nan
    s = str(v).strip().upper()
    roman = {"0": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}
    if s in roman:
        return roman[s]
    try:
        return float(s)
    except ValueError:
        return np.nan


def is_cerad_bc(v):
    """True if the CERAD score indicates neuritic plaque density B or C."""
    if pd.isna(v):
        return False
    s = str(v).strip().upper()
    return s in {"B", "C"} or s in {"2", "3"}


# =============================================================================
# MAIN
# =============================================================================

def main():
    if not os.path.isfile(OLD_XLSX):
        raise FileNotFoundError(OLD_XLSX)

    df = pd.read_excel(OLD_XLSX, sheet_name=OLD_SHEET)

    required = [FRONT_COL, OCC_COL, CERAD_COL, BRAAK_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError("Missing required OLD pathology columns:\n" + "\n".join(missing))

    # -------------------------------------------------------------------
    # Numeric pathology values
    # -------------------------------------------------------------------
    df[FRONT_COL] = pd.to_numeric(df[FRONT_COL], errors="coerce")
    df[OCC_COL] = pd.to_numeric(df[OCC_COL], errors="coerce")
    df["Braak_numeric"] = df[BRAAK_COL].apply(parse_braak_value)
    df["CERAD_BC"] = df[CERAD_COL].apply(is_cerad_bc)

    # -------------------------------------------------------------------
    # Operational ADNC-enriched filter: CERAD B/C + Braak >= III
    # -------------------------------------------------------------------
    adnc = df.loc[
        df["CERAD_BC"]
        & (df["Braak_numeric"] >= 3)
        & df[FRONT_COL].notna()
        & df[OCC_COL].notna()
    ].copy()

    # -------------------------------------------------------------------
    # Direct pathology phenotype -- no CONTINUUM subtype assignment used
    # -------------------------------------------------------------------
    adnc["log1p_Frontal_NFT"] = np.log1p(adnc[FRONT_COL])
    adnc["log1p_Occipital_NFT"] = np.log1p(adnc[OCC_COL])
    adnc["NFT_bias_front_minus_occ"] = (
        adnc["log1p_Frontal_NFT"] - adnc["log1p_Occipital_NFT"]
    )

    adnc["NFT_bias_group"] = np.select(
        [adnc[FRONT_COL] > adnc[OCC_COL], adnc[OCC_COL] > adnc[FRONT_COL]],
        ["Frontal-biased", "Occipital-biased"],
        default="Tie",
    )

    n_occ = int((adnc["NFT_bias_group"] == "Occipital-biased").sum())
    n_front = int((adnc["NFT_bias_group"] == "Frontal-biased").sum())
    n_tie = int((adnc["NFT_bias_group"] == "Tie").sum())

    print(f"Operational ADNC-enriched cases = {len(adnc)}")
    print(f"Occipital-biased = {n_occ}")
    print(f"Frontal-biased   = {n_front}")
    print(f"Tie              = {n_tie}")

    adnc.to_csv(OUT_CSV, index=False)

    # -------------------------------------------------------------------
    # Plot -- deliberately matched to the NEW-cohort figure's visual style
    # -------------------------------------------------------------------
    occ = adnc.loc[adnc["NFT_bias_group"] == "Occipital-biased"].copy()
    front = adnc.loc[adnc["NFT_bias_group"] == "Frontal-biased"].copy()
    tie = adnc.loc[adnc["NFT_bias_group"] == "Tie"].copy()

    fig, ax = plt.subplots(figsize=(7.2, 7.0))

    ax.scatter(
        occ["log1p_Occipital_NFT"], occ["log1p_Frontal_NFT"],
        s=POINT_SIZE, marker="o", color=OCC_COLOR, alpha=ALPHA, linewidths=0,
        label=f"Occipital-biased (n={n_occ})", zorder=3,
    )
    ax.scatter(
        front["log1p_Occipital_NFT"], front["log1p_Frontal_NFT"],
        s=POINT_SIZE, marker="o", color=FRONT_COLOR, alpha=ALPHA, linewidths=0,
        label=f"Frontal-biased (n={n_front})", zorder=3,
    )
    if len(tie) > 0:
        ax.scatter(
            tie["log1p_Occipital_NFT"], tie["log1p_Frontal_NFT"],
            s=POINT_SIZE + 5, marker="x", color=TIE_COLOR, alpha=0.95,
            linewidths=1.2, label=f"Tie (n={n_tie})", zorder=4,
        )

    # Shared axis range so the y = x reference line is visually meaningful
    all_vals = np.r_[
        adnc["log1p_Occipital_NFT"].to_numpy(float),
        adnc["log1p_Frontal_NFT"].to_numpy(float),
    ]
    all_vals = all_vals[np.isfinite(all_vals)]
    upper = max(5.0, float(np.ceil(all_vals.max() * 10) / 10 + 0.1))
    lower = -0.10

    ax.plot([0, upper], [0, upper], linestyle="--", color=REF_COLOR,
            linewidth=1.2, label="Frontal = Occipital", zorder=2)

    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_aspect("equal", adjustable="box")  # matches the NEW figure's geometry

    ax.set_xlabel("log1p occipital NFT", fontsize=11)
    ax.set_ylabel("log1p frontal NFT", fontsize=11)
    ax.set_title(
        "OLD: NFT\nDirect pathology-defined bias among ADNC-enriched cases",
        fontsize=12, fontweight="bold",
    )
    ax.grid(True, alpha=0.20)
    ax.legend(loc="upper left", frameon=True, fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved:")
    print(OUT_PNG)
    print(OUT_CSV)


if __name__ == "__main__":
    main()
