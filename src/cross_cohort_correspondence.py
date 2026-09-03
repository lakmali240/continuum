#!/usr/bin/env python3
"""
cross_cohort_correspondence.py

Cross-cohort subtype correspondence between the independently trained NEW
(discovery) and OLD (validation) CONTINUUM models: harmonized joint UMAP
visualization plus two complementary, quantitative subtype-matching
procedures in the original (not UMAP-reduced) biomarker space.

Pipeline stage
--------------
Implements dissertation Section "Model-Blind Statistical Validation
Procedures" ("Cross-system subtype correspondence via harmonized UMAP")
and produces the figures and table underlying Section "Model Selection and
Cross-Cohort Subtype Correspondence". Because the NEW and OLD cohorts use
different measurement protocols (digital density vs. manual count),
subtypes cannot be matched by label index, and raw values are not directly
comparable; this script establishes the correspondence used by every other
downstream script (`snp_hypothesis_validation.py` in particular) and by
the trajectory-shape comparison in the chapter.

Reproducibility note
---------------------
This script's default `NEW_DIR` / `OLD_DIR` point at result directories
whose names indicate additional post-processing beyond a plain run of
`continuum_train_new_cohort.py` / `continuum_train_old_cohort.py` (a
"restage fix" step). That post-processing script was not included among
the files this repository was assembled from. If your own `NEW_DIR` /
`OLD_DIR` are the direct, unmodified outputs of the two training scripts,
results should be qualitatively similar but may not match a previously
published run exactly; track down and add the restage-fix step if exact
reproduction matters to you.

Outputs
-------
01_new_system_umap.png
02_old_system_umap.png
03_joint_system_umap_matches.png          # subjects + boundaries + centroids; NO match lines
03b_joint_system_umap_matches_clean.png  # boundaries + centroids; NO match lines
03c_joint_system_umap_centroids_only.png # centroids + matching links (retained)
03d_joint_system_umap_centroids_no_links.png # centroids only; NO match lines
03e_joint_system_umap_centroid_distance_matches.png # matches based ONLY on 14-D centroid distance
04_subtype_similarity_heatmap.png
04b_centroid_distance_heatmap.png
05_cross_system_subtype_summary.png
best_old_match_for_each_new_subtype.csv
best_new_match_for_each_old_subtype.csv
best_old_match_by_centroid_distance.csv
best_new_match_by_centroid_distance.csv
subtype_*_matrix.csv
*_umap_coordinates.csv
comparison_summary.json

Method
------
1. Read subject_results_full.csv from each output directory.
2. Use the same 14 canonical amyloid/NFT regional biomarkers.
3. Rank-Gaussian harmonize each biomarker within each system. This removes the
   incompatible units of digital density versus manual count while preserving
   relative regional patterns.
4. Fit separate UMAPs for within-system visualization.
5. Fit ONE joint UMAP to the concatenated harmonized data. Only this joint UMAP
   can be used to visually compare systems; two separately fitted UMAP spaces
   are not geometrically comparable.
6. Match subtypes in the original 14-D harmonized space, not by 2-D UMAP
   distance. The default similarity score is:

       60% subtype mean-profile similarity
       40% subtype distribution similarity

   Profile similarity = rescaled Spearman correlation between mean 14-marker
   subtype profiles.

   Distribution similarity = exponential transform of multivariate energy
   distance between all subjects in the two clusters.

7. ALSO compute a second, independent matching metric that uses ONLY the
   Euclidean distance between NEW and OLD subtype centroids in the original
   14-D harmonized biomarker space. Lower centroid distance means a closer
   subtype pair. For visualization only, this distance is also converted to
   a 0-to-1 centroid similarity using exp(-distance / median_distance).
   Best centroid-only matches are selected by MINIMUM centroid distance;
   UMAP 2-D distance is NOT used to decide these matches.

The OLD validation cohort is independently retrained and the amyloid channel
changes measurement meaning, so the output should be interpreted as conceptual
replication, not exact label identity.

Install dependency if needed:
    pip install umap-learn
"""

from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Rectangle
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import chi2, norm, spearmanr

try:
    import umap.umap_ as umap
except ImportError as exc:
    raise SystemExit(
        "Missing package 'umap-learn'. Install it with:\n"
        "    pip install umap-learn\n"
        "or:\n"
        "    conda install -c conda-forge umap-learn"
    ) from exc


# =============================================================================
# CONFIGURATION
# =============================================================================
# Defaults to the repo's own outputs/ layout; override with environment
# variables to point at a specific training run's output directory.
NEW_DIR = Path(os.environ.get(
    "CONTINUUM_NEW_RESULTS_DIR", os.path.join("outputs", "new_cohort")))
OLD_DIR = Path(os.environ.get(
    "CONTINUUM_OLD_RESULTS_DIR", os.path.join("outputs", "old_cohort")))
OUT_DIR = Path(os.environ.get(
    "CROSS_COHORT_OUTPUT_DIR",
    os.path.join("outputs", "cross_cohort_correspondence")))

ID_COL = "referenceno"
SUBTYPE_COL = "continuum_subtype"
PHI_COL = "continuum_phi"

RANDOM_STATE = 42
MIN_SUBTYPE_SIZE = 3
UMAP_MIN_DIST = 0.15
UMAP_METRIC = "euclidean"

PROFILE_WEIGHT = 0.60
DISTRIBUTION_WEIGHT = 0.40

# Larger centroid markers make labels such as O1/O4 easier to read.
# These settings are used by the centroid-only figures (03c and 03d).
CENTROID_ONLY_NEW_MARKER_SIZE = 320
CENTROID_ONLY_OLD_MARKER_SIZE = 390
CENTROID_ONLY_LABEL_FONTSIZE = 8.0
CENTROID_ONLY_LABEL_FONTSIZE_2DIGIT = 7.2

BIOMARKER_COLS = [
    "front_amydens", "temp_amydens", "par_amydens",
    "occ_amydens", "hip_amydens", "sub_amydens",
    "front_nftdens", "temp_nftdens", "par_nftdens", "occ_nftdens",
    "amy_nftdens", "hip_nftdens", "ent_nftdens", "sub_nftdens",
]

BIOMARKER_LABELS = [
    "Frontal amyloid", "Temporal amyloid", "Parietal amyloid",
    "Occipital amyloid", "Hippocampal amyloid", "Subiculum amyloid",
    "Frontal NFT", "Temporal NFT", "Parietal NFT", "Occipital NFT",
    "Amygdala NFT", "Hippocampal NFT", "Entorhinal NFT", "Subiculum NFT",
]

# Fallback if OLD subject_results_full.csv has source columns but not canonical.
OLD_SOURCE_MAP = {
    "front_amydens": "A_FrontNP",
    "temp_amydens": "A_TempNP",
    "par_amydens": "A_ParNP",
    "occ_amydens": "A_OccNP",
    "hip_amydens": "A_HipNP",
    "sub_amydens": "A_SubNP",
    "front_nftdens": "A_FrontNFT",
    "temp_nftdens": "A_TempNFT",
    "par_nftdens": "A_ParNFT",
    "occ_nftdens": "A_OccNFT",
    "amy_nftdens": "A_AmyNFT",
    "hip_nftdens": "A_HipNFT",
    "ent_nftdens": "A_EntNFT",
    "sub_nftdens": "A_SubNFT",
}


# =============================================================================
# DATA LOADING AND HARMONIZATION
# =============================================================================
def resolve_results_csv(root: Path) -> Path:
    """Locate subject_results_full.csv under a training run's output dir."""
    if not root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")

    direct = root / "subject_results_full.csv"
    if direct.exists():
        return direct

    matches = sorted(
        root.rglob("subject_results_full.csv"),
        key=lambda p: (len(p.relative_to(root).parts), -p.stat().st_mtime),
    )
    if not matches:
        raise FileNotFoundError(
            f"No subject_results_full.csv found under {root}"
        )
    if len(matches) > 1:
        print(f"WARNING: multiple result CSVs found; using {matches[0]}")
    return matches[0]


def normalize_id(series: pd.Series) -> pd.Series:
    """Canonicalize subject reference numbers for cross-file joins."""
    return (
        series.astype(str)
        .str.strip()
        .str.upper()
        .str.replace(r"\.0$", "", regex=True)
    )


def canonicalize_old(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure the OLD-cohort results carry the canonical biomarker column
    names, deriving them from the raw source columns (OLD_SOURCE_MAP) if
    the results CSV only has the manual-count source columns."""
    out = df.copy()
    missing = [c for c in BIOMARKER_COLS if c not in out.columns]
    if not missing:
        return out

    unavailable = [OLD_SOURCE_MAP[c] for c in missing if OLD_SOURCE_MAP[c] not in out.columns]
    if unavailable:
        raise KeyError(
            "OLD results lack canonical biomarker columns and fallback source "
            f"columns: {unavailable}"
        )
    for canonical, source in OLD_SOURCE_MAP.items():
        if canonical not in out.columns:
            out[canonical] = pd.to_numeric(out[source], errors="coerce")
    return out


def load_results(root: Path, system: str) -> Tuple[pd.DataFrame, Path]:
    """Load one cohort's per-subject CONTINUUM results, validate required
    columns, drop incomplete/duplicate subjects, and report subtype sizes."""
    path = resolve_results_csv(root)
    df = pd.read_csv(path, low_memory=False)
    if system.upper() == "OLD":
        df = canonicalize_old(df)

    required = [ID_COL, SUBTYPE_COL] + BIOMARKER_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"{system} results missing columns: {missing}")

    df = df.copy()
    df[ID_COL] = normalize_id(df[ID_COL])
    df[SUBTYPE_COL] = pd.to_numeric(df[SUBTYPE_COL], errors="coerce")
    if PHI_COL not in df.columns:
        df[PHI_COL] = np.nan
    else:
        df[PHI_COL] = pd.to_numeric(df[PHI_COL], errors="coerce")

    for col in BIOMARKER_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    n_before = len(df)
    df = (
        df.dropna(subset=[ID_COL, SUBTYPE_COL] + BIOMARKER_COLS)
        .drop_duplicates(subset=ID_COL, keep="first")
        .reset_index(drop=True)
    )
    df[SUBTYPE_COL] = df[SUBTYPE_COL].astype(int)

    counts = df[SUBTYPE_COL].value_counts().sort_index()
    tiny = counts[counts < MIN_SUBTYPE_SIZE]
    if len(tiny):
        print(
            f"WARNING: {system} tiny subtype(s) excluded from matching: "
            + ", ".join(f"S{int(s)} n={int(n)}" for s, n in tiny.items())
        )

    print(
        f"{system}: {len(df)} complete unique subjects from {path}; "
        f"removed {n_before-len(df)} incomplete/duplicate rows."
    )
    print(f"{system} subtype sizes: {counts.to_dict()}")
    return df, path


def rank_gaussian_transform(values: np.ndarray) -> np.ndarray:
    """Transform each marker to comparable within-system normal scores."""
    x = np.asarray(values, dtype=float)
    n = x.shape[0]
    if n < 6:
        raise ValueError("At least 6 complete subjects are required.")

    out = np.empty_like(x, dtype=float)
    for j in range(x.shape[1]):
        ranks = pd.Series(x[:, j]).rank(method="average", pct=True).to_numpy()
        eps = 0.5 / n
        ranks = np.clip(ranks, eps, 1.0 - eps)
        out[:, j] = norm.ppf(ranks)

    # Tied manual counts can produce slightly non-unit variance.
    out -= out.mean(axis=0, keepdims=True)
    sd = out.std(axis=0, ddof=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    out /= sd
    return out


def choose_n_neighbors(n: int) -> int:
    return max(5, min(30, int(round(1.5 * math.sqrt(n))), n - 1))


def fit_umap(x: np.ndarray, seed: int) -> np.ndarray:
    reducer = umap.UMAP(
        n_neighbors=choose_n_neighbors(len(x)),
        min_dist=UMAP_MIN_DIST,
        n_components=2,
        metric=UMAP_METRIC,
        init="spectral",
        random_state=seed,
        transform_seed=seed,
    )
    return reducer.fit_transform(x)


def stable_subtypes(df: pd.DataFrame) -> List[int]:
    """Subtype labels with at least MIN_SUBTYPE_SIZE subjects -- tiny
    subtypes are excluded from matching as statistically unstable."""
    counts = df[SUBTYPE_COL].value_counts().sort_index()
    return [int(s) for s, n in counts.items() if n >= MIN_SUBTYPE_SIZE]


# =============================================================================
# HIGH-DIMENSIONAL SUBTYPE SIMILARITY
# =============================================================================
def multivariate_energy_distance(x: np.ndarray, y: np.ndarray) -> float:
    """
    Sample multivariate energy distance.

    Zero means identical distributions; larger values mean less overlap.
    Distances are computed in the 14-D harmonized biomarker space.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or len(y) < 2:
        return np.nan

    between = float(cdist(x, y, metric="euclidean").mean())
    # V-statistic form (including diagonal zero distances) is non-negative
    # for Euclidean energy distance and is stable for unequal cluster sizes.
    within_x = float(cdist(x, x, metric="euclidean").mean())
    within_y = float(cdist(y, y, metric="euclidean").mean())
    return max(0.0, 2.0 * between - within_x - within_y)


def compute_similarity_matrices(
    new_df: pd.DataFrame,
    old_df: pd.DataFrame,
    x_new: np.ndarray,
    x_old: np.ndarray,
    new_subtypes: Sequence[int],
    old_subtypes: Sequence[int],
) -> Dict[str, pd.DataFrame]:
    new_labels = new_df[SUBTYPE_COL].to_numpy()
    old_labels = old_df[SUBTYPE_COL].to_numpy()

    shape = (len(new_subtypes), len(old_subtypes))
    profile_rho = np.zeros(shape, dtype=float)
    centroid_distance = np.zeros(shape, dtype=float)
    energy_distance = np.zeros(shape, dtype=float)
    phi_difference = np.full(shape, np.nan, dtype=float)

    for i, ns in enumerate(new_subtypes):
        xn = x_new[new_labels == ns]
        n_mean = xn.mean(axis=0)
        n_phi = new_df.loc[new_labels == ns, PHI_COL].median()

        for j, os_ in enumerate(old_subtypes):
            xo = x_old[old_labels == os_]
            o_mean = xo.mean(axis=0)
            o_phi = old_df.loc[old_labels == os_, PHI_COL].median()

            rho = spearmanr(n_mean, o_mean).statistic
            profile_rho[i, j] = 0.0 if not np.isfinite(rho) else float(rho)
            centroid_distance[i, j] = float(np.linalg.norm(n_mean - o_mean))
            energy_distance[i, j] = multivariate_energy_distance(xn, xo)
            if np.isfinite(n_phi) and np.isfinite(o_phi):
                phi_difference[i, j] = abs(float(n_phi) - float(o_phi))

    profile_similarity = np.clip((profile_rho + 1.0) / 2.0, 0.0, 1.0)

    positive_energy = energy_distance[np.isfinite(energy_distance) & (energy_distance > 1e-12)]
    energy_scale = float(np.median(positive_energy)) if len(positive_energy) else 1.0
    distribution_similarity = np.exp(-energy_distance / max(energy_scale, 1e-8))
    distribution_similarity[~np.isfinite(distribution_similarity)] = 0.0

    # -------------------------------------------------------------------------
    # CENTROID-ONLY METRIC
    # -------------------------------------------------------------------------
    # The centroid distance is the Euclidean distance between subtype mean
    # vectors in the ORIGINAL 14-D harmonized biomarker space. This is NOT
    # distance in the 2-D UMAP. Because every marker was rank-Gaussian
    # harmonized and standardized first, dimensions are on comparable scales.
    #
    # Lower centroid_distance = more similar centroid profiles.
    # centroid_similarity is only an intuitive 0-to-1 rescaling; nearest
    # matches are selected from the raw centroid_distance matrix itself.
    positive_centroid = centroid_distance[
        np.isfinite(centroid_distance) & (centroid_distance > 1e-12)
    ]
    centroid_scale = (
        float(np.median(positive_centroid)) if len(positive_centroid) else 1.0
    )
    centroid_similarity = np.exp(
        -centroid_distance / max(centroid_scale, 1e-8)
    )
    centroid_similarity[~np.isfinite(centroid_similarity)] = 0.0

    composite = (
        PROFILE_WEIGHT * profile_similarity
        + DISTRIBUTION_WEIGHT * distribution_similarity
    )

    rows = [f"N-S{s}" for s in new_subtypes]
    cols = [f"O-S{s}" for s in old_subtypes]

    return {
        "profile_spearman": pd.DataFrame(profile_rho, index=rows, columns=cols),
        "profile_similarity": pd.DataFrame(profile_similarity, index=rows, columns=cols),
        "centroid_distance": pd.DataFrame(centroid_distance, index=rows, columns=cols),
        "centroid_similarity": pd.DataFrame(centroid_similarity, index=rows, columns=cols),
        "energy_distance": pd.DataFrame(energy_distance, index=rows, columns=cols),
        "distribution_similarity": pd.DataFrame(distribution_similarity, index=rows, columns=cols),
        "phi_median_absolute_difference": pd.DataFrame(phi_difference, index=rows, columns=cols),
        "composite_similarity": pd.DataFrame(composite, index=rows, columns=cols),
    }


def build_matches(mats: Dict[str, pd.DataFrame]):
    """Derive best-match pairs from the composite similarity matrix: each
    subtype's single best partner in the other cohort, whether that pair
    is mutual (reciprocal best match), and the Hungarian-optimal one-to-
    one assignment maximizing total similarity across all subtypes
    (dissertation Section "Cross-system subtype correspondence")."""
    score = mats["composite_similarity"]
    values = score.to_numpy()

    hung_r, hung_c = linear_sum_assignment(1.0 - values)
    hungarian = {(int(r), int(c)) for r, c in zip(hung_r, hung_c)}

    row_best = np.argmax(values, axis=1)
    col_best = np.argmax(values, axis=0)

    forward_rows = []
    for i, new_name in enumerate(score.index):
        j = int(row_best[i])
        forward_rows.append({
            "new_subtype": new_name,
            "best_old_subtype": score.columns[j],
            "composite_similarity": float(score.iat[i, j]),
            "profile_spearman": float(mats["profile_spearman"].iat[i, j]),
            "profile_similarity": float(mats["profile_similarity"].iat[i, j]),
            "energy_distance": float(mats["energy_distance"].iat[i, j]),
            "distribution_similarity": float(mats["distribution_similarity"].iat[i, j]),
            "centroid_distance": float(mats["centroid_distance"].iat[i, j]),
            "phi_median_absolute_difference": float(
                mats["phi_median_absolute_difference"].iat[i, j]
            ),
            "mutual_best": bool(int(col_best[j]) == i),
            "hungarian_match": bool((i, j) in hungarian),
        })

    reverse_rows = []
    for j, old_name in enumerate(score.columns):
        i = int(col_best[j])
        reverse_rows.append({
            "old_subtype": old_name,
            "best_new_subtype": score.index[i],
            "composite_similarity": float(score.iat[i, j]),
            "profile_spearman": float(mats["profile_spearman"].iat[i, j]),
            "profile_similarity": float(mats["profile_similarity"].iat[i, j]),
            "energy_distance": float(mats["energy_distance"].iat[i, j]),
            "distribution_similarity": float(mats["distribution_similarity"].iat[i, j]),
            "centroid_distance": float(mats["centroid_distance"].iat[i, j]),
            "phi_median_absolute_difference": float(
                mats["phi_median_absolute_difference"].iat[i, j]
            ),
            "mutual_best": bool(int(row_best[i]) == j),
            "hungarian_match": bool((i, j) in hungarian),
        })

    forward = pd.DataFrame(forward_rows).sort_values(
        ["mutual_best", "composite_similarity"], ascending=[False, False]
    )
    reverse = pd.DataFrame(reverse_rows).sort_values(
        ["mutual_best", "composite_similarity"], ascending=[False, False]
    )
    return forward, reverse, hungarian, row_best, col_best



def build_centroid_distance_matches(mats: Dict[str, pd.DataFrame]):
    """
    Build a SECOND matching solution using ONLY 14-D centroid distance.

    This matching does not use profile Spearman similarity, energy distance,
    phi, composite similarity, or 2-D UMAP distance.

    Rules
    -----
    NEW -> OLD best match: smallest centroid distance in that NEW row.
    OLD -> NEW best match: smallest centroid distance in that OLD column.
    Mutual best: both directions select each other.
    Hungarian: globally minimum total centroid distance one-to-one assignment.
    """
    distance = mats["centroid_distance"]
    similarity = mats["centroid_similarity"]
    values = distance.to_numpy(dtype=float)

    if not np.all(np.isfinite(values)):
        raise ValueError("centroid_distance matrix contains non-finite values.")

    hung_r, hung_c = linear_sum_assignment(values)
    hungarian = {(int(r), int(c)) for r, c in zip(hung_r, hung_c)}

    row_best = np.argmin(values, axis=1)
    col_best = np.argmin(values, axis=0)

    forward_rows = []
    for i, new_name in enumerate(distance.index):
        j = int(row_best[i])
        forward_rows.append({
            "new_subtype": new_name,
            "best_old_subtype_by_centroid_distance": distance.columns[j],
            "centroid_distance_14d": float(distance.iat[i, j]),
            "centroid_similarity_0_to_1": float(similarity.iat[i, j]),
            "mutual_nearest_centroid": bool(int(col_best[j]) == i),
            "hungarian_centroid_match": bool((i, j) in hungarian),
        })

    reverse_rows = []
    for j, old_name in enumerate(distance.columns):
        i = int(col_best[j])
        reverse_rows.append({
            "old_subtype": old_name,
            "best_new_subtype_by_centroid_distance": distance.index[i],
            "centroid_distance_14d": float(distance.iat[i, j]),
            "centroid_similarity_0_to_1": float(similarity.iat[i, j]),
            "mutual_nearest_centroid": bool(int(row_best[i]) == j),
            "hungarian_centroid_match": bool((i, j) in hungarian),
        })

    forward = pd.DataFrame(forward_rows).sort_values(
        ["mutual_nearest_centroid", "centroid_distance_14d"],
        ascending=[False, True],
    )
    reverse = pd.DataFrame(reverse_rows).sort_values(
        ["mutual_nearest_centroid", "centroid_distance_14d"],
        ascending=[False, True],
    )

    return forward, reverse, hungarian, row_best, col_best

def subtype_number(label: str) -> int:
    """Extract the integer subtype index from a label like 'S4'."""
    return int(str(label).split("S")[-1])


# =============================================================================
# PLOTTING
# =============================================================================
def make_palette(subtypes: Sequence[int], cmap_name: str) -> Dict[int, tuple]:
    """Assign each subtype a consistent color for use across all figures."""
    cmap = plt.get_cmap(cmap_name)
    values = np.linspace(0.10, 0.90, max(2, len(subtypes)))
    return {int(s): cmap(values[i]) for i, s in enumerate(sorted(subtypes))}


def confidence_ellipse(
    points: np.ndarray,
    ax: plt.Axes,
    edgecolor,
    linestyle: str = "-",
    level: float = 0.70,
    linewidth: float = 1.4,
) -> None:
    pts = np.asarray(points, dtype=float)
    if len(pts) < 3:
        return
    cov = np.cov(pts.T)
    if not np.all(np.isfinite(cov)):
        return
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-10)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    scale = math.sqrt(float(chi2.ppf(level, 2)))
    width, height = 2.0 * scale * np.sqrt(eigvals)
    center = pts.mean(axis=0)
    ax.add_patch(Ellipse(
        center,
        width=width,
        height=height,
        angle=angle,
        fill=False,
        edgecolor=edgecolor,
        linestyle=linestyle,
        linewidth=linewidth,
        alpha=0.85,
        zorder=3,
    ))


def set_joint_axis_limits(
    ax: plt.Axes,
    joint_coords: np.ndarray,
    pad_fraction: float = 0.08,
    minimum_pad: float = 0.35,
) -> None:
    """
    Set limits from both subject coordinates and the complete rotated ellipses.

    This is needed for the clean joint plot because subject points are hidden.
    Matplotlib would otherwise use only the visible centroids/lines for scaling,
    while parts of large or rotated subtype ellipses can extend outside the
    raw subject-coordinate range and become clipped.
    """
    coords = np.asarray(joint_coords, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) == 0:
        raise ValueError("joint_coords must be a non-empty (n, 2) array.")

    x_min = float(np.nanmin(coords[:, 0]))
    x_max = float(np.nanmax(coords[:, 0]))
    y_min = float(np.nanmin(coords[:, 1]))
    y_max = float(np.nanmax(coords[:, 1]))

    # Include the true axis-aligned extent of every rotated ellipse.
    for patch in ax.patches:
        if not isinstance(patch, Ellipse):
            continue

        center_x, center_y = patch.center
        radius_x = float(patch.width) / 2.0
        radius_y = float(patch.height) / 2.0
        angle = math.radians(float(patch.angle))

        # Axis-aligned half-width and half-height of a rotated ellipse.
        extent_x = math.sqrt(
            (radius_x * math.cos(angle)) ** 2
            + (radius_y * math.sin(angle)) ** 2
        )
        extent_y = math.sqrt(
            (radius_x * math.sin(angle)) ** 2
            + (radius_y * math.cos(angle)) ** 2
        )

        x_min = min(x_min, float(center_x) - extent_x)
        x_max = max(x_max, float(center_x) + extent_x)
        y_min = min(y_min, float(center_y) - extent_y)
        y_max = max(y_max, float(center_y) + extent_y)

    x_range = max(x_max - x_min, 1e-8)
    y_range = max(y_max - y_min, 1e-8)
    x_pad = max(minimum_pad, pad_fraction * x_range)
    y_pad = max(minimum_pad, pad_fraction * y_range)

    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)


def plot_individual(
    ax: plt.Axes,
    coords: np.ndarray,
    df: pd.DataFrame,
    system: str,
    palette: Dict[int, tuple],
) -> None:
    labels = df[SUBTYPE_COL].to_numpy()
    # Keep tiny/excluded subtype subjects visible as a neutral background.
    ax.scatter(coords[:, 0], coords[:, 1], s=16, color="0.78", alpha=0.28, linewidths=0)
    for st in sorted(palette):
        mask = labels == st
        if mask.sum() == 0:
            continue
        color = palette[st]
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            s=26, color=color, alpha=0.76, linewidths=0,
            label=f"S{st} (n={mask.sum()})",
        )
        center = coords[mask].mean(axis=0)
        confidence_ellipse(coords[mask], ax, color)
        ax.text(
            center[0], center[1], f"S{st}",
            ha="center", va="center", fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.17", fc="white", ec=color, alpha=0.90),
            zorder=7,
        )

    ax.set_title(f"{system} system: subtype UMAP", fontweight="bold")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.grid(alpha=0.15)
    ax.legend(loc="best", fontsize=7, frameon=True, ncol=2)


def plot_joint(
    ax: plt.Axes,
    joint_coords: np.ndarray,
    new_df: pd.DataFrame,
    old_df: pd.DataFrame,
    new_palette: Dict[int, tuple],
    old_palette: Dict[int, tuple],
    mats: Dict[str, pd.DataFrame],
    row_best: np.ndarray,
    col_best: np.ndarray,
) -> None:
    """
    Detailed joint UMAP.

    IMPORTANT:
    Cross-system mutual-best / one-way-best match lines are intentionally NOT
    drawn in this figure. The numerical matching is still computed and saved
    elsewhere (CSV files and similarity heatmap).
    """
    # mats, row_best, and col_best are intentionally retained in the function
    # signature so existing calls remain compatible, even though this plot no
    # longer draws match links.
    _ = (mats, row_best, col_best)

    n_new = len(new_df)
    new_xy = joint_coords[:n_new]
    old_xy = joint_coords[n_new:]

    # Neutral background keeps tiny/excluded subtype subjects visible.
    ax.scatter(
        new_xy[:, 0], new_xy[:, 1],
        marker="o", s=15, color="0.75", alpha=0.18, linewidths=0,
    )
    ax.scatter(
        old_xy[:, 0], old_xy[:, 1],
        marker="^", s=18, color="0.55", alpha=0.18, linewidths=0,
    )

    # Low-alpha colored subject points; shapes indicate system.
    for st, color in new_palette.items():
        mask = new_df[SUBTYPE_COL].to_numpy() == st
        ax.scatter(
            new_xy[mask, 0], new_xy[mask, 1],
            marker="o", s=21, color=color, alpha=0.48, linewidths=0,
        )

    for st, color in old_palette.items():
        mask = old_df[SUBTYPE_COL].to_numpy() == st
        ax.scatter(
            old_xy[mask, 0], old_xy[mask, 1],
            marker="^", s=25, color=color, alpha=0.48, linewidths=0,
        )

    # NEW subtype boundaries and centroids.
    for st, color in new_palette.items():
        mask = new_df[SUBTYPE_COL].to_numpy() == st
        pts = new_xy[mask]
        if len(pts) < MIN_SUBTYPE_SIZE:
            continue

        center = pts.mean(axis=0)
        confidence_ellipse(
            pts, ax, color, linestyle="-", linewidth=1.8, level=0.68
        )
        ax.scatter(
            *center, marker="o", s=145, color=color,
            edgecolor="black", linewidth=0.7, zorder=7,
        )
        ax.text(
            *center, f"N{st}",
            ha="center", va="center",
            color="white", fontsize=8, fontweight="bold", zorder=8,
        )

    # OLD subtype boundaries and centroids.
    for st, color in old_palette.items():
        mask = old_df[SUBTYPE_COL].to_numpy() == st
        pts = old_xy[mask]
        if len(pts) < MIN_SUBTYPE_SIZE:
            continue

        center = pts.mean(axis=0)
        confidence_ellipse(
            pts, ax, color, linestyle="--", linewidth=1.8, level=0.68
        )
        ax.scatter(
            *center, marker="^", s=165, color=color,
            edgecolor="black", linewidth=0.7, zorder=7,
        )
        ax.text(
            center[0], center[1] - 0.015, f"O{st}",
            ha="center", va="center",
            color="white", fontsize=8, fontweight="bold", zorder=8,
        )

    # Match-line legend entries were removed because no links are shown here.
    handles = [
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="0.35",
            markeredgecolor="black", markersize=8,
            label="NEW subjects / solid subtype ellipse",
        ),
        Line2D(
            [0], [0], marker="^", color="w", markerfacecolor="0.35",
            markeredgecolor="black", markersize=9,
            label="OLD subjects / dashed subtype ellipse",
        ),
    ]
    ax.legend(handles=handles, loc="best", fontsize=7, frameon=True)

    ax.set_title(
        "Joint harmonized UMAP: subjects, subtype boundaries, and centroids",
        fontweight="bold",
    )
    ax.set_xlabel("Joint UMAP 1")
    ax.set_ylabel("Joint UMAP 2")
    ax.grid(alpha=0.15)


def plot_joint_clean(
    ax: plt.Axes,
    joint_coords: np.ndarray,
    new_df: pd.DataFrame,
    old_df: pd.DataFrame,
    new_palette: Dict[int, tuple],
    old_palette: Dict[int, tuple],
    mats: Dict[str, pd.DataFrame],
    row_best: np.ndarray,
    col_best: np.ndarray,
) -> None:
    """
    Plot subtype boundaries and centroids without subject points or match lines.

    Cross-system match lines are intentionally omitted from this clean figure.
    Matching results remain available in the CSV outputs and heatmap.
    """
    _ = (mats, row_best, col_best)

    n_new = len(new_df)
    new_xy = joint_coords[:n_new]
    old_xy = joint_coords[n_new:]

    new_labels = new_df[SUBTYPE_COL].to_numpy()
    old_labels = old_df[SUBTYPE_COL].to_numpy()

    # NEW subtype boundaries and centroid circles.
    for st, color in new_palette.items():
        pts = new_xy[new_labels == st]
        if len(pts) < MIN_SUBTYPE_SIZE:
            continue

        center = pts.mean(axis=0)
        confidence_ellipse(
            pts, ax, color,
            linestyle="-", linewidth=2.4, level=0.68,
        )
        ax.scatter(
            *center, marker="o", s=190, color=color,
            edgecolor="black", linewidth=1.0, zorder=7,
        )
        ax.text(
            *center, f"N{st}",
            ha="center", va="center", color="white",
            fontsize=9, fontweight="bold", zorder=8,
        )

    # OLD subtype boundaries and centroid triangles.
    for st, color in old_palette.items():
        pts = old_xy[old_labels == st]
        if len(pts) < MIN_SUBTYPE_SIZE:
            continue

        center = pts.mean(axis=0)
        confidence_ellipse(
            pts, ax, color,
            linestyle="--", linewidth=2.4, level=0.68,
        )
        ax.scatter(
            *center, marker="^", s=220, color=color,
            edgecolor="black", linewidth=1.0, zorder=7,
        )
        ax.text(
            center[0], center[1] - 0.015, f"O{st}",
            ha="center", va="center", color="white",
            fontsize=9, fontweight="bold", zorder=8,
        )

    # Only system/shape legend entries remain.
    handles = [
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="0.35",
            markeredgecolor="black", markersize=9,
            label="NEW subtype centroid / solid boundary",
        ),
        Line2D(
            [0], [0], marker="^", color="w", markerfacecolor="0.35",
            markeredgecolor="black", markersize=10,
            label="OLD subtype centroid / dashed boundary",
        ),
    ]
    ax.legend(handles=handles, loc="best", fontsize=8, frameon=True)

    # Expand limits using both the full joint coordinates and the complete
    # rotated ellipse extents, so no subtype boundary is cropped.
    set_joint_axis_limits(ax, joint_coords, pad_fraction=0.08, minimum_pad=0.35)

    ax.set_title(
        "Joint harmonized UMAP: subtype boundaries and centroids",
        fontweight="bold",
    )
    ax.set_xlabel("Joint UMAP 1")
    ax.set_ylabel("Joint UMAP 2")
    ax.grid(alpha=0.15)


def _centroid_label_size(prefix: str, subtype: int) -> float:
    """Use slightly smaller text for labels with two-digit subtype numbers."""
    label = f"{prefix}{subtype}"
    if len(label) >= 3:
        return CENTROID_ONLY_LABEL_FONTSIZE_2DIGIT
    return CENTROID_ONLY_LABEL_FONTSIZE


def plot_joint_centroids_only(
    ax: plt.Axes,
    joint_coords: np.ndarray,
    new_df: pd.DataFrame,
    old_df: pd.DataFrame,
    new_palette: Dict[int, tuple],
    old_palette: Dict[int, tuple],
    mats: Dict[str, pd.DataFrame],
    row_best: np.ndarray,
    col_best: np.ndarray,
) -> None:
    """
    Plot subtype centroids and high-dimensional links only.

    This preserves the original linked centroid-only figure as 03c, but uses
    larger centroid markers and slightly smaller labels so labels such as O1,
    O4, or two-digit subtype numbers are easier to identify.
    """
    n_new = len(new_df)
    new_xy = joint_coords[:n_new]
    old_xy = joint_coords[n_new:]

    new_labels = new_df[SUBTYPE_COL].to_numpy()
    old_labels = old_df[SUBTYPE_COL].to_numpy()
    new_centroids: Dict[int, np.ndarray] = {}
    old_centroids: Dict[int, np.ndarray] = {}

    # Compute and draw NEW centroids only.
    for st, color in new_palette.items():
        pts = new_xy[new_labels == st]
        if len(pts) < MIN_SUBTYPE_SIZE:
            continue

        center = pts.mean(axis=0)
        new_centroids[st] = center
        ax.scatter(
            *center, marker="o", s=CENTROID_ONLY_NEW_MARKER_SIZE, color=color,
            edgecolor="black", linewidth=1.2, zorder=7,
        )
        ax.text(
            *center, f"N{st}",
            ha="center", va="center", color="white",
            fontsize=_centroid_label_size("N", st),
            fontweight="bold", zorder=8,
        )

    # Compute and draw OLD centroids only.
    for st, color in old_palette.items():
        pts = old_xy[old_labels == st]
        if len(pts) < MIN_SUBTYPE_SIZE:
            continue

        center = pts.mean(axis=0)
        old_centroids[st] = center
        ax.scatter(
            *center, marker="^", s=CENTROID_ONLY_OLD_MARKER_SIZE, color=color,
            edgecolor="black", linewidth=1.2, zorder=7,
        )
        # Put the label at the marker center. The larger triangle provides
        # enough interior room without needing a downward offset.
        ax.text(
            center[0], center[1], f"O{st}",
            ha="center", va="center", color="white",
            fontsize=_centroid_label_size("O", st),
            fontweight="bold", zorder=8,
        )

    # Keep the original high-dimensional row-best links in 03c only.
    score = mats["composite_similarity"]
    for i, new_name in enumerate(score.index):
        j = int(row_best[i])
        ns = subtype_number(new_name)
        os_ = subtype_number(score.columns[j])
        if ns not in new_centroids or os_ not in old_centroids:
            continue

        mutual = int(col_best[j]) == i
        sim = float(score.iat[i, j])
        p1 = new_centroids[ns]
        p2 = old_centroids[os_]

        ax.plot(
            [p1[0], p2[0]], [p1[1], p2[1]],
            color="black",
            linestyle="-" if mutual else ":",
            linewidth=0.8 + 4.2 * sim,
            alpha=0.30 + 0.65 * sim,
            zorder=5,
        )

        midpoint = (p1 + p2) / 2.0
        ax.text(
            midpoint[0], midpoint[1], f"{sim:.2f}",
            fontsize=8, ha="center", va="center",
            bbox=dict(
                boxstyle="round,pad=0.14",
                fc="white", ec="0.45", alpha=0.92,
            ),
            zorder=9,
        )

    handles = [
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="0.35",
            markeredgecolor="black", markersize=10,
            label="NEW subtype centroid",
        ),
        Line2D(
            [0], [0], marker="^", color="w", markerfacecolor="0.35",
            markeredgecolor="black", markersize=11,
            label="OLD subtype centroid",
        ),
        Line2D(
            [0], [0], color="black", linestyle="-", linewidth=2.7,
            label="Mutual-best match",
        ),
        Line2D(
            [0], [0], color="black", linestyle=":", linewidth=1.8,
            label="One-way best match",
        ),
    ]
    ax.legend(handles=handles, loc="best", fontsize=8, frameon=True)

    # Use full joint coordinates for stable framing, then add padding.
    coords = np.asarray(joint_coords, dtype=float)
    x_min = float(np.nanmin(coords[:, 0]))
    x_max = float(np.nanmax(coords[:, 0]))
    y_min = float(np.nanmin(coords[:, 1]))
    y_max = float(np.nanmax(coords[:, 1]))
    x_range = max(x_max - x_min, 1e-8)
    y_range = max(y_max - y_min, 1e-8)
    x_pad = max(0.35, 0.08 * x_range)
    y_pad = max(0.35, 0.08 * y_range)
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)

    ax.set_title(
        "Joint harmonized UMAP: subtype centroids and high-dimensional matches",
        fontweight="bold",
    )
    ax.set_xlabel("Joint UMAP 1")
    ax.set_ylabel("Joint UMAP 2")
    ax.grid(alpha=0.15)


def plot_joint_centroids_no_links(
    ax: plt.Axes,
    joint_coords: np.ndarray,
    new_df: pd.DataFrame,
    old_df: pd.DataFrame,
    new_palette: Dict[int, tuple],
    old_palette: Dict[int, tuple],
) -> None:
    """
    Plot only NEW and OLD subtype centroids, with NO cross-system match lines.

    This is the new presentation figure written as:
        03d_joint_system_umap_centroids_no_links.png
    """
    n_new = len(new_df)
    new_xy = joint_coords[:n_new]
    old_xy = joint_coords[n_new:]

    new_labels = new_df[SUBTYPE_COL].to_numpy()
    old_labels = old_df[SUBTYPE_COL].to_numpy()

    # NEW centroid circles.
    for st, color in new_palette.items():
        pts = new_xy[new_labels == st]
        if len(pts) < MIN_SUBTYPE_SIZE:
            continue

        center = pts.mean(axis=0)
        ax.scatter(
            *center, marker="o", s=CENTROID_ONLY_NEW_MARKER_SIZE, color=color,
            edgecolor="black", linewidth=1.2, zorder=7,
        )
        ax.text(
            *center, f"N{st}",
            ha="center", va="center", color="white",
            fontsize=_centroid_label_size("N", st),
            fontweight="bold", zorder=8,
        )

    # OLD centroid triangles.
    for st, color in old_palette.items():
        pts = old_xy[old_labels == st]
        if len(pts) < MIN_SUBTYPE_SIZE:
            continue

        center = pts.mean(axis=0)
        ax.scatter(
            *center, marker="^", s=CENTROID_ONLY_OLD_MARKER_SIZE, color=color,
            edgecolor="black", linewidth=1.2, zorder=7,
        )
        ax.text(
            center[0], center[1], f"O{st}",
            ha="center", va="center", color="white",
            fontsize=_centroid_label_size("O", st),
            fontweight="bold", zorder=8,
        )

    handles = [
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="0.35",
            markeredgecolor="black", markersize=10,
            label="NEW subtype centroid",
        ),
        Line2D(
            [0], [0], marker="^", color="w", markerfacecolor="0.35",
            markeredgecolor="black", markersize=11,
            label="OLD subtype centroid",
        ),
    ]
    ax.legend(handles=handles, loc="best", fontsize=8, frameon=True)

    # Match the framing of 03c so 03c and 03d can be compared directly.
    coords = np.asarray(joint_coords, dtype=float)
    x_min = float(np.nanmin(coords[:, 0]))
    x_max = float(np.nanmax(coords[:, 0]))
    y_min = float(np.nanmin(coords[:, 1]))
    y_max = float(np.nanmax(coords[:, 1]))
    x_range = max(x_max - x_min, 1e-8)
    y_range = max(y_max - y_min, 1e-8)
    x_pad = max(0.35, 0.08 * x_range)
    y_pad = max(0.35, 0.08 * y_range)
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)

    ax.set_title(
        "Joint harmonized UMAP: subtype centroids only (no match lines)",
        fontweight="bold",
    )
    ax.set_xlabel("Joint UMAP 1")
    ax.set_ylabel("Joint UMAP 2")
    ax.grid(alpha=0.15)



def plot_joint_centroid_distance_matches(
    ax: plt.Axes,
    joint_coords: np.ndarray,
    new_df: pd.DataFrame,
    old_df: pd.DataFrame,
    new_palette: Dict[int, tuple],
    old_palette: Dict[int, tuple],
    mats: Dict[str, pd.DataFrame],
    centroid_row_best: np.ndarray,
    centroid_col_best: np.ndarray,
) -> None:
    """
    Plot centroid-only matches determined ONLY by 14-D centroid distance.

    The markers are placed at the subtype centroids in the common 2-D UMAP
    for visualization, but the links are selected using 14-D harmonized
    biomarker centroid distance, not the visual UMAP separation.
    """
    n_new = len(new_df)
    new_xy = joint_coords[:n_new]
    old_xy = joint_coords[n_new:]

    new_labels = new_df[SUBTYPE_COL].to_numpy()
    old_labels = old_df[SUBTYPE_COL].to_numpy()
    new_centroids: Dict[int, np.ndarray] = {}
    old_centroids: Dict[int, np.ndarray] = {}

    for st, color in new_palette.items():
        pts = new_xy[new_labels == st]
        if len(pts) < MIN_SUBTYPE_SIZE:
            continue
        center = pts.mean(axis=0)
        new_centroids[st] = center
        ax.scatter(
            *center, marker="o", s=CENTROID_ONLY_NEW_MARKER_SIZE, color=color,
            edgecolor="black", linewidth=1.2, zorder=7,
        )
        ax.text(
            *center, f"N{st}", ha="center", va="center", color="white",
            fontsize=_centroid_label_size("N", st),
            fontweight="bold", zorder=8,
        )

    for st, color in old_palette.items():
        pts = old_xy[old_labels == st]
        if len(pts) < MIN_SUBTYPE_SIZE:
            continue
        center = pts.mean(axis=0)
        old_centroids[st] = center
        ax.scatter(
            *center, marker="^", s=CENTROID_ONLY_OLD_MARKER_SIZE, color=color,
            edgecolor="black", linewidth=1.2, zorder=7,
        )
        ax.text(
            *center, f"O{st}", ha="center", va="center", color="white",
            fontsize=_centroid_label_size("O", st),
            fontweight="bold", zorder=8,
        )

    distance = mats["centroid_distance"]
    similarity = mats["centroid_similarity"]

    # One nearest OLD centroid for every NEW subtype. Solid lines indicate a
    # mutual nearest-centroid pair; dotted lines indicate a one-way nearest pair.
    for i, new_name in enumerate(distance.index):
        j = int(centroid_row_best[i])
        ns = subtype_number(new_name)
        os_ = subtype_number(distance.columns[j])
        if ns not in new_centroids or os_ not in old_centroids:
            continue

        mutual = int(centroid_col_best[j]) == i
        d = float(distance.iat[i, j])
        sim = float(similarity.iat[i, j])
        p1 = new_centroids[ns]
        p2 = old_centroids[os_]

        ax.plot(
            [p1[0], p2[0]], [p1[1], p2[1]],
            color="black",
            linestyle="-" if mutual else ":",
            linewidth=1.0 + 3.8 * sim,
            alpha=0.35 + 0.60 * sim,
            zorder=5,
        )

        midpoint = (p1 + p2) / 2.0
        ax.text(
            midpoint[0], midpoint[1], f"d={d:.2f}",
            fontsize=7.5, ha="center", va="center",
            bbox=dict(
                boxstyle="round,pad=0.14",
                fc="white", ec="0.45", alpha=0.92,
            ),
            zorder=9,
        )

    handles = [
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="0.35",
            markeredgecolor="black", markersize=10,
            label="NEW subtype centroid",
        ),
        Line2D(
            [0], [0], marker="^", color="w", markerfacecolor="0.35",
            markeredgecolor="black", markersize=11,
            label="OLD subtype centroid",
        ),
        Line2D(
            [0], [0], color="black", linestyle="-", linewidth=2.7,
            label="Mutual nearest centroid (14-D)",
        ),
        Line2D(
            [0], [0], color="black", linestyle=":", linewidth=1.8,
            label="One-way nearest centroid (14-D)",
        ),
    ]
    ax.legend(handles=handles, loc="best", fontsize=8, frameon=True)

    coords = np.asarray(joint_coords, dtype=float)
    x_min = float(np.nanmin(coords[:, 0]))
    x_max = float(np.nanmax(coords[:, 0]))
    y_min = float(np.nanmin(coords[:, 1]))
    y_max = float(np.nanmax(coords[:, 1]))
    x_range = max(x_max - x_min, 1e-8)
    y_range = max(y_max - y_min, 1e-8)
    x_pad = max(0.35, 0.08 * x_range)
    y_pad = max(0.35, 0.08 * y_range)
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)

    ax.set_title(
        "Joint harmonized UMAP: matches from 14-D centroid distance only",
        fontweight="bold",
    )
    ax.set_xlabel("Joint UMAP 1")
    ax.set_ylabel("Joint UMAP 2")
    ax.grid(alpha=0.15)


def plot_centroid_distance_heatmap(
    ax: plt.Axes,
    mats: Dict[str, pd.DataFrame],
    centroid_hungarian: set,
    centroid_row_best: np.ndarray,
    centroid_col_best: np.ndarray,
) -> None:
    """
    Heatmap for the centroid-only distance metric.

    Smaller 14-D Euclidean centroid distance means more similar subtype
    centroids. A corresponding 0-to-1 similarity is shown under each distance.
    """
    distance = mats["centroid_distance"]
    similarity = mats["centroid_similarity"]
    values = distance.to_numpy(dtype=float)

    finite = values[np.isfinite(values)]
    vmax = float(np.max(finite)) if len(finite) else 1.0
    if vmax <= 0:
        vmax = 1.0

    image = ax.imshow(
        values, vmin=0.0, vmax=vmax, cmap="magma_r", aspect="auto"
    )
    ax.set_xticks(range(len(distance.columns)))
    ax.set_xticklabels(distance.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(distance.index)))
    ax.set_yticklabels(distance.index)
    ax.set_xlabel("OLD-system subtype")
    ax.set_ylabel("NEW-system subtype")
    ax.set_title(
        "Centroid-only subtype comparison: 14-D Euclidean distance",
        fontweight="bold",
    )

    threshold = 0.55 * vmax
    for i in range(distance.shape[0]):
        for j in range(distance.shape[1]):
            d = float(distance.iat[i, j])
            sim = float(similarity.iat[i, j])
            text_color = "white" if d >= threshold else "black"
            ax.text(
                j, i, f"d={d:.2f}\nS={sim:.2f}",
                ha="center", va="center", fontsize=7.2, color=text_color,
            )

            # Cyan rectangle = global minimum-distance Hungarian pairing.
            if (i, j) in centroid_hungarian:
                ax.add_patch(Rectangle(
                    (j - 0.48, i - 0.48), 0.96, 0.96,
                    fill=False, edgecolor="cyan", linewidth=2.0,
                ))

            # Small black dot = row-wise nearest OLD subtype for this NEW subtype.
            if int(centroid_row_best[i]) == j:
                ax.plot(j, i - 0.34, marker="o", markersize=3.2, color="black")

            # Asterisk = mutual nearest centroid.
            if int(centroid_row_best[i]) == j and int(centroid_col_best[j]) == i:
                ax.text(
                    j + 0.34, i - 0.34, "*",
                    ha="center", va="center", fontsize=10,
                    color="black", fontweight="bold",
                )

    cbar = plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("14-D centroid Euclidean distance (lower = closer)")

    ax.text(
        0.01, -0.16,
        "Black dot = nearest OLD centroid for each NEW subtype; * = mutual nearest; cyan box = minimum-total-distance Hungarian pair.",
        transform=ax.transAxes, fontsize=7.5, va="top",
    )

def plot_heatmap(
    ax: plt.Axes,
    mats: Dict[str, pd.DataFrame],
    hungarian: set,
) -> None:
    score = mats["composite_similarity"]
    rho = mats["profile_spearman"]
    dist_sim = mats["distribution_similarity"]

    image = ax.imshow(score.to_numpy(), vmin=0, vmax=1, cmap="magma", aspect="auto")
    ax.set_xticks(range(len(score.columns)))
    ax.set_xticklabels(score.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(score.index)))
    ax.set_yticklabels(score.index)
    ax.set_xlabel("OLD-system subtype")
    ax.set_ylabel("NEW-system subtype")
    ax.set_title(
        f"Subtype similarity: {PROFILE_WEIGHT:.0%} profile + "
        f"{DISTRIBUTION_WEIGHT:.0%} cluster distribution",
        fontweight="bold",
    )

    for i in range(score.shape[0]):
        for j in range(score.shape[1]):
            s = float(score.iat[i, j])
            r = float(rho.iat[i, j])
            d = float(dist_sim.iat[i, j])
            color = "white" if s >= 0.52 else "black"
            ax.text(j, i, f"{s:.2f}\nρ={r:.2f}\nD={d:.2f}",
                    ha="center", va="center", fontsize=6.8, color=color)
            if (i, j) in hungarian:
                ax.add_patch(Rectangle(
                    (j - 0.48, i - 0.48), 0.96, 0.96,
                    fill=False, edgecolor="cyan", linewidth=2.0,
                ))

    cbar = plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Composite similarity (0 to 1)")


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    """Run the full cross-cohort correspondence pipeline: load both
    cohorts' results, harmonize biomarkers, fit within-system and joint
    UMAPs, compute both similarity metrics and their matches, render all
    figures, and write the summary CSVs/JSON."""
    if not math.isclose(PROFILE_WEIGHT + DISTRIBUTION_WEIGHT, 1.0, abs_tol=1e-9):
        raise ValueError("PROFILE_WEIGHT + DISTRIBUTION_WEIGHT must equal 1")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    new_df, new_csv = load_results(NEW_DIR, "NEW")
    old_df, old_csv = load_results(OLD_DIR, "OLD")

    x_new = rank_gaussian_transform(new_df[BIOMARKER_COLS].to_numpy())
    x_old = rank_gaussian_transform(old_df[BIOMARKER_COLS].to_numpy())

    # Separate UMAPs: internal visualization only.
    new_umap = fit_umap(x_new, RANDOM_STATE)
    old_umap = fit_umap(x_old, RANDOM_STATE)

    # One common UMAP fit: valid for cross-system visual comparison.
    joint_x = np.vstack([x_new, x_old])
    joint_system = np.concatenate([
        np.repeat("NEW", len(new_df)),
        np.repeat("OLD", len(old_df)),
    ])
    joint_umap = fit_umap(joint_x, RANDOM_STATE)

    new_subtypes = stable_subtypes(new_df)
    old_subtypes = stable_subtypes(old_df)
    if not new_subtypes or not old_subtypes:
        raise ValueError("No subtypes meet MIN_SUBTYPE_SIZE in one of the systems.")

    mats = compute_similarity_matrices(
        new_df, old_df, x_new, x_old, new_subtypes, old_subtypes
    )
    forward, reverse, hungarian, row_best, col_best = build_matches(mats)

    # Independent matching based ONLY on 14-D subtype centroid distance.
    (
        centroid_forward,
        centroid_reverse,
        centroid_hungarian,
        centroid_row_best,
        centroid_col_best,
    ) = build_centroid_distance_matches(mats)

    new_palette = make_palette(new_subtypes, "viridis")
    old_palette = make_palette(old_subtypes, "plasma")

    # Check whether analyzed outputs actually share subjects.
    shared_ids = sorted(set(new_df[ID_COL]) & set(old_df[ID_COL]))
    if shared_ids:
        print(f"Analyzed outputs share {len(shared_ids)} subject IDs.")
    else:
        print("Analyzed outputs share 0 subject IDs; using independent-cohort matching.")

    # Individual figures.
    fig, ax = plt.subplots(figsize=(10, 8))
    plot_individual(ax, new_umap, new_df, "NEW", new_palette)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_new_system_umap.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 8))
    plot_individual(ax, old_umap, old_df, "OLD", old_palette)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_old_system_umap.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 9))
    plot_joint(
        ax, joint_umap, new_df, old_df,
        new_palette, old_palette, mats, row_best, col_best,
    )
    # ax.text(
    #     0.01, 0.01,
    #     "Cross-system match lines are hidden in this figure; matching results remain in the heatmap and CSV outputs.",
    #     transform=ax.transAxes, fontsize=8, va="bottom",
    #     bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", alpha=0.9),
    # )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_joint_system_umap_matches.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


    # Cleaner presentation version: subtype boundaries and centroids only.
    # Cross-system match lines are intentionally hidden.
    fig, ax = plt.subplots(figsize=(12, 9))
    plot_joint_clean(
        ax, joint_umap, new_df, old_df,
        new_palette, old_palette, mats, row_best, col_best,
    )
    # ax.text(
    #     0.01, 0.01,
    #     "Subject points and cross-system match lines are hidden for clarity; only subtype boundaries and centroids are shown.",
    #     transform=ax.transAxes, fontsize=8, va="bottom",
    #     bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", alpha=0.9),
    # )
    fig.tight_layout()
    fig.savefig(
        OUT_DIR / "03b_joint_system_umap_matches_clean.png",
        dpi=280, bbox_inches="tight",
    )
    plt.close(fig)

    # Centroid-only version WITH the original 14-D matching links retained.
    fig, ax = plt.subplots(figsize=(12, 9))
    plot_joint_centroids_only(
        ax, joint_umap, new_df, old_df,
        new_palette, old_palette, mats, row_best, col_best,
    )
    # ax.text(
    #     0.01, 0.01,
    #     "Only subtype centroids and 14-D matching links are shown; larger centroid markers improve subtype-label readability.",
    #     transform=ax.transAxes, fontsize=8, va="bottom",
    #     bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", alpha=0.9),
    # )
    fig.tight_layout()
    fig.savefig(
        OUT_DIR / "03c_joint_system_umap_centroids_only.png",
        dpi=280, bbox_inches="tight",
    )
    plt.close(fig)

    # New centroid-only presentation version with NO match lines.
    fig, ax = plt.subplots(figsize=(12, 9))
    plot_joint_centroids_no_links(
        ax, joint_umap, new_df, old_df,
        new_palette, old_palette,
    )
    # ax.text(
    #     0.01, 0.01,
    #     "Only NEW and OLD subtype centroids are shown; all mutual-best and one-way-best match lines are hidden.",
    #     transform=ax.transAxes, fontsize=8, va="bottom",
    #     bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", alpha=0.9),
    # )
    fig.tight_layout()
    fig.savefig(
        OUT_DIR / "03d_joint_system_umap_centroids_no_links.png",
        dpi=280, bbox_inches="tight",
    )
    plt.close(fig)

    # Dedicated centroid-distance-only matching figure.
    # The link selection is made in 14-D harmonized biomarker space, while
    # the joint UMAP is used only to display the centroid positions.
    fig, ax = plt.subplots(figsize=(12, 9))
    plot_joint_centroid_distance_matches(
        ax, joint_umap, new_df, old_df,
        new_palette, old_palette, mats,
        centroid_row_best, centroid_col_best,
    )
    # ax.text(
    #     0.01, 0.01,
    #     "Links are selected only by minimum 14-D Euclidean distance between harmonized subtype centroids; 2-D UMAP distance is not used for matching.",
    #     transform=ax.transAxes, fontsize=8, va="bottom",
    #     bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", alpha=0.9),
    # )
    fig.tight_layout()
    fig.savefig(
        OUT_DIR / "03e_joint_system_umap_centroid_distance_matches.png",
        dpi=280, bbox_inches="tight",
    )
    plt.close(fig)

    fig, ax = plt.subplots(
        figsize=(max(8, 1.05 * len(old_subtypes) + 4),
                 max(6, 0.90 * len(new_subtypes) + 3))
    )
    plot_heatmap(ax, mats, hungarian)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "04_subtype_similarity_heatmap.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    # Additional heatmap using ONLY 14-D centroid distance.
    fig, ax = plt.subplots(
        figsize=(max(8, 1.05 * len(old_subtypes) + 4),
                 max(6, 0.90 * len(new_subtypes) + 3))
    )
    plot_centroid_distance_heatmap(
        ax, mats, centroid_hungarian, centroid_row_best, centroid_col_best
    )
    fig.tight_layout()
    fig.savefig(
        OUT_DIR / "04b_centroid_distance_heatmap.png",
        dpi=260, bbox_inches="tight",
    )
    plt.close(fig)

    # One master figure.
    fig = plt.figure(figsize=(22, 18))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1.0, 1.05])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    plot_individual(ax1, new_umap, new_df, "NEW", new_palette)
    plot_individual(ax2, old_umap, old_df, "OLD", old_palette)
    plot_joint(
        ax3, joint_umap, new_df, old_df,
        new_palette, old_palette, mats, row_best, col_best,
    )
    plot_heatmap(ax4, mats, hungarian)

    fig.suptitle(
        "CONTINUUM NEW-versus-OLD subtype comparison\n"
        "Independent-cohort harmonized embedding and high-dimensional matching",
        fontsize=17, fontweight="bold", y=0.995,
    )
    fig.text(
        0.5, 0.004,
        "Use separate UMAPs only to inspect internal separation. Use the joint UMAP and similarity heatmap to compare systems. "
        "A close 2-D position alone is not evidence of subtype equivalence.",
        ha="center", fontsize=10,
    )
    fig.tight_layout(rect=[0, 0.016, 1, 0.975])
    fig.savefig(OUT_DIR / "05_cross_system_subtype_summary.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    # Coordinates.
    new_coords = new_df[[ID_COL, SUBTYPE_COL, PHI_COL]].copy()
    new_coords["umap1"] = new_umap[:, 0]
    new_coords["umap2"] = new_umap[:, 1]
    new_coords.to_csv(OUT_DIR / "new_system_umap_coordinates.csv", index=False)

    old_coords = old_df[[ID_COL, SUBTYPE_COL, PHI_COL]].copy()
    old_coords["umap1"] = old_umap[:, 0]
    old_coords["umap2"] = old_umap[:, 1]
    old_coords.to_csv(OUT_DIR / "old_system_umap_coordinates.csv", index=False)

    joint_coords = pd.DataFrame({
        "system": joint_system,
        ID_COL: pd.concat([new_df[ID_COL], old_df[ID_COL]], ignore_index=True),
        SUBTYPE_COL: pd.concat([new_df[SUBTYPE_COL], old_df[SUBTYPE_COL]], ignore_index=True),
        PHI_COL: pd.concat([new_df[PHI_COL], old_df[PHI_COL]], ignore_index=True),
        "joint_umap1": joint_umap[:, 0],
        "joint_umap2": joint_umap[:, 1],
    })
    joint_coords.to_csv(OUT_DIR / "joint_system_umap_coordinates.csv", index=False)

    # Numerical matrices and match tables.
    for name, matrix in mats.items():
        matrix.to_csv(OUT_DIR / f"subtype_{name}_matrix.csv", index=True)

    forward.to_csv(OUT_DIR / "best_old_match_for_each_new_subtype.csv", index=False)
    reverse.to_csv(OUT_DIR / "best_new_match_for_each_old_subtype.csv", index=False)

    centroid_forward.to_csv(
        OUT_DIR / "best_old_match_by_centroid_distance.csv", index=False
    )
    centroid_reverse.to_csv(
        OUT_DIR / "best_new_match_by_centroid_distance.csv", index=False
    )

    summary = {
        "new_results_csv": str(new_csv),
        "old_results_csv": str(old_csv),
        "new_subjects": int(len(new_df)),
        "old_subjects": int(len(old_df)),
        "shared_analyzed_subject_ids": int(len(shared_ids)),
        "new_subtypes_compared": new_subtypes,
        "old_subtypes_compared": old_subtypes,
        "profile_weight": PROFILE_WEIGHT,
        "distribution_weight": DISTRIBUTION_WEIGHT,
        "harmonization": "within-system rank-Gaussian transform for each of 14 biomarkers",
        "matching_space": "original 14-D harmonized biomarker space",
        "centroid_only_metric": (
            "Euclidean distance between NEW and OLD subtype mean vectors in the "
            "14-D harmonized biomarker space; lower distance is more similar"
        ),
        "centroid_similarity_transform": (
            "exp(-centroid_distance / median positive cross-system centroid distance); "
            "used for display only, while nearest matches use raw minimum distance"
        ),
        "centroid_matching_uses_umap_distance": False,
        "joint_visualization": "single UMAP fit to concatenated NEW and OLD harmonized subjects",
        "warning": (
            "Separate UMAP coordinates are not directly comparable. The OLD amyloid "
            "measurement is manual neuritic-plaque count while NEW is digital amyloid density."
        ),
    }
    with open(OUT_DIR / "comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nTop NEW -> OLD matches:")
    print(forward.to_string(index=False))
    print("\nFinished. Main figure:")
    print(OUT_DIR / "05_cross_system_subtype_summary.png")
    print("Clean joint presentation figure (no match lines):")
    print(OUT_DIR / "03b_joint_system_umap_matches_clean.png")
    print("Centroid-only figure with matching links retained:")
    print(OUT_DIR / "03c_joint_system_umap_centroids_only.png")
    print("Centroid-only figure without match lines:")
    print(OUT_DIR / "03d_joint_system_umap_centroids_no_links.png")
    print("Centroid-distance-only matching figure:")
    print(OUT_DIR / "03e_joint_system_umap_centroid_distance_matches.png")
    print("Centroid-distance-only heatmap:")
    print(OUT_DIR / "04b_centroid_distance_heatmap.png")
    print("\nTop NEW -> OLD matches using ONLY 14-D centroid distance:")
    print(centroid_forward.to_string(index=False))


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        main()

