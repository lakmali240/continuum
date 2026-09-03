#!/usr/bin/env python3
"""
continuum_train_new_cohort.py

End-to-end CONTINUUM training and analysis pipeline for the NEW
(discovery) autopsy cohort: data loading and normalization, model
definition, cross-validated subtype-count selection, final-model
training, subject staging, trajectory visualization, and every post-hoc
SNP / genetic association test reported for this cohort.

This is a single, self-contained script: running it once reproduces every
NEW-cohort figure and table in the CONTINUUM chapter. The companion script
`continuum_train_old_cohort.py` runs the identical architecture, training
recipe, and post-hoc tests independently on the OLD (validation) cohort.

Pipeline stage
--------------
Implements the methodology described in dissertation Sections
"Generative Model and Design Rationale" through "Training and Inference":
a shared inference network amortizes posterior inference over a
categorical subtype and a continuous Beta-distributed stage, and a
per-subtype trajectory network parameterizes each subtype's expected
biomarker trajectory as a monotone, piecewise-linear curve over the
stage axis. Section numbers below refer to that chapter.

Trajectory-tail regularization
-------------------------------
Section "Constraining Unsupported Trajectory Tails" describes a failure
mode of the monotone cumulative-sum trajectory parameterization: in knot
regions a subtype has no posterior stage support for, the untrained
increment defaults to a small positive value rather than zero, and AdamW
weight decay pulls the raw parameter back toward that positive default --
manufacturing spurious late-stage rise in exactly the least-supported
subtypes. Two complementary measures address this (Section 3 below):
  1. Weight decay is applied to the inference network only, never to the
     trajectory network, removing the mechanism that pulls unsupported
     increments toward their nonzero default.
  2. A coverage-weighted shrinkage penalty (`LAMBDA_COV`, Eq. "coverage
     penalty" in the chapter) shrinks trajectory increments locally,
     in proportion to how little posterior stage mass a subtype places
     near that knot -- flattening a trajectory only where its subjects
     do not go, without suppressing genuine rise elsewhere.
A third candidate fix -- a fixed negative bias on the pre-softplus
increment parameter (`INC_BIAS`) -- was explored during development and is
documented in the chapter as *not adopted*: it requires hand-selecting a
constant, did not fully resolve the artifact, and suppressed genuine rise
in well-supported regions too. `INC_BIAS` is left in the config below,
defaulted to 0.0 (disabled), purely so the ablation is reproducible.

Reproducibility note
---------------------
`LAMBDA_COV` below defaults to the value used during development of the
shrinkage penalty. The dissertation's reported configuration uses
`LAMBDA_COV = 0.05` (the largest value that substantially reduced spurious
late-stage rise without visibly flattening genuine slope; see the
chapter's model-configuration section). If you are trying to reproduce the
published figures exactly, set `LAMBDA_COV = 0.05` and confirm it against
your own `tail_artifact_report.csv` (Section 26) before relying on the
output.

Known limitation carried through unchanged: `SOFT_FLOOR` (Section 2) is a
hard floor at zero. Roughly 29% of the training matrix sits exactly at
this floor, which is why the low-pathology subtype absorbs a large number
of near-floor subjects (see the chapter's Limitations section). Making the
floor a genuine soft minimum, or relocating the location parameter to a
low control percentile, is a separate change with different downstream
consequences and is intentionally left as a config knob rather than
silently applied.

Input
-----
The NEW-system neuropathology workbook (`UBER_NP_PATH`) and SNP workbook
(`SNP_PATH`); see README.md for the expected sheet names and columns.

Output
------
Written to `OUTPUT_DIR`: the trained model, per-subject subtype/stage
assignments (`subject_results_full.csv`), trajectory and diagnostic
figures, and every post-hoc statistical test table used downstream by
`cross_cohort_correspondence.py` and `snp_hypothesis_validation.py`.
"""

# ═══════════════════════════════════════════════════════════════════════════
# IMPORTS & TIMER
# ═══════════════════════════════════════════════════════════════════════════
import time as _time
_script_start = _time.time()

def elapsed():
    m, s = divmod(int(_time.time() - _script_start), 60)
    h, m = divmod(m, 60)
    return f"[{h:02d}h{m:02d}m{s:02d}s]"

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.cm as cm
from matplotlib.patches import FancyBboxPatch, Ellipse
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import seaborn as sns
import os, json, gc, copy, warnings, multiprocessing
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta, kl_divergence
from torch.optim.lr_scheduler import CosineAnnealingLR

from scipy import stats
from scipy.stats import spearmanr
from scipy.stats import beta as sp_beta
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests
from joblib import Parallel, delayed

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════
# Data paths default to the repo's own data/ layout and can be overridden
# with environment variables so the script runs unmodified on any machine.
UBER_NP_PATH = os.environ.get(
    "CONTINUUM_NEW_NP_XLSX",
    os.path.join("data", "new_cohort", "Uber_NP.xlsx"),
)
SNP_PATH = os.environ.get(
    "CONTINUUM_NEW_SNP_XLSX",
    os.path.join("data", "new_cohort", "snp_panel.xlsx"),
)
OUTPUT_DIR = os.environ.get(
    "CONTINUUM_NEW_OUTPUT_DIR",
    os.path.join("outputs", "new_cohort"),
)

# ── Model / training hyperparameters (Section "Model Configuration and
#    Training Details") ─────────────────────────────────────────────────
K_CV_MAX    = 12        # max candidate subtype count swept in cross-validation
K_RANGE     = list(range(1, K_CV_MAX + 1))
N_KNOTS     = 20        # trajectory knots per subtype/biomarker
HID         = 48        # inference-network hidden width
N_EPOCHS    = 5000       # final-model training epochs (full-batch AdamW)
LR          = 2e-3
WD          = 1e-5      # weight decay -- inference network only, see Section 3
KL_ANNEAL   = 1500       # epochs over which the two KL terms are annealed in
N_PHI_SAMP  = 10         # Monte Carlo stage samples per subject per step
SEED        = 42         # single global seed (shared, independent fits)
N_FOLDS     = 10         # cross-validation folds for K selection
CV_EPOCHS   = 800
CV_PHI_SAMP = 3
AGE_CORRECT = True

# ── Trajectory-tail regularization (Section "Constraining Unsupported
#    Trajectory Tails") ─────────────────────────────────────────────────
INC_BIAS        = 0.0   # pre-softplus negative bias; NOT ADOPTED in the
                         # dissertation's final model (see module docstring),
                         # kept at 0.0 (disabled) for reproducibility of the
                         # ablation history
INC_SCALE       = 0.3   # softplus scale for trajectory increments
TRAJ_WD         = 0.0   # weight decay on trajectory-network parameters;
                         # kept at 0 so decay cannot manufacture spurious rise
LAMBDA_COV      = 0.02  # coverage-weighted shrinkage strength (see module
                         # docstring for the dissertation's reported value)
COV_SIGMA_KNOTS = 1.5   # coverage kernel width, in knot units

# ── Section 25 (soft-assignment observed vs predicted) ────────────────────
SOFT_WEIGHT_MIN = 0.01   # min posterior weight for a subject to be plotted
SHOW_PHI_CI     = True   # draw 90% phi CI bars

# ── Post-hoc stats settings ───────────────────────────────────────────────
N_BOOT      = 2000
SNP_ENR_POS =  0.25
SNP_ENR_NEG = -0.25

# ── Biomarker columns ─────────────────────────────────────────────────────
AMYLOID_COLS = ['front_amydens', 'temp_amydens', 'par_amydens',
                'occ_amydens',   'hip_amydens',  'sub_amydens']
NFT_COLS     = ['front_nftdens', 'temp_nftdens', 'par_nftdens', 'occ_nftdens',
                'amy_nftdens',   'hip_nftdens',  'ent_nftdens', 'sub_nftdens']
BIOMARKER_COLS   = AMYLOID_COLS + NFT_COLS
BIOMARKER_LABELS = [
    'Frontal Amyloid',   'Temporal Amyloid', 'Parietal Amyloid',
    'Occipital Amyloid', 'Hippocampal Amyloid', 'Subiculum Amyloid',
    'Frontal NFT',       'Temporal NFT',     'Parietal NFT',
    'Occipital NFT',     'Amygdala NFT',     'Hippocampal NFT',
    'Entorhinal NFT',    'Subiculum NFT']
N_AMY = len(AMYLOID_COLS)
N_NFT = len(NFT_COLS)
N_BIO = len(BIOMARKER_COLS)

# ── Region colours ────────────────────────────────────────────────────────
AMY_REGION_COLORS = ['#E63946','#F4A261','#2A9D8F',
                     '#264653','#9B5DE5','#F72585']
NFT_REGION_COLORS = ['#D62828','#F77F00','#4361EE','#52B788',
                     '#7B2D8B','#FF6B6B','#3A86FF','#6D4C41']
AMY_REGION_LABELS = ['Frontal','Temporal','Parietal',
                     'Occipital','Hippocampal','Subiculum']
NFT_REGION_LABELS = ['Frontal','Temporal','Parietal','Occipital',
                     'Amygdala','Hippocampal','Entorhinal','Subiculum']
BRAAK_RANK = {'Entorhinal':1,'Hippocampal':2,'Subiculum':3,'Amygdala':4,
              'Temporal':5,'Frontal':6,'Parietal':7,'Occipital':8}

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── SINGLE GLOBAL SEED ────────────────────────────────────────────────────
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
rng = np.random.default_rng(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"{'='*70}")
print(f"  CONTINUUM — NEW (discovery) cohort training run")
print(f"  Model covariates : NONE (pure biomarker-driven)")
print(f"  K selection      : 1-Standard-Error rule (Chen & Yang 2021)")
print(f"  Seeding          : SINGLE GLOBAL SEED")
print(f"  Tail regularization : INC_BIAS={INC_BIAS}  TRAJ_WD={TRAJ_WD}  "
      f"LAMBDA_COV={LAMBDA_COV}")
print(f"{'='*70}")
print(f"{elapsed()} Device: {device} | K_max={K_CV_MAX} | epochs={N_EPOCHS}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1 — Load, clean and merge
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{elapsed()} SECTION 1: Loading data")

df_np  = (pd.read_excel(UBER_NP_PATH, sheet_name='Uber NP')
            .dropna(subset=['referenceno'])
            .drop_duplicates(subset='referenceno'))
df_snp = (pd.read_excel(SNP_PATH, sheet_name='uky.25snps')
            .dropna(subset=['R#'])
            .drop_duplicates(subset='R#'))

POLY_SNPS = [c for c in df_snp.columns
             if c.startswith('rs') and df_snp[c].nunique() > 1]
print(f"{elapsed()} NP rows: {len(df_np)} | SNP rows: {len(df_snp)} "
      f"| Polymorphic SNPs: {len(POLY_SNPS)}")

df_merged   = df_np.merge(df_snp, left_on='referenceno', right_on='R#', how='inner')
df_complete = (df_merged[df_merged[BIOMARKER_COLS].notna().all(axis=1)]
               .reset_index(drop=True))
print(f"{elapsed()} Complete cases (NP n SNP, all biomarkers present): {len(df_complete)}")

df_complete['sex_bin'] = (df_complete['SEX'] == 2).astype(float)
print(f"{elapsed()} SEX recoded: 0=Male (n={int((df_complete['sex_bin']==0).sum())}), "
      f"1=Female (n={int((df_complete['sex_bin']==1).sum())})")

n_mmse_bad = int((df_complete['MMSE'] > 30).sum())
df_complete.loc[df_complete["MMSE"] > 30, "MMSE"] = 30.0
print(f"{elapsed()} MMSE outliers (>30) capped at 30: {n_mmse_bad} subjects")

df_complete['e4_carrier'] = df_complete['apoe'].str.contains('e4').astype(float)
df_complete['e4_dosage']  = pd.to_numeric(df_complete['rs429358_C'], errors='coerce')

print(f"\n{df_complete['lastclindx'].value_counts().to_string()}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2 — Robust, symmetric, control-anchored normalization
# ═══════════════════════════════════════════════════════════════════════════
# Implements dissertation Section "Normalization and External Variables":
#   location : control-subject MEDIAN (age-corrected)
#   scale    : full-cohort SD, floored at a fraction of the median SD
#   floor    : SOFT_FLOOR (currently 0.0 -- a HARD floor; see the module
#              docstring's "Known limitation" note)
#   ceiling  : symmetric per-marker winsorization at one common percentile
print(f"\n{elapsed()} SECTION 2: Robust control-anchored normalization")

SIGMA_FLOOR_FRAC = 0.25
SOFT_FLOOR       = 0.0     # set negative (e.g. -0.5) to keep low-end signal
WINSOR_PCT       = 99.0

ctrl_idx = (df_complete['lastclindx'] == 'NORMAL').values
data_raw = df_complete[BIOMARKER_COLS].values.astype(float)
age_all  = df_complete['ageatdeath'].values.reshape(-1, 1)
mca      = float(df_complete.loc[ctrl_idx, 'ageatdeath'].mean())

if AGE_CORRECT:
    for i in range(N_BIO):
        reg = LinearRegression().fit(age_all[ctrl_idx], data_raw[ctrl_idx, i])
        data_raw[:, i] -= float(reg.coef_[0]) * (age_all.flatten() - mca)

cm_ctrl = np.median(data_raw[ctrl_idx], axis=0)

cohort_sd   = data_raw.std(0)
sigma_floor = SIGMA_FLOOR_FRAC * float(np.median(cohort_sd))
cs_ctrl     = np.maximum(cohort_sd, sigma_floor)
cs_ctrl[cs_ctrl < 1e-6] = 1e-6

data_zscore = np.maximum((data_raw - cm_ctrl) / cs_ctrl, SOFT_FLOOR)

winsor_cap  = np.percentile(data_zscore, WINSOR_PCT, axis=0)
winsor_cap  = np.maximum(winsor_cap, SOFT_FLOOR + 1e-3)
data_zscore = np.minimum(data_zscore, winsor_cap)

all_zero    = (data_zscore <= SOFT_FLOOR).all(1)
print(f"{elapsed()} Removing {all_zero.sum()} subjects with no above-normal pathology")
data_zscore = data_zscore[~all_zero]
df_analysis = df_complete[~all_zero].reset_index(drop=True)
M           = len(data_zscore)

bio_min   = data_zscore.min(0)
bio_max   = data_zscore.max(0)
bio_range = bio_max - bio_min
bio_range[bio_range < 1e-6] = 1e-6
data_norm = (data_zscore - bio_min) / bio_range

# Persist the exact training z-scores so downstream plotting scripts use
# them directly rather than re-deriving them from the filtered CSV.
np.save(os.path.join(OUTPUT_DIR, 'data_zscore.npy'), data_zscore)

_amy_mz = float(data_zscore[:, :N_AMY].mean()); _nft_mz = float(data_zscore[:, N_AMY:].mean())
_pct_zero = float((data_zscore <= SOFT_FLOOR).mean() * 100)
print(f"{elapsed()} Block-mean z  amyloid={_amy_mz:.2f}  NFT={_nft_mz:.2f}  "
      f"(ratio NFT/amyloid={_nft_mz/max(_amy_mz,1e-9):.2f})")
print(f"{elapsed()} Cells at the floor: {_pct_zero:.1f}%  "
      f"(a high fraction here reflects the hard-floor limitation noted "
      f"in the module docstring)")
print(f"{elapsed()} Final dataset: {M} subjects x {N_BIO} biomarkers")
print(f"{elapsed()} Saved: data_zscore.npy")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 3 — Model architecture
# ═══════════════════════════════════════════════════════════════════════════
# Implements dissertation Sections "Trajectory Network", "Inference Network"
# and "Constraining Unsupported Trajectory Tails".
print(f"\n{elapsed()} SECTION 3: Building model")

class TrajectoryNetwork(nn.Module):
    """Per-subtype, monotone, piecewise-linear biomarker trajectories.

    For each (subtype, biomarker) pair the curve is built from `n_knots`
    non-negative increments (via a softplus transform, so the curve can
    only rise or plateau as stage phi increases), cumulatively summed and
    passed through a sigmoid so every curve stays in (0, 1). The value at
    an arbitrary phi is linear interpolation between the two bracketing
    knots. See dissertation Section "Trajectory Network", Eq. for the
    knot construction.

    `INC_BIAS` shifts the pre-softplus increment argument. A negative bias
    makes an *untrained* knot's default increment small rather than a
    substantial fixed positive step, which matters for the tail-artifact
    fix described in the module docstring; it defaults to 0.0 (disabled)
    to match the dissertation's adopted configuration.
    """
    def __init__(self, n_bio, k_max, n_knots):
        super().__init__()
        self.n_bio = n_bio; self.k_max = k_max; self.n_knots = n_knots
        self.raw_inc  = nn.Parameter(torch.randn(k_max, n_knots, n_bio) * 0.5)
        self.lv_base  = nn.Parameter(torch.zeros(n_bio) - 1.0)
        self.lv_slope = nn.Parameter(torch.zeros(n_bio))

    def increments(self, ki):
        """Non-negative per-knot increments for the given subtype index/indices."""
        return F.softplus(self.raw_inc[ki] + INC_BIAS) * INC_SCALE

    def _knots(self, ki):
        """Knot values in (0, 1) for the given subtype(s): cumulative sum of
        increments, prepended with a zero knot, passed through a sigmoid."""
        raw = torch.cumsum(self.increments(ki), dim=1)
        z   = torch.zeros(ki.shape[0], 1, self.n_bio, device=raw.device)
        return torch.sigmoid(torch.cat([z, raw], 1) - 3.0)

    def forward(self, ki, phi):
        """Expected biomarker mean and log-variance at stage `phi` for
        subtype(s) `ki`, by linear interpolation between bracketing knots."""
        kn    = self._knots(ki)
        idx_f = phi * self.n_knots
        ilo   = idx_f.long().clamp(0, self.n_knots - 1)
        ihi   = (ilo + 1).clamp(0, self.n_knots)
        fr    = idx_f - ilo.float()
        lo = kn.gather(1, ilo.unsqueeze(-1).expand(-1,-1,self.n_bio)).squeeze(1)
        hi = kn.gather(1, ihi.unsqueeze(-1).expand(-1,-1,self.n_bio)).squeeze(1)
        mu = lo + fr * (hi - lo)
        lv = (self.lv_base + self.lv_slope * phi).expand_as(mu).clamp(-6, 2)
        return mu, lv

    @torch.no_grad()
    def gen_trajectory(self, k, n_pts=200):
        """Return the full phi in [0, 1] curve for subtype k, densely sampled
        for plotting: (phi, mean, log-variance) arrays of length n_pts."""
        dev = next(self.parameters()).device
        phi = torch.linspace(0, 1, n_pts, device=dev).unsqueeze(1)
        ki  = torch.full((n_pts,), k, dtype=torch.long, device=dev)
        mu, lv = self.forward(ki, phi)
        return phi.squeeze().cpu().numpy(), mu.cpu().numpy(), lv.cpu().numpy()


class InferenceNetwork(nn.Module):
    """Shared encoder mapping a subject's biomarker vector to an approximate
    posterior over subtype (categorical, via softmax logits) and, per
    candidate subtype, a Beta posterior over stage phi. See dissertation
    Section "Inference Network": a two-hidden-layer MLP backbone (ELU +
    LayerNorm) feeds a subtype-logit head and per-subtype Beta shape-
    parameter heads (shifted softplus keeps alpha, beta bounded away from
    zero near phi = 0, 1).
    """
    def __init__(self, n_bio, k_max, hid):
        super().__init__()
        self.k_max = k_max
        self.bb  = nn.Sequential(
            nn.Linear(n_bio, hid), nn.ELU(), nn.LayerNorm(hid),
            nn.Linear(hid, hid),   nn.ELU(), nn.LayerNorm(hid))
        self.zh  = nn.Linear(hid, k_max)
        self.pha = nn.ModuleList([nn.Linear(hid,1) for _ in range(k_max)])
        self.phb = nn.ModuleList([nn.Linear(hid,1) for _ in range(k_max)])

    def forward(self, x):
        """Return (subtype logits, per-subtype Beta alpha, per-subtype Beta beta)."""
        h = self.bb(x)
        return (self.zh(h),
                torch.stack([F.softplus(a(h)).squeeze(-1)+0.5 for a in self.pha],1),
                torch.stack([F.softplus(b(h)).squeeze(-1)+0.5 for b in self.phb],1))


def knot_coverage(phi_samp, w, n_knots, sigma_knots=COV_SIGMA_KNOTS):
    """Soft posterior stage-mass coverage over the `n_knots` trajectory
    knots for one subtype, used by the coverage-weighted shrinkage penalty
    (dissertation Section "Constraining Unsupported Trajectory Tails").

    A Gaussian-smoothed histogram of a subtype's posterior stage samples,
    weighted by each subject's subtype responsibility. This score is
    detached from the computational graph before use: it marks *where*
    posterior support exists without itself being optimized.

    Args:
        phi_samp: (S, B) sampled stage values, detached.
        w: (B,) subtype-responsibility weights qz[:, k], detached.
        n_knots: number of trajectory knots.
        sigma_knots: Gaussian kernel width, in knot units.

    Returns:
        (n_knots,) tensor in [0, 1], normalized so the best-covered knot = 1.
    """
    dev = phi_samp.device
    pos = torch.arange(1, n_knots + 1, device=dev, dtype=torch.float32) / n_knots
    sig = sigma_knots / n_knots
    d   = phi_samp.reshape(-1, 1) - pos.reshape(1, -1)
    ker = torch.exp(-0.5 * (d / sig) ** 2)
    ww  = w.repeat(phi_samp.shape[0]).reshape(-1, 1)
    cov = (ker * ww).sum(0)
    return cov / cov.max().clamp(min=1e-8)


class CONTINUUM(nn.Module):
    """Full model: amortized joint inference over subtype and stage, plus
    the per-subtype trajectory generator. The subtype prior is a fixed
    uniform distribution p(z=k) = 1/K (dissertation Section "Inference
    Network"); no covariate network of any kind feeds the prior or the
    encoder, so every post-hoc genetic/clinical association reported later
    in this script is model-blind by construction.
    """
    def __init__(self, n_bio, k_max, n_knots, hid, n_phi_samp=4):
        super().__init__()
        self.n_bio = n_bio; self.k_max = k_max; self.n_phi_samp = n_phi_samp
        self.traj = TrajectoryNetwork(n_bio, k_max, n_knots)
        self.inf  = InferenceNetwork(n_bio, k_max, hid)

    def compute_elbo(self, x, kl_w=1.0):
        """Per-batch training loss: negative ELBO (marginalized over subtype,
        dissertation Eq. "ELBO") plus diversity, entropy, and coverage-
        shrinkage regularization terms (Eq. "loss"). `kl_w` anneals the two
        KL terms from 0 to 1 over the warm-up period (Section "Training and
        Inference")."""
        B  = x.shape[0]; ns = self.n_phi_samp; K = self.k_max
        zl, pa, pb = self.inf(x)
        qz  = F.softmax(zl, -1)
        lqz = F.log_softmax(zl, -1)
        lpz = torch.full_like(lqz, -np.log(K))
        kl_z = (qz * (lqz - lpz)).sum(-1)

        phi_prior = Beta(torch.tensor(2.0, device=x.device),
                         torch.tensor(2.0, device=x.device))
        rec  = torch.zeros(B, device=x.device)
        kl_t = torch.zeros(B, device=x.device)
        cov_pen = torch.zeros((), device=x.device)
        cov_min = 1.0

        for k in range(K):
            wk = qz[:, k]
            if wk.max().item() < 1e-6:
                continue
            q_phi    = Beta(pa[:, k], pb[:, k])
            kl_phi_k = kl_divergence(q_phi, phi_prior)
            phi_samp = q_phi.rsample((ns,)).clamp(1e-4, 1-1e-4)
            ki = torch.full((B,), k, dtype=torch.long, device=x.device)
            rk = torch.zeros(B, device=x.device)
            for s in range(ns):
                mu, lv = self.traj(ki, phi_samp[s].unsqueeze(1))
                rk += (-0.5*(np.log(2*np.pi)+lv+(x-mu)**2/torch.exp(lv))).sum(-1)
            rec  += wk * rk / ns
            kl_t += wk * kl_phi_k

            # Coverage-weighted shrinkage: penalize increments in knot
            # regions this subtype's subjects place little posterior stage
            # mass on. `cov` is detached (it only marks where the data is);
            # gradients from this term flow into raw_inc alone, and only in
            # proportion to (1 - coverage), so well-supported regions are
            # left free to rise.
            if LAMBDA_COV > 0:
                cov   = knot_coverage(phi_samp.detach(), wk.detach(),
                                      self.traj.n_knots)
                inc_k = self.traj.increments(torch.tensor([k], device=x.device))[0]
                cov_pen = cov_pen + ((1.0 - cov).unsqueeze(-1) * inc_k).sum()
                cov_min = min(cov_min, float(cov.min()))

        elbo = rec - kl_w * (kl_z + kl_t)

        # Diversity term: mean pairwise distance between subtypes' fully
        # progressed (phi = 1) end-states, discouraging trajectory collapse.
        ends = torch.stack([
            self.traj._knots(torch.tensor([k], device=x.device))[0,-1]
            for k in range(K)])
        div   = torch.cdist(ends.unsqueeze(0), ends.unsqueeze(0)).squeeze().mean()
        # Entropy term: discourages a single dominant subtype at the
        # population (batch-averaged responsibility) level.
        avg_u = qz.mean(0)
        ent   = -(avg_u * torch.log(avg_u + 1e-10)).sum()
        loss  = -elbo.mean() - 1.0*div - 2.0*ent + LAMBDA_COV * cov_pen
        n_act = (avg_u > 0.5/K).sum().item()

        return loss, {'elbo': elbo.mean().item(), 'rec': rec.mean().item(),
                      'kl_z': kl_z.mean().item(), 'kl_t': kl_t.mean().item(),
                      'div': div.item(), 'n_act': n_act,
                      'cov_pen': float(cov_pen), 'cov_min': cov_min}

    @torch.no_grad()
    def stage_subjects(self, x):
        """Hard subtype/stage assignment for each subject: subtype = mode of
        q(z|x); stage = mean of the selected subtype's Beta posterior, with
        a 90% credible interval from the Beta quantiles (dissertation
        Section "Training and Inference")."""
        self.eval()
        zl, pa, pb = self.inf(x)
        qz        = F.softmax(zl, -1)
        subs      = qz.argmax(-1)
        sub_probs = qz.max(-1).values
        bi  = torch.arange(x.shape[0], device=x.device)
        aa  = pa[bi, subs].cpu().numpy()
        bb_ = pb[bi, subs].cpu().numpy()
        phi_mean = aa / (aa + bb_)
        phi_lo = np.array([sp_beta.ppf(0.05, a, b) for a,b in zip(aa, bb_)])
        phi_hi = np.array([sp_beta.ppf(0.95, a, b) for a,b in zip(aa, bb_)])
        return (subs.cpu().numpy()+1, sub_probs.cpu().numpy(),
                phi_mean, phi_lo, phi_hi, qz.cpu().numpy())

    @torch.no_grad()
    def soft_assignments(self, x):
        """Full posterior stage estimate (mean + 90% CI) under every
        candidate subtype, for every subject -- used by the soft-assignment
        observed-vs-predicted diagnostics in Section 25."""
        self.eval()
        zl, pa, pb = self.inf(x)
        qz = F.softmax(zl, -1).cpu().numpy()
        a, b = pa.cpu().numpy(), pb.cpu().numpy()
        return qz, a/(a+b), sp_beta.ppf(0.05, a, b), sp_beta.ppf(0.95, a, b)


def make_optimizer(m, lr=LR, wd=WD):
    """AdamW with weight decay applied to the inference network only. This
    is the second half of the trajectory-tail regularization described in
    the module docstring: leaving the trajectory network's own weight decay
    at TRAJ_WD=0 removes the mechanism that would otherwise pull unsupported
    knot increments back toward their nonzero default."""
    return torch.optim.AdamW(
        [{'params': m.inf.parameters(),  'weight_decay': wd},
         {'params': m.traj.parameters(), 'weight_decay': TRAJ_WD}], lr=lr)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4 — Prepare tensors  (biomarkers only; no covariate tensor)
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{elapsed()} SECTION 4: Preparing tensors")
X = torch.tensor(data_norm, dtype=torch.float32, device=device)

age_z = ((df_analysis['ageatdeath'].values - df_analysis['ageatdeath'].mean())
         / df_analysis['ageatdeath'].std())
sex_z = df_analysis['sex_bin'].values.astype(float)
cov_np    = np.column_stack([age_z, sex_z])
COV_NAMES = ['Age at death', 'Sex (Female=1)']

print(f"{elapsed()} X: {X.shape}")
print(f"{elapsed()} NOTE: No covariates are used in the CONTINUUM model.")
print(f"{elapsed()} NOTE: {len(POLY_SNPS)} SNPs reserved for post-hoc analysis only")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5 — Cross-validation + 1SE rule for K selection
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{elapsed()} SECTION 5: Cross-validation (CVIC + 1SE), K=1..{K_CV_MAX}")

strat_labels = LabelEncoder().fit_transform(
    df_analysis['lastclindx'].fillna('UNK').values)
skf    = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
cv_res = {k: [] for k in K_RANGE}

for fi, (tr_i, te_i) in enumerate(skf.split(data_norm, strat_labels)):
    print(f"  Fold {fi+1}/{N_FOLDS}")
    Xtr = torch.tensor(data_norm[tr_i], dtype=torch.float32, device=device)
    Xte = torch.tensor(data_norm[te_i], dtype=torch.float32, device=device)
    for kt in K_RANGE:
        cv_m   = CONTINUUM(N_BIO, kt, N_KNOTS, HID, CV_PHI_SAMP).to(device)
        cv_opt = make_optimizer(cv_m)  # inference-network-only weight decay
        cv_m.train()
        for ep in range(CV_EPOCHS):
            loss, _ = cv_m.compute_elbo(Xtr, min(1.0, ep/200))
            cv_opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(cv_m.parameters(), 5.0)
            cv_opt.step()
        cv_m.eval()
        with torch.no_grad():
            _, td = cv_m.compute_elbo(Xte, 1.0)
        cv_res[kt].append(td['rec'])
        del cv_m, cv_opt; gc.collect()
        if device.type == 'cuda': torch.cuda.empty_cache()
    del Xtr, Xte; gc.collect()

ll_mat   = np.array([cv_res[k] for k in K_RANGE])
mean_ll  = ll_mat.mean(axis=1)
se_ll    = ll_mat.std(axis=1) / np.sqrt(N_FOLDS)
cvic     = -2 * mean_ll

opt_k_min = K_RANGE[int(np.argmin(cvic))]
print(f"{elapsed()} CVIC: {np.round(cvic,1).tolist()}")
print(f"{elapsed()} Standard min-CVIC K = {opt_k_min}")

best_idx    = int(np.argmin(cvic))
threshold   = mean_ll[best_idx] - se_ll[best_idx]
eligible    = [i for i, k in enumerate(K_RANGE) if mean_ll[i] >= threshold]
opt_k_1se   = K_RANGE[eligible[0]] if eligible else opt_k_min
print(f"{elapsed()} 1SE threshold  = {threshold:.4f}  (best LL={mean_ll[best_idx]:.4f}"
      f"  -  1xSE={se_ll[best_idx]:.4f})")
print(f"{elapsed()} >>> FINAL SELECTED K = {opt_k_1se} (1SE rule) <<<")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6))
a1.fill_between(K_RANGE, cvic - 2*se_ll, cvic + 2*se_ll,
                alpha=0.15, color='royalblue', label='+/-1 SE band')
a1.plot(K_RANGE, cvic, 'o-', color='royalblue', lw=2, ms=8, label='CVIC (mean)')
a1.axhline(-2*threshold, color='darkorange', ls='--', lw=1.8,
           label=f'1SE threshold (CVIC={-2*threshold:.1f})')
a1.axvline(opt_k_min, color='green', ls=':', lw=2, alpha=0.7,
           label=f'Min-CVIC K={opt_k_min}')
a1.axvline(opt_k_1se, color='red', ls='-', lw=2.5, alpha=0.85,
           label=f'1SE rule K={opt_k_1se}  <- selected')
a1.scatter([opt_k_1se], [cvic[opt_k_1se-1]], color='red', s=200, zorder=6,
           edgecolors='black', lw=1.5)
a1.set_xlabel('Number of Subtypes (K)', fontsize=12)
a1.set_ylabel('CVIC  (lower = better)', fontsize=12)
a1.set_title('CONTINUUM — K Selection via 1SE Rule\n'
             'Red = selected K  |  Green = raw min-CVIC  |  Orange = 1SE threshold',
             fontsize=11, fontweight='bold')
a1.set_xticks(K_RANGE); a1.grid(alpha=0.3); a1.legend(fontsize=9)

for ki, k in enumerate(K_RANGE):
    fl = ll_mat[ki]
    a2.scatter([k]*len(fl), fl, alpha=0.45, s=35, color='steelblue')
    a2.scatter(k, mean_ll[ki], color='red', s=120, zorder=5, marker='D')
    a2.errorbar(k, mean_ll[ki], yerr=se_ll[ki], fmt='none',
                color='red', capsize=4, lw=1.5, zorder=4)
a2.axhline(threshold, color='darkorange', ls='--', lw=1.8, label='1SE threshold')
a2.axvline(opt_k_1se, color='red', ls='-', lw=2.5, alpha=0.75,
           label=f'Selected K={opt_k_1se}')
a2.set_xlabel('Number of Subtypes (K)', fontsize=12)
a2.set_ylabel('Test Log-Likelihood per Fold', fontsize=12)
a2.set_title('Per-Fold Test LLs\nRed diamond = mean +/- 1SE  |  Blue dots = folds',
             fontsize=11, fontweight='bold')
a2.set_xticks(K_RANGE); a2.grid(alpha=0.3); a2.legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR,'CVIC_1se_rule.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"{elapsed()} Saved: CVIC_1se_rule.png")

k_sel_df = pd.DataFrame({
    'K':             K_RANGE,
    'mean_test_LL':  np.round(mean_ll, 4),
    'se_test_LL':    np.round(se_ll, 4),
    'CVIC':          np.round(cvic, 4),
    'above_1se_threshold': mean_ll >= threshold,
    'min_cvic_selected':   [k == opt_k_min for k in K_RANGE],
    '1se_selected':        [k == opt_k_1se for k in K_RANGE],
})
k_sel_df.to_csv(os.path.join(OUTPUT_DIR,'k_selection_1se.csv'), index=False)

K_FINAL = opt_k_1se


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 6 — Train final model
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{elapsed()} SECTION 6: Training final model (K={K_FINAL}, {N_EPOCHS} epochs)")
model = CONTINUUM(N_BIO, K_FINAL, N_KNOTS, HID, N_PHI_SAMP).to(device)
print(f"{elapsed()} Parameters: {sum(p.numel() for p in model.parameters()):,}")

opt   = make_optimizer(model)  # inference-network-only weight decay
sched = CosineAnnealingLR(opt, T_max=N_EPOCHS, eta_min=1e-5)
hist  = {k:[] for k in ['ep','loss','elbo','rec','kl_z','kl_t','div','n_act',
                        'lr','cov_pen','cov_min']}
best_loss, best_state = float('inf'), None

print(f"{'Ep':>6s} {'Loss':>9s} {'ELBO':>9s} {'Rec':>9s} "
      f"{'KLz':>7s} {'KLt':>7s} {'Div':>6s} {'K':>3s} {'CovPen':>8s} {'CovMin':>7s}")
print('-'*82)

t0 = _time.time()
for ep in range(N_EPOCHS):
    model.train()
    kl_w = min(1.0, ep/KL_ANNEAL)
    loss, d = model.compute_elbo(X, kl_w)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step(); sched.step()
    if ep % 200 == 0 or ep == N_EPOCHS-1:
        lr = opt.param_groups[0]['lr']
        print(f"{ep:>6d} {loss.item():>9.2f} {d['elbo']:>9.1f} {d['rec']:>9.1f} "
              f"{d['kl_z']:>7.2f} {d['kl_t']:>7.2f} {d['div']:>6.3f} "
              f"{d['n_act']:>3.0f} {d['cov_pen']:>8.2f} {d['cov_min']:>7.3f}")
        row = {'ep':ep,'loss':loss.item(),'elbo':d['elbo'],'rec':d['rec'],
               'kl_z':d['kl_z'],'kl_t':d['kl_t'],'div':d['div'],
               'n_act':d['n_act'],'lr':lr,'cov_pen':d['cov_pen'],
               'cov_min':d['cov_min']}
        for k_h in hist: hist[k_h].append(row[k_h])
    if loss.item() < best_loss - 0.01:
        best_loss = loss.item(); best_state = copy.deepcopy(model.state_dict())

train_time = _time.time() - t0
print(f"\n{elapsed()} Training: {train_time:.0f}s ({train_time/60:.1f} min)")
if best_state: model.load_state_dict(best_state)
torch.save({'state':model.state_dict(),'bio_min':bio_min,
            'bio_max':bio_max,'bio_range':bio_range,'hist':hist,
            'inc_bias':INC_BIAS,'inc_scale':INC_SCALE,
            'lambda_cov':LAMBDA_COV,'soft_floor':SOFT_FLOOR},
           os.path.join(OUTPUT_DIR,'continuum_model.pt'))
gc.collect()


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 7 — Training diagnostics
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{elapsed()} SECTION 7: Training diagnostics")
fig, axes = plt.subplots(2, 3, figsize=(18,10))
for ax, key, title, color in [
    (axes[0,0],'loss','Total Loss','b'),
    (axes[0,1],'elbo','ELBO','g'),
    (axes[0,2],'rec','Reconstruction LL','r')]:
    ax.plot(hist['ep'], hist[key], color=color, lw=0.8)
    ax.set_title(title); ax.set_xlabel('Epoch'); ax.grid(alpha=0.3)
axes[1,0].plot(hist['ep'],hist['kl_z'],'purple',lw=0.8,label='KL(z)')
axes[1,0].plot(hist['ep'],hist['kl_t'],'orange',lw=0.8,label='KL(phi)')
axes[1,0].set_title('KL Divergences'); axes[1,0].legend(); axes[1,0].grid(alpha=0.3)
axes[1,1].plot(hist['ep'],hist['div'],'k-',lw=0.8,label='Diversity')
ax_t = axes[1,1].twinx()
ax_t.plot(hist['ep'],hist['cov_pen'],'c-',lw=0.8,alpha=0.7,label='Coverage penalty')
ax_t.set_ylabel('cov_pen', color='c')
axes[1,1].set_title('Trajectory Diversity + Coverage Penalty'); axes[1,1].grid(alpha=0.3)
axes[1,2].plot(hist['ep'],hist['n_act'],'brown',lw=0.8,label='Active subtypes')
ax_t2 = axes[1,2].twinx()
ax_t2.plot(hist['ep'],hist['cov_min'],'m-',lw=0.8,alpha=0.7)
ax_t2.set_ylabel('min knot coverage', color='m'); ax_t2.set_ylim(0,1)
axes[1,2].set_title('Active Subtypes + Min Knot Coverage')
axes[1,2].set_ylim(0, K_FINAL+1); axes[1,2].grid(alpha=0.3)
for ax in axes.flat: ax.set_xlabel('Epoch')
plt.suptitle('CONTINUUM Training Diagnostics (NEW cohort)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR,'training_diagnostics.png'), dpi=150, bbox_inches='tight')
plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 8 — Subject staging
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{elapsed()} SECTION 8: Subject staging")
model.eval()
subtypes, sub_probs, phi, phi_lo, phi_hi, all_qz = model.stage_subjects(X)

avg_qz   = all_qz.mean(0)
active_k = np.where(avg_qz > 0.5/K_FINAL)[0] + 1
n_active = len(active_k)

print(f"\nSubtype summary:")
for k in range(K_FINAL):
    n_k = int((subtypes == k+1).sum())
    st  = 'ACTIVE' if (k+1) in active_k else 'pruned'
    print(f"  S{k+1}: pi={avg_qz[k]:.4f}  n={n_k:>4d}  {st}")
print(f"\nActive subtypes: {n_active}/{K_FINAL}")

results_df = df_analysis.copy()
results_df['continuum_subtype']      = subtypes
results_df['continuum_subtype_prob'] = sub_probs.round(4)
results_df['continuum_phi']          = phi.round(6)
results_df['continuum_phi_lower']    = phi_lo.round(6)
results_df['continuum_phi_upper']    = phi_hi.round(6)
results_df['continuum_phi_ci']       = (phi_hi - phi_lo).round(6)

_act     = sorted([s for s in np.unique(subtypes) if s in active_k])
n_plot   = len(_act)
s_colors = [plt.cm.tab20(i % 20) for i in range(max(n_plot, 20))]

for st in _act:
    sub = results_df[results_df['continuum_subtype'] == st]
    print(f"\n  S{st} (n={len(sub)}): phi={sub['continuum_phi'].mean():.3f} "
          f"[{sub['continuum_phi'].min():.3f}, {sub['continuum_phi'].max():.3f}]"
          f"  Dx={dict(sub['lastclindx'].value_counts())}")

results_df.to_csv(os.path.join(OUTPUT_DIR,'subject_results_full.csv'), index=False)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 9 — Trajectory visualization
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{elapsed()} SECTION 9: Trajectory plots")

nc = min(4, n_plot); nr = max(1,(n_plot+nc-1)//nc)
fig, axes = plt.subplots(nr, nc, figsize=(6*nc, 5*nr), squeeze=False)
for pi, st in enumerate(_act):
    r, c = divmod(pi, nc); ax = axes[r][c]
    phi_p, mu_c, _ = model.traj.gen_trajectory(st-1)
    mu_z = mu_c * bio_range + bio_min
    for j in range(N_BIO):
        col = AMY_REGION_COLORS[j] if j < N_AMY else NFT_REGION_COLORS[j-N_AMY]
        ls  = '-' if j < N_AMY else '--'
        ax.plot(phi_p, mu_z[:,j], color=col, alpha=0.85, lw=1.8, ls=ls,
                label=BIOMARKER_LABELS[j])
    n_st = int((subtypes == st).sum())
    ax.set_title(f'Subtype {st}  (n={n_st}, pi={avg_qz[st-1]:.2f})', fontweight='bold')
    ax.set_xlabel('phi (Disease Stage)'); ax.set_ylabel('Z-score')
    ax.set_xlim(0,1); ax.grid(alpha=0.2)
    if pi == 0: ax.legend(fontsize=6, ncol=2)
for idx in range(n_plot, nr*nc):
    r, c = divmod(idx, nc); axes[r][c].set_visible(False)
plt.suptitle(f'CONTINUUM Trajectories (NEW cohort) — {n_active} active subtypes\n'
             'Solid = Amyloid  |  Dashed = NFT  |  Pure Uniform Prior + Tail Fix',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR,'trajectories_per_subtype.png'), dpi=200, bbox_inches='tight')
plt.close()

pca   = PCA(n_components=2).fit(data_norm)
X_pca = pca.transform(data_norm)
fig, ax = plt.subplots(figsize=(12,9))
for pi, st in enumerate(_act):
    phi_p, mu_c, _ = model.traj.gen_trajectory(st-1)
    mu_pca = pca.transform(mu_c)
    ax.plot(mu_pca[:,0], mu_pca[:,1], color=s_colors[pi], lw=3, alpha=0.9,
            label=f'S{st}', zorder=3)
    ax.annotate('', xy=(mu_pca[-1,0],mu_pca[-1,1]), xytext=(mu_pca[-5,0],mu_pca[-5,1]),
                arrowprops=dict(arrowstyle='->', color=s_colors[pi], lw=2.5))
    mask = subtypes == st
    ax.scatter(X_pca[mask,0], X_pca[mask,1], c=[s_colors[pi]], alpha=0.3, s=25, zorder=2)
ci_mask = (df_analysis['lastclindx'] == 'NORMAL').values
ax.scatter(X_pca[ci_mask,0], X_pca[ci_mask,1], c='white', edgecolors='black',
           s=50, alpha=0.6, label='NORMAL', zorder=4, lw=0.8)
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
ax.set_title('CONTINUUM (NEW cohort): Trajectories in Biomarker Space',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=8); ax.grid(alpha=0.15)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR,'trajectory_landscape_2d.png'), dpi=200, bbox_inches='tight')
plt.close()

fig, axes = plt.subplots(1, n_plot, figsize=(4*n_plot, 8), squeeze=False)
for pi, st in enumerate(_act):
    ax = axes[0,pi]
    phi_p, mu_c, _ = model.traj.gen_trajectory(st-1)
    mu_z = mu_c * bio_range + bio_min
    ev   = np.ones((N_BIO,3))
    for j in range(N_BIO):
        cj = mu_z[:,j]; rj = cj[-1]-cj[0]
        if rj > 0.01:
            for qi, q in enumerate([0.25,0.50,0.75]):
                th = cj[0]+q*rj; ci_idx = np.searchsorted(cj,th)
                ev[j,qi] = phi_p[min(ci_idx, len(phi_p)-1)]
    ax.imshow(ev, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
    ax.set_yticks(range(N_BIO)); ax.set_yticklabels(BIOMARKER_LABELS, fontsize=7)
    ax.set_xticks([0,1,2]); ax.set_xticklabels(['25%','50%','75%'])
    ax.set_title(f'S{st} (n={int((subtypes==st).sum())})', fontweight='bold')
    for j in range(N_BIO):
        for q in range(3):
            ax.text(q,j,f'{ev[j,q]:.2f}', ha='center', va='center', fontsize=6,
                    color='white' if ev[j,q]>0.5 else 'black')
plt.suptitle('Event Ordering (phi at which each region reaches threshold)',
             fontsize=12, fontweight='bold', y=1.04)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR,'event_ordering_heatmap.png'), dpi=200, bbox_inches='tight')
plt.close()
print(f"{elapsed()} Saved: trajectory plots")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 10 — Staging overview (6 panels)
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{elapsed()} SECTION 10: Staging overview")
fig = plt.figure(figsize=(18,12))
gs  = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3)
df_act = results_df[results_df['continuum_subtype'].isin(active_k)]

ax = fig.add_subplot(gs[0,0])
sc   = df_act['continuum_subtype'].value_counts().sort_index()
bars = ax.bar(range(len(sc)), sc.values, color=[s_colors[i] for i in range(len(sc))])
for b, cnt in zip(bars, sc.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5,
            str(cnt), ha='center', fontweight='bold')
ax.set_xticks(range(len(sc))); ax.set_xticklabels([f'S{s}' for s in sc.index])
ax.set_xlabel('Subtype'); ax.set_ylabel('N'); ax.set_title('Subtype Distribution')

ax = fig.add_subplot(gs[0,1])
for i, st in enumerate(_act):
    sub = results_df[results_df['continuum_subtype']==st]
    ax.hist(sub['continuum_phi'], bins=30, alpha=0.5, label=f'S{st}',
            color=s_colors[i], range=(0,1))
ax.set_xlabel('phi (Disease Stage)'); ax.set_ylabel('Count')
ax.set_title('phi Distribution'); ax.legend(fontsize=7)

ax = fig.add_subplot(gs[0,2])
dx_ord = ['NORMAL','MCI','IMPAIRED','DEMENTED']
dxd    = pd.crosstab(df_act['continuum_subtype'], df_act['lastclindx'])
dxd    = dxd.reindex(columns=[d for d in dx_ord if d in dxd.columns], fill_value=0)
dxd.plot(kind='bar', stacked=True, ax=ax, colormap='Set2')
ax.set_xlabel('Subtype'); ax.set_ylabel('Count'); ax.set_title('Diagnosis by Subtype')
ax.legend(title='Dx', fontsize=8); ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

ax = fig.add_subplot(gs[1,0])
pd.crosstab(df_act['continuum_subtype'], df_act['apoe']).plot(
    kind='bar', stacked=True, ax=ax, colormap='tab10')
ax.set_xlabel('Subtype'); ax.set_ylabel('Count'); ax.set_title('APOE Genotype by Subtype')
ax.legend(title='APOE', fontsize=7); ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

ax = fig.add_subplot(gs[1,1])
for i, st in enumerate(_act):
    sub = results_df[results_df['continuum_subtype']==st]
    mmse_valid = sub[['continuum_phi','MMSE']].dropna()
    ax.scatter(mmse_valid['continuum_phi'], mmse_valid['MMSE'],
               alpha=0.4, s=20, color=s_colors[i], label=f'S{st}')
v = results_df[['continuum_phi','MMSE']].dropna()
rho_mmse, p_mmse = spearmanr(v['continuum_phi'], v['MMSE'])
ax.text(0.05, 0.95, f'rho={rho_mmse:.3f}\np={p_mmse:.1e}',
        transform=ax.transAxes, fontsize=10, va='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
ax.set_xlabel('phi (Disease Stage)'); ax.set_ylabel('MMSE (0-30, capped)')
ax.set_title('phi vs MMSE'); ax.legend(fontsize=7)

ax = fig.add_subplot(gs[1,2])
for i, st in enumerate(_act):
    sub = results_df[results_df['continuum_subtype']==st]
    ax.scatter(sub['continuum_phi'], sub['ageatdeath'],
               alpha=0.4, s=20, color=s_colors[i], label=f'S{st}')
ax.set_xlabel('phi (Disease Stage)'); ax.set_ylabel('Age at Death')
ax.set_title('phi vs Age at Death'); ax.legend(fontsize=7)

plt.suptitle(f'CONTINUUM Staging Overview (NEW cohort, n={M})\nUniform subtype prior  |  1SE rule',
             fontsize=14, fontweight='bold')
plt.savefig(os.path.join(OUTPUT_DIR,'staging_overview.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"{elapsed()} Saved: staging_overview.png")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 11 — Uncertainty
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{elapsed()} SECTION 11: Uncertainty")
fig, axes = plt.subplots(1, 2, figsize=(14,5))
si_ord = np.argsort(phi)
for i, idx in enumerate(si_ord):
    ci_col = (_act.index(subtypes[idx]) if subtypes[idx] in _act else 0) % 10
    axes[0].plot([i,i],[phi_lo[idx],phi_hi[idx]], color=s_colors[ci_col], alpha=0.3, lw=0.5)
    axes[0].scatter(i, phi[idx], c=[s_colors[ci_col]], s=5, zorder=3)
axes[0].set_xlabel('Subject (sorted by phi)'); axes[0].set_ylabel('phi (Disease Stage)')
axes[0].set_title('Per-Subject phi with 90% CI')
for dx in ['NORMAL','MCI','DEMENTED']:
    m = results_df['lastclindx'] == dx
    if m.any():
        axes[1].hist(results_df.loc[m,'continuum_phi_ci'].values, bins=20, alpha=0.5, label=dx)
axes[1].set_xlabel('CI Width'); axes[1].set_ylabel('Count')
axes[1].set_title('phi Uncertainty by Diagnosis'); axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR,'phi_uncertainty.png'), dpi=150, bbox_inches='tight')
plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# SECTIONS 12-16 — Independent SNP post-hoc analyses
# ═══════════════════════════════════════════════════════════════════════════
NJ = max(1, min(multiprocessing.cpu_count()-1, len(POLY_SNPS)))
print(f"\n{'='*60}")
print(f"  INDEPENDENT SNP POST-HOC ANALYSES  (Sections 12-16)")
print(f"  SNPs were NOT used in the model — purely independent tests")
print(f"{'='*60}")

print(f"\n{elapsed()} SECTION 12: SNP vs Subtype")
def _snp_sub(snp):
    grps = [results_df.loc[results_df['continuum_subtype']==s, snp].values for s in _act]
    grps = [g for g in grps if len(g) > 0]
    # guard: Kruskal-Wallis needs >=2 groups (K=1 solutions are possible)
    kw_s, kw_p = (stats.kruskal(*grps) if len(grps) >= 2 else (np.nan, np.nan))
    snp_clean = pd.to_numeric(results_df[snp], errors='coerce').round(0).astype('Int64')
    sub_clean = results_df['continuum_subtype'].copy()
    mask = snp_clean.notna()
    try:
        ct = pd.crosstab(snp_clean[mask].reset_index(drop=True),
                         sub_clean[mask].reset_index(drop=True))
        c2, cp = (stats.chi2_contingency(ct)[:2]
                  if ct.shape[0]>1 and ct.shape[1]>1 else (np.nan, np.nan))
    except Exception:
        c2, cp = np.nan, np.nan
    return {'SNP':snp, 'KW_p':kw_p, 'Chi2_p':cp}

snp_sub_df = pd.DataFrame(
    Parallel(n_jobs=NJ, prefer='threads')(delayed(_snp_sub)(s) for s in POLY_SNPS))
_, snp_sub_df['KW_FDR'], _, _ = multipletests(snp_sub_df['KW_p'].fillna(1), method='fdr_bh')
snp_sub_df = snp_sub_df.sort_values('KW_p')
snp_sub_df.to_csv(os.path.join(OUTPUT_DIR,'snp_vs_subtype.csv'), index=False)
print(f"  Nominal p<0.05: {(snp_sub_df['KW_p']<0.05).sum()} | "
      f"FDR q<0.05: {(snp_sub_df['KW_FDR']<0.05).sum()}")

print(f"{elapsed()} SECTION 13: SNP vs phi")
def _snp_phi(snp):
    v = results_df[[snp,'continuum_phi']].dropna()
    rho, p = (spearmanr(v[snp], v['continuum_phi']) if len(v)>10 else (np.nan,np.nan))
    return {'SNP':snp, 'rho':rho, 'p':p}

snp_phi_df = pd.DataFrame(
    Parallel(n_jobs=NJ, prefer='threads')(delayed(_snp_phi)(s) for s in POLY_SNPS))
_, snp_phi_df['p_FDR'], _, _ = multipletests(snp_phi_df['p'].fillna(1), method='fdr_bh')
snp_phi_df = snp_phi_df.sort_values('p')
snp_phi_df.to_csv(os.path.join(OUTPUT_DIR,'snp_vs_phi.csv'), index=False)
print(f"\n{'SNP':>25s} {'rho':>8s} {'p':>10s} {'FDR_q':>10s}")
print('-'*58)
for _, r in snp_phi_df.iterrows():
    sig = ' *' if r['p']<0.05 else ''
    print(f"{r['SNP']:>25s} {r['rho']:+8.3f} {r['p']:10.4f} {r['p_FDR']:10.4f}{sig}")

print(f"\n{elapsed()} SECTION 14: SNP heatmap")
hm = pd.DataFrame(index=POLY_SNPS)
om = results_df[POLY_SNPS].mean()
for st in _act:
    hm[f'S{st}'] = results_df[results_df['continuum_subtype']==st][POLY_SNPS].mean()
hm['Overall'] = om
hm_norm = hm.drop(columns='Overall').subtract(hm['Overall'], axis=0)
fig, axes = plt.subplots(1, 2, figsize=(20,12))
sns.heatmap(hm, annot=True, fmt='.2f', cmap='YlOrRd', ax=axes[0],
            cbar_kws={'label':'Mean dosage'})
axes[0].set_title('Mean Risk Allele Dosage by Subtype\n'
                  '[Independent post-hoc — SNPs not in model]')
axes[0].set_ylabel('')
sns.heatmap(hm_norm, annot=True, fmt='+.3f', cmap='RdBu_r', center=0, ax=axes[1],
            cbar_kws={'label':'Deviation from overall'})
axes[1].set_title('Subtype Enrichment vs Overall Mean\n'
                  '[Independent post-hoc — SNPs not in model]')
axes[1].set_ylabel('')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR,'snp_subtype_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()

print(f"{elapsed()} SECTION 15: Polarization analysis")
def _pol(fr, oc):
    t = fr + oc; return np.where(t>0, (fr-oc)/t, 0.0)

results_df['amy_pol'] = _pol(results_df['front_amydens'].values,
                              results_df['occ_amydens'].values)
results_df['nft_pol'] = _pol(results_df['front_nftdens'].values,
                              results_df['occ_nftdens'].values)

def _pt(snp, col):
    v = results_df[[snp,col]].dropna()
    rho, p = (spearmanr(v[snp], v[col]) if len(v)>10 else (np.nan,np.nan))
    return {'SNP':snp, 'rho':rho, 'p':p}

pol_amy = (pd.DataFrame(Parallel(n_jobs=NJ, prefer='threads')(
               delayed(_pt)(s,'amy_pol') for s in POLY_SNPS))
           .rename(columns={'rho':'rho_amy','p':'p_amy'}))
pol_nft = (pd.DataFrame(Parallel(n_jobs=NJ, prefer='threads')(
               delayed(_pt)(s,'nft_pol') for s in POLY_SNPS))
           .rename(columns={'rho':'rho_nft','p':'p_nft'}))
pol_merged = pol_amy.merge(pol_nft, on='SNP')
pol_merged['avg_abs_rho'] = (pol_merged['rho_amy'].abs()+pol_merged['rho_nft'].abs())/2
pol_merged = pol_merged.sort_values('avg_abs_rho', ascending=True)
snp_order  = pol_merged['SNP'].tolist()
pol_amy_ord = pol_amy.set_index('SNP').loc[snp_order].reset_index()
pol_nft_ord = pol_nft.set_index('SNP').loc[snp_order].reset_index()

fig, axes = plt.subplots(2, 2, figsize=(16,12))
for ax, pc, xl, t in [
    (axes[0,0],'amy_pol','Amyloid Pol  (-1=Occ-heavy, +1=Front-heavy)',
     'Amyloid Polarization: Frontal vs Occipital'),
    (axes[0,1],'nft_pol','NFT Pol  (-1=Occ-heavy, +1=Front-heavy)',
     'NFT Polarization: Frontal vs Occipital')]:
    for i, st in enumerate(_act):
        sub = results_df[results_df['continuum_subtype']==st]
        ax.hist(sub[pc], bins=30, alpha=0.5, label=f'S{st} (n={len(sub)})',
                color=s_colors[i])
    ax.axvline(0, color='black', ls='--', alpha=0.5)
    ax.set_xlabel(xl); ax.set_ylabel('Count'); ax.set_title(t); ax.legend(fontsize=7)
for ax, df_ord, rc, pc, sc_col, t in [
    (axes[1,0], pol_amy_ord,'rho_amy','p_amy','#e74c3c',
     'SNP vs Amyloid Polarization\n[Independent post-hoc]'),
    (axes[1,1], pol_nft_ord,'rho_nft','p_nft','#3498db',
     'SNP vs NFT Polarization\n[Independent post-hoc]')]:
    bar_colors = [sc_col if p<0.05 else '#95a5a6' for p in df_ord[pc]]
    ax.barh(range(len(df_ord)), df_ord[rc], color=bar_colors)
    ax.set_yticks(range(len(df_ord))); ax.set_yticklabels(df_ord['SNP'], fontsize=7)
    ax.set_xlabel('Spearman rho'); ax.set_title(t+'\n(coloured = p<0.05)')
    ax.axvline(0, color='black', lw=0.5)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR,'polarization_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()

print(f"{elapsed()} SECTION 16: APOE analysis")
results_df['e4_dosage'] = pd.to_numeric(results_df['rs429358_C'], errors='coerce')
fig, axes = plt.subplots(1, 2, figsize=(14,5))
g_e4 = [results_df.loc[results_df['e4_dosage']==g,'continuum_phi'].values
         for g in [0,1,2]]
vg   = [g for g in g_e4 if len(g)>0]
vl   = ['0 copies\n(no e4)','1 copy\n(het)','2 copies\n(hom)'][:len(vg)]
bp   = axes[0].boxplot(vg, labels=vl, patch_artist=True)
for p, col in zip(bp['boxes'], ['#27ae60','#f39c12','#e74c3c'][:len(vg)]):
    p.set_facecolor(col); p.set_alpha(0.6)
axes[0].set_ylabel('phi (Disease Stage)')
axes[0].set_title('Disease Stage by APOE e4 Dosage')
e4r  = results_df.groupby('continuum_subtype')['e4_carrier'].mean()*100
e4ra = e4r[e4r.index.isin(active_k)]
axes[1].bar(range(len(e4ra)), e4ra.values,
            color=[s_colors[i] for i in range(len(e4ra))])
axes[1].axhline(results_df['e4_carrier'].mean()*100, color='gray',
                ls='--', alpha=0.7, label='Overall')
axes[1].set_xticks(range(len(e4ra)))
axes[1].set_xticklabels([f'S{s}' for s in e4ra.index])
axes[1].set_ylabel('% APOE e4 Carriers')
axes[1].set_title('APOE e4 Rate by Subtype')
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR,'apoe_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()
if len(vg) >= 2:
    kw_s, kw_p = stats.kruskal(*vg)
    print(f"  APOE e4 dosage vs phi: H={kw_s:.2f}  p={kw_p:.4f}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 17 — Novel trajectory analyses
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{elapsed()} SECTION 17: Novel analyses")
all_traj = {}
for st in _act:
    phi_p, mc, _ = model.traj.gen_trajectory(st-1)
    all_traj[st]  = mc * bio_range + bio_min

if len(_act) >= 2:
    fig, ax = plt.subplots(figsize=(10,6))
    pairs = []
    for i, s1 in enumerate(_act):
        for s2 in _act[i+1:]:
            d = np.sqrt(((all_traj[s1]-all_traj[s2])**2).sum(1))
            ax.plot(phi_p, d, alpha=0.3, lw=1); pairs.append(d)
    ax.plot(phi_p, np.mean(pairs,0), 'k-', lw=3, label='Mean divergence')
    ax.set_xlabel('phi'); ax.set_ylabel('Euclidean Distance')
    ax.set_title('Subtype Trajectory Divergence')
    ax.grid(alpha=0.2); ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR,'trajectory_divergence.png'),
                dpi=150, bbox_inches='tight')
    plt.close()

nc_vel = min(4,n_plot); nr_vel = max(1,(n_plot+nc_vel-1)//nc_vel)
fig, axes = plt.subplots(nr_vel, nc_vel, figsize=(5*nc_vel,5*nr_vel), squeeze=False)
for pi, st in enumerate(_act):
    r, c = divmod(pi, nc_vel); ax = axes[r][c]
    phi_p, mc, _ = model.traj.gen_trajectory(st-1)
    mz  = mc * bio_range + bio_min
    vel = np.gradient(mz, phi_p, axis=0)
    im  = ax.imshow(vel.T, aspect='auto', cmap='hot',
                    extent=[0,1,N_BIO-0.5,-0.5], interpolation='bilinear')
    ax.set_yticks(range(N_BIO)); ax.set_yticklabels(BIOMARKER_LABELS, fontsize=6)
    ax.set_xlabel('phi'); ax.set_title(f'S{st} velocity')
    plt.colorbar(im, ax=ax, label='dz/dphi', shrink=0.8)
for idx in range(n_plot, nr_vel*nc_vel):
    r, c = divmod(idx, nc_vel); axes[r][c].set_visible(False)
plt.suptitle('Biomarker Velocity Maps', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR,'biomarker_velocity.png'), dpi=150, bbox_inches='tight')
plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 18 — 1SE Rule documentation figure
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{elapsed()} SECTION 18: 1SE rule documentation figure")
fig, ax = plt.subplots(figsize=(12, 6))
x_pos = np.array(K_RANGE)
ax.errorbar(x_pos, mean_ll, yerr=se_ll, fmt='o-', color='royalblue',
            lw=2, ms=8, capsize=5, capthick=1.5, elinewidth=1.5,
            label='Mean test-LL +/- 1 SE')
ax.fill_between(x_pos, mean_ll - se_ll, mean_ll + se_ll,
                alpha=0.15, color='royalblue', label='+/- 1 SE band')
ax.axhline(threshold, color='darkorange', ls='--', lw=2,
           label=f'1SE threshold = {threshold:.3f}')
ax.fill_between(x_pos, threshold, mean_ll,
                where=(mean_ll >= threshold), alpha=0.08, color='green',
                label='Eligible K (above threshold)')
ax.scatter([opt_k_min], [mean_ll[opt_k_min-1]], color='green', s=250, zorder=6,
           marker='D', edgecolors='black', lw=1.5, label=f'Min-CVIC K={opt_k_min}')
ax.scatter([opt_k_1se], [mean_ll[opt_k_1se-1]], color='red', s=300, zorder=7,
           marker='*', edgecolors='black', lw=1.0,
           label=f'1SE Rule K={opt_k_1se}  <- SELECTED')
ax.set_xlabel('Number of Subtypes (K)', fontsize=12)
ax.set_ylabel('Mean Test Log-Likelihood', fontsize=12)
ax.set_title('K Selection via the 1-Standard-Error Rule\n'
             'Chen & Yang (Stats, 2021) — Select simplest K within 1 SE of best',
             fontsize=12, fontweight='bold')
ax.set_xticks(K_RANGE); ax.legend(fontsize=9, loc='lower right'); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR,'k_selection_1se_detail.png'),
            dpi=200, bbox_inches='tight')
plt.close()
print(f"{elapsed()} Saved: k_selection_1se_detail.png")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 19 — Interim export
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{elapsed()} SECTION 19: Interim export")
pol_amy.merge(pol_nft, on='SNP', how='outer').to_csv(
    os.path.join(OUTPUT_DIR,'snp_vs_polarization.csv'), index=False)
results_df.to_csv(os.path.join(OUTPUT_DIR,'subject_results_full.csv'), index=False)
with open(os.path.join(OUTPUT_DIR,'training_history.json'),'w') as f:
    json.dump(hist, f, indent=2)

phi_mmse  = results_df[['continuum_phi','MMSE']].dropna()
rho_final = spearmanr(phi_mmse['continuum_phi'], phi_mmse['MMSE'])[0]
print(f"  phi-MMSE rho = {rho_final:.3f}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTIONS 20-23 — Trajectory shape visualizations
# ═══════════════════════════════════════════════════════════════════════════
N_TRAJ_PTS = 300

def get_normalised_trajectory(subtype_id, n_pts=N_TRAJ_PTS):
    phi_pts, mu_norm, _ = model.traj.gen_trajectory(subtype_id-1, n_pts=n_pts)
    mu_z    = mu_norm * bio_range + bio_min
    amy_z   = mu_z[:, :N_AMY]; nft_z = mu_z[:, N_AMY:]
    amy_rng = max((amy_z[-1]-amy_z[0]).max(), 1e-6)
    nft_rng = max((nft_z[-1]-nft_z[0]).max(), 1e-6)
    amy_norm_out = np.clip((amy_z-amy_z[0])/amy_rng, 0, 1)
    nft_norm_out = np.clip((nft_z-nft_z[0])/nft_rng, 0, 1)
    return phi_pts, amy_norm_out, nft_norm_out, amy_z, nft_z

print(f"\n{elapsed()} SECTION 20: Trajectory curves (distinct region colours)")
n_st  = len(_act)
fig, axes = plt.subplots(n_st, 2, figsize=(16, 4.5*n_st), squeeze=False)
fig.patch.set_facecolor('white')
for si, st in enumerate(_act):
    phi_pts, _, _, amy_z, nft_z = get_normalised_trajectory(st)
    n_sub = int((subtypes==st).sum())
    for ri,(lbl,col) in enumerate(zip(AMY_REGION_LABELS, AMY_REGION_COLORS)):
        axes[si,0].plot(phi_pts, amy_z[:,ri], color=col, lw=2.5, label=lbl, alpha=0.90)
    axes[si,0].set_xlabel('phi (Disease Progression Score)', fontsize=9)
    axes[si,0].set_ylabel('Amyloid Density (z-score)', fontsize=9)
    axes[si,0].set_title(f'Subtype {st}  (n={n_sub})  —  Amyloid Plaques',
                          fontweight='bold', color='#1565C0')
    axes[si,0].set_xlim(0,1); axes[si,0].legend(fontsize=8, loc='upper left')
    axes[si,0].grid(alpha=0.2)
    axes[si,0].axhline(0, color='black', lw=0.7, ls='--', alpha=0.4)
    for ri,(lbl,col) in enumerate(zip(NFT_REGION_LABELS, NFT_REGION_COLORS)):
        axes[si,1].plot(phi_pts, nft_z[:,ri], color=col, lw=2.5, label=lbl, alpha=0.90)
    axes[si,1].set_xlabel('phi (Disease Progression Score)', fontsize=9)
    axes[si,1].set_ylabel('NFT Density (z-score)', fontsize=9)
    axes[si,1].set_title(f'Subtype {st}  (n={n_sub})  —  NFT Tangles',
                          fontweight='bold', color='#B71C1C')
    axes[si,1].set_xlim(0,1); axes[si,1].legend(fontsize=8, loc='upper left')
    axes[si,1].grid(alpha=0.2)
    axes[si,1].axhline(0, color='black', lw=0.7, ls='--', alpha=0.4)
fig.suptitle('Biomarker Trajectories: Amyloid vs NFT',
             fontsize=12, fontweight='bold', y=1.005)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR,'trajectory_curves_amyloid_vs_nft.png'),
            dpi=170, bbox_inches='tight')
plt.close()

print(f"{elapsed()} SECTION 21: Amyloid vs NFT ordering")
nc = min(n_st,3); nr = (n_st+nc-1)//nc
fig, axes = plt.subplots(nr, nc, figsize=(6.5*nc, 5.5*nr), squeeze=False)
fig.patch.set_facecolor('white')
for si, st in enumerate(_act):
    r, c = divmod(si, nc); ax = axes[r][c]
    phi_pts, amy_norm, nft_norm, _, _ = get_normalised_trajectory(st)
    n_sub = int((subtypes==st).sum())
    mean_amy = amy_norm.mean(axis=1); mean_nft = nft_norm.mean(axis=1)
    ax.fill_between(phi_pts, mean_amy, mean_nft, where=(mean_amy>=mean_nft),
                    facecolor='#BBDEFB', alpha=0.55, label='Amyloid leads NFT')
    ax.fill_between(phi_pts, mean_amy, mean_nft, where=(mean_nft>mean_amy),
                    facecolor='#FFCDD2', alpha=0.55, label='NFT leads Amyloid')
    ax.plot(phi_pts, mean_amy, color='#1565C0', lw=2.8, label='Mean Amyloid', zorder=3)
    ax.plot(phi_pts, mean_nft, color='#B71C1C', lw=2.8, ls='--', label='Mean NFT', zorder=3)
    diff = mean_amy-mean_nft
    sc   = np.where(np.diff(np.sign(diff)))[0]
    if len(sc) > 0:
        cx = float(phi_pts[sc[0]])
        ax.axvline(cx, color='purple', lw=1.5, ls=':', alpha=0.8)
        ax.text(cx+0.015, 0.92, f'Cross-over\nphi~{cx:.2f}', fontsize=7.5,
                color='purple', transform=ax.get_xaxis_transform(), va='top')
    ax.set_xlabel('phi'); ax.set_ylabel('Mean Relative Burden')
    ax.set_title(f'Subtype {st}  (n={n_sub})\nAmyloid vs NFT Race', fontweight='bold')
    ax.set_xlim(0,1); ax.set_ylim(-0.02,1.05)
    ax.legend(fontsize=8, loc='upper left'); ax.grid(alpha=0.18)
for idx in range(n_st, nr*nc):
    r, c = divmod(idx, nc); axes[r][c].set_visible(False)
fig.suptitle('Amyloid vs NFT Accumulation\nBlue = amyloid-first | Red = NFT-first',
             fontsize=12, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR,'amyloid_vs_nft_ordering.png'),
            dpi=170, bbox_inches='tight')
plt.close()

print(f"{elapsed()} SECTION 22: NFT onset + Braak alignment")
fig, axes = plt.subplots(n_st, 2, figsize=(16, 4.0*n_st), squeeze=False)
fig.patch.set_facecolor('white')
medial_set  = {'Amygdala','Hippocampal','Entorhinal','Subiculum'}
thresh_cols = ['#FFC107','#FF7043','#B71C1C']
for si, st in enumerate(_act):
    phi_pts, _, nft_norm, _, _ = get_normalised_trajectory(st)
    n_sub = int((subtypes==st).sum())
    onset = np.ones((N_NFT,3))
    for ri in range(N_NFT):
        curve = nft_norm[:,ri]
        for qi, q in enumerate([0.25,0.50,0.75]):
            cross = np.where(curve>=q)[0]
            if len(cross)>0: onset[ri,qi] = float(phi_pts[cross[0]])
    sort_idx      = np.argsort(onset[:,1])
    sorted_labels = [NFT_REGION_LABELS[i] for i in sort_idx]
    sorted_onset  = onset[sort_idx,:]
    y_pos = np.arange(N_NFT); bar_h = 0.25
    for qi,(q,col) in enumerate(zip([0.25,0.50,0.75], thresh_cols)):
        axes[si,0].barh(y_pos+qi*bar_h-bar_h, sorted_onset[:,qi], height=bar_h,
                        color=col, alpha=0.80, label=f'{int(q*100)}% threshold', zorder=2)
    for xv in [0.25, 0.50, 0.75]:
        axes[si,0].axvline(xv, color='grey', lw=0.9, ls='--', alpha=0.55)
    axes[si,0].set_yticks(y_pos)
    axes[si,0].set_yticklabels(sorted_labels, fontsize=9)
    axes[si,0].set_xlabel('phi at threshold (left = earlier onset)', fontsize=8.5)
    axes[si,0].set_title(f'S{st} (n={n_sub}) — NFT Onset Order',
                          fontweight='bold', color='#B71C1C')
    axes[si,0].set_xlim(0,1.05)
    axes[si,0].legend(fontsize=8); axes[si,0].grid(alpha=0.18, axis='x')
    for yi, rname in enumerate(sorted_labels):
        lc = '#E53935' if rname in medial_set else '#1E88E5'
        axes[si,0].get_yticklabels()[yi].set_color(lc)
        axes[si,0].get_yticklabels()[yi].set_fontweight('bold')
    braak_ranks = [BRAAK_RANK.get(r,9) for r in NFT_REGION_LABELS]
    onset_50    = onset[:,1]
    for ri in range(N_NFT):
        rname = NFT_REGION_LABELS[ri]
        mc_   = '#E53935' if rname in medial_set else '#1E88E5'
        axes[si,1].scatter(braak_ranks[ri], onset_50[ri], s=150, color=mc_, zorder=3,
                           edgecolors='white', lw=1.5)
        axes[si,1].text(braak_ranks[ri]+0.10, onset_50[ri], rname,
                        fontsize=7.5, va='center', color='#333')
    axes[si,1].plot([1,8],[0.05,0.95],'k--', alpha=0.35, lw=1.5,
                    label='Perfect Braak alignment')
    rho_b, p_val = spearmanr(braak_ranks, onset_50)
    interpret    = 'Follows Braak (typical AD)' if rho_b>0.6 else 'Deviates from Braak — atypical'
    axes[si,1].text(0.04, 0.93,
                    f'rho = {rho_b:+.3f}   p = {p_val:.3f}\n{interpret}',
                    transform=axes[si,1].transAxes, fontsize=8.5, va='top',
                    bbox=dict(boxstyle='round', facecolor='lightyellow',
                              edgecolor='#ccc', alpha=0.85))
    axes[si,1].set_xlabel('Braak Stage Rank (1=Entorhinal -> 8=Occipital)', fontsize=8.5)
    axes[si,1].set_ylabel('Model phi at 50% NFT Onset', fontsize=8.5)
    axes[si,1].set_title(f'S{st} — Braak Staging Alignment', fontweight='bold')
    axes[si,1].set_xlim(0.5,9.5); axes[si,1].set_ylim(-0.05,1.10)
    axes[si,1].set_xticks(range(1,9))
    axes[si,1].set_xticklabels(
        ['Entorhinal','Hippocampal','Subiculum','Amygdala',
         'Temporal','Frontal','Parietal','Occipital'],
        fontsize=6.5, rotation=30, ha='right')
    axes[si,1].grid(alpha=0.18)
    axes[si,1].legend(handles=[
        Line2D([0],[0],marker='o',color='w',markerfacecolor='#E53935',
               markersize=9, label='Medial/Limbic'),
        Line2D([0],[0],marker='o',color='w',markerfacecolor='#1E88E5',
               markersize=9, label='Neocortex')],
        fontsize=8, loc='lower right')
fig.suptitle('NFT Onset Timing and Braak Staging Alignment\n'
             'Red = medial/limbic | Blue = neocortex',
             fontsize=12, fontweight='bold', y=1.005)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR,'nft_onset_braak_alignment.png'),
            dpi=170, bbox_inches='tight')
plt.close()

print(f"{elapsed()} SECTION 23: Schematic pathology stage figure")
AMYLOID_REGIONS_SC = [
    ('Frontal',0.28,0.80,0.30,0.17,'rect',0),
    ('Parietal',0.62,0.80,0.26,0.15,'rect',2),
    ('Temporal',0.18,0.48,0.24,0.18,'rect',1),
    ('Occipital',0.76,0.52,0.20,0.18,'rect',3),
    ('Hippocampal',0.46,0.37,0.18,0.10,'ellipse',4),
    ('Subiculum',0.50,0.25,0.14,0.08,'ellipse',5)]
NFT_REGIONS_SC = [
    ('Frontal',0.28,0.80,0.30,0.17,'rect',0),
    ('Parietal',0.62,0.80,0.26,0.15,'rect',2),
    ('Temporal',0.18,0.48,0.24,0.18,'rect',1),
    ('Occipital',0.76,0.52,0.20,0.18,'rect',3),
    ('Amygdala',0.30,0.40,0.14,0.10,'ellipse',4),
    ('Hippocampal',0.46,0.37,0.16,0.09,'ellipse',5),
    ('Entorhinal',0.30,0.27,0.15,0.08,'ellipse',6),
    ('Subiculum',0.50,0.25,0.14,0.08,'ellipse',7)]

def _draw_brain(ax, region_layout, burden_values, cmap, title):
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_aspect('equal'); ax.axis('off')
    ax.add_patch(Ellipse((0.50,0.54),0.86,0.74,
                          facecolor='#f0ede8', edgecolor='#444', lw=2.0, zorder=0))
    ax.add_patch(Ellipse((0.68,0.16),0.22,0.14,
                          facecolor='#e8e4df', edgecolor='#777', lw=1.0, zorder=0, alpha=0.6))
    for (name,x_,y_,w_,h_,shape,data_idx) in region_layout:
        level = float(np.clip(burden_values[data_idx],0,1))
        fc    = cmap(Normalize(0,1)(level))
        patch = (FancyBboxPatch((x_-w_/2,y_-h_/2),w_,h_,boxstyle='round,pad=0.015',
                                facecolor=fc, edgecolor='#333', lw=1.5, zorder=2, alpha=0.93)
                 if shape=='rect' else
                 Ellipse((x_,y_),w_,h_, facecolor=fc, edgecolor='#333', lw=1.5, zorder=2, alpha=0.93))
        ax.add_patch(patch)
        tc = 'white' if level>0.50 else '#1a1a1a'
        ax.text(x_,y_+0.010, name, ha='center',va='center',
                fontsize=6.5, fontweight='bold', color=tc, zorder=3)
        ax.text(x_,y_-0.020, f'{level*100:.0f}%', ha='center',va='center',
                fontsize=5.5, color='white' if level>0.65 else '#444', zorder=3)
    ax.set_title(title, fontsize=8, fontweight='bold', color='#222', pad=4)

phi_stages   = (0.0, 0.20, 0.40, 0.60, 1.0)
amy_cmap_sc  = plt.get_cmap('Blues'); nft_cmap_sc = plt.get_cmap('YlOrRd')
fig = plt.figure(figsize=(5.0*len(phi_stages), 4.0*n_st), facecolor='white')
outer = gridspec.GridSpec(n_st, len(phi_stages), hspace=0.18, wspace=0.10,
                          left=0.03, right=0.97, top=0.93, bottom=0.03)
for si, st in enumerate(_act):
    phi_pts, amy_norm, nft_norm, _, _ = get_normalised_trajectory(st)
    n_sub = int((subtypes==st).sum())
    for ti, phi_val in enumerate(phi_stages):
        idx   = int(np.argmin(np.abs(phi_pts-phi_val)))
        inner = gridspec.GridSpecFromSubplotSpec(1,2,subplot_spec=outer[si,ti],wspace=0.04)
        ax_a  = fig.add_subplot(inner[0,0]); ax_n = fig.add_subplot(inner[0,1])
        _draw_brain(ax_a, AMYLOID_REGIONS_SC, amy_norm[idx], amy_cmap_sc, 'Amyloid')
        _draw_brain(ax_n, NFT_REGIONS_SC,     nft_norm[idx], nft_cmap_sc, 'NFT')
        if si==0:
            ax_a.set_title(f'phi = {phi_val:.2f}',
                           fontsize=10, fontweight='bold', color='#333', pad=8)
        if ti==0:
            ax_a.text(-0.12, 0.50, f'S{st}\n(n={n_sub})',
                      transform=ax_a.transAxes, ha='right', va='center',
                      fontsize=8, fontweight='bold', color='#222')
fig.suptitle('Pathology Spread by Subtype and Disease Stage\n'
             'Blue = Amyloid | Red/Orange = NFT | Intensity = relative burden',
             fontsize=11, fontweight='bold', y=0.97)
plt.savefig(os.path.join(OUTPUT_DIR,'pathology_stages_all_subtypes.png'),
            dpi=160, bbox_inches='tight')
plt.close()
print(f"{elapsed()} Saved: all trajectory shape figures")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 24 — Post-hoc statistical tests
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print(f"  SECTION 24 — Post-hoc Statistical Tests")
print(f"{'='*70}")
stats_dir = os.path.join(OUTPUT_DIR, 'post_hoc_stats')
os.makedirs(stats_dir, exist_ok=True)

print(f"\n{elapsed()} 24A: SNP enrichment tests per subtype")

def _bootstrap_diff(x_in, x_ref, n_boot=N_BOOT):
    x_in  = x_in[np.isfinite(x_in)];  x_ref = x_ref[np.isfinite(x_ref)]
    if len(x_in)<3 or len(x_ref)<3:   return np.nan, np.nan
    diffs = np.array([
        rng.choice(x_in,  len(x_in),  replace=True).mean() -
        rng.choice(x_ref, len(x_ref), replace=True).mean()
        for _ in range(n_boot)])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)

enr_rows = []
for st in _act:
    in_s   = (results_df['continuum_subtype'] == st).values
    n_s    = int(in_s.sum()); n_rest = int((~in_s).sum())
    for snp in POLY_SNPS:
        x_all  = pd.to_numeric(results_df[snp], errors='coerce').values
        x_s    = x_all[in_s];   x_s    = x_s[np.isfinite(x_s)]
        x_rest = x_all[~in_s];  x_rest = x_rest[np.isfinite(x_rest)]
        x_valid = x_all[np.isfinite(x_all)]
        sub_mean     = float(np.mean(x_s))     if len(x_s)>0    else np.nan
        overall_mean = float(np.mean(x_valid)) if len(x_valid)>0 else np.nan
        enrichment   = sub_mean - overall_mean
        if len(x_s)>=3 and len(x_rest)>=3 and np.nanstd(x_all)>0:
            try:    mw_u, mw_p = stats.mannwhitneyu(x_s, x_rest, alternative='two-sided')
            except: mw_u, mw_p = np.nan, np.nan
        else:       mw_u, mw_p = np.nan, np.nan
        try:
            d_s    = pd.Series(x_s.round(0).astype(int).astype(str)).reset_index(drop=True)
            d_rest = pd.Series(x_rest.round(0).astype(int).astype(str)).reset_index(drop=True)
            grp    = pd.Series(['in']*len(d_s)+['rest']*len(d_rest)).reset_index(drop=True)
            dose   = pd.concat([d_s, d_rest], ignore_index=True)
            ct = pd.crosstab(grp, dose)
            if ct.shape == (2,2):
                _, dist_p = stats.fisher_exact(ct.values); dist_test = 'Fisher_exact'
            elif ct.shape[0]>=2 and ct.shape[1]>=2:
                _, dist_p, _, _ = stats.chi2_contingency(ct.values); dist_test = 'Chi_square'
            else:
                dist_p = np.nan; dist_test = 'not_tested'
        except Exception:
            dist_p = np.nan; dist_test = 'error'
        ci_lo, ci_hi = _bootstrap_diff(x_s, x_rest)
        if   enrichment >=  SNP_ENR_POS: direction = 'enriched'
        elif enrichment <= -SNP_ENR_POS: direction = 'depleted'
        else:                            direction = 'neutral'
        enr_rows.append({
            'subtype': f'S{st}', 'SNP': snp,
            'n_subtype': n_s, 'n_rest': n_rest,
            'subtype_mean_dosage':  round(sub_mean, 4),
            'overall_mean_dosage':  round(overall_mean, 4),
            'enrichment_vs_overall':round(enrichment, 4),
            'bootstrap_CI95_low':   round(ci_lo, 4) if np.isfinite(ci_lo) else np.nan,
            'bootstrap_CI95_high':  round(ci_hi, 4) if np.isfinite(ci_hi) else np.nan,
            'direction': direction,
            'mannwhitney_U': mw_u, 'mannwhitney_p': mw_p,
            'genotype_dist_test': dist_test, 'genotype_dist_p': dist_p})

enr_df = pd.DataFrame(enr_rows)
_, enr_df['mannwhitney_FDR'], _, _ = multipletests(
    enr_df['mannwhitney_p'].fillna(1), method='fdr_bh')
_, enr_df['genotype_FDR'], _, _ = multipletests(
    enr_df['genotype_dist_p'].fillna(1), method='fdr_bh')
enr_df['sig_mannwhitney']   = enr_df['mannwhitney_FDR'] < 0.05
enr_df['sig_genotype_dist'] = enr_df['genotype_FDR']    < 0.05
enr_df.sort_values(['subtype','enrichment_vs_overall'],
                   ascending=[True,False]).to_csv(
    os.path.join(stats_dir,'snp_enrichment_all_pairs.csv'), index=False)
enr_thresh = enr_df[enr_df['enrichment_vs_overall'].abs() >= SNP_ENR_POS].copy()
enr_thresh.sort_values(['subtype','enrichment_vs_overall'],
                       ascending=[True,False]).to_csv(
    os.path.join(stats_dir,'snp_enrichment_thresholded.csv'), index=False)

def _fmt_snp(row):
    sig = '*' if row['sig_mannwhitney'] else ''
    return (f"{row['SNP']} ({row['enrichment_vs_overall']:+.3f}, "
            f"[{row['bootstrap_CI95_low']:+.3f},{row['bootstrap_CI95_high']:+.3f}], "
            f"q={row['mannwhitney_FDR']:.3f}){sig}")

slide_enr = []
for st in _act:
    sub = enr_df[enr_df['subtype']==f'S{st}'].copy()
    pos = sub[sub['enrichment_vs_overall']>=SNP_ENR_POS].sort_values(
        'enrichment_vs_overall', ascending=False)
    neg = sub[sub['enrichment_vs_overall']<=-SNP_ENR_POS].sort_values(
        'enrichment_vs_overall')
    slide_enr.append({
        'Subtype': f'S{st}',
        'Enriched_SNPs': ';'.join([_fmt_snp(r) for _,r in pos.iterrows()]) or 'none',
        'Depleted_SNPs': ';'.join([_fmt_snp(r) for _,r in neg.iterrows()]) or 'none'})
pd.DataFrame(slide_enr).to_csv(
    os.path.join(stats_dir,'snp_enrichment_slide_table.csv'), index=False)
print(f"  Pairs with FDR q<0.05 (Mann-Whitney): {enr_df['sig_mannwhitney'].sum()}")
print(f"  Pairs with FDR q<0.05 (genotype dist): {enr_df['sig_genotype_dist'].sum()}")

print(f"\n{elapsed()} 24B: Logistic regression — Age / Sex / APOE-e4 vs subtype")

def _logistic_one(y, x_vals, x_name, adjust_df=None):
    d = pd.DataFrame({'y': y.astype(float),
                      'x': pd.to_numeric(x_vals, errors='coerce')})
    if adjust_df is not None:
        for col in adjust_df.columns:
            d[col] = pd.to_numeric(adjust_df[col], errors='coerce')
    d = d.dropna()
    if len(d)<20 or d['y'].nunique()<2 or d['x'].nunique()<2:
        return dict(n=len(d), OR=np.nan, CI_lo=np.nan, CI_hi=np.nan,
                    p=np.nan, note='insufficient data')
    sd = d['x'].std()
    if sd < 1e-6:
        return dict(n=len(d), OR=np.nan, CI_lo=np.nan, CI_hi=np.nan,
                    p=np.nan, note='zero variance')
    d['x_z'] = (d['x'] - d['x'].mean()) / sd
    features  = ['x_z']
    if adjust_df is not None:
        for col in adjust_df.columns:
            if col in d.columns and col != x_name and d[col].nunique()>1:
                col_sd = d[col].std()
                if col_sd > 1e-6:
                    d[col+'_z'] = (d[col]-d[col].mean())/col_sd
                    features.append(col+'_z')
                else:
                    features.append(col)
    try:
        from statsmodels.api import Logit, add_constant
        X_sm = add_constant(d[features], has_constant='add')
        fit  = Logit(d['y'], X_sm).fit(disp=False, maxiter=200)
        beta = float(fit.params['x_z']); p = float(fit.pvalues['x_z'])
        ci   = fit.conf_int().loc['x_z'].values
        note = 'adjusted' if len(features)>1 else 'unadjusted'
        return dict(n=len(d), OR=round(float(np.exp(beta)),3),
                    CI_lo=round(float(np.exp(ci[0])),3),
                    CI_hi=round(float(np.exp(ci[1])),3), p=p, note=note)
    except Exception as e:
        return dict(n=len(d), OR=np.nan, CI_lo=np.nan, CI_hi=np.nan,
                    p=np.nan, note=f'failed: {str(e)[:80]}')

log_predictors = {
    'Age_at_death':    results_df['ageatdeath'].values,
    'Sex_Female':      results_df['sex_bin'].values,
    'APOE_e4_carrier': results_df['e4_carrier'].values,
    'APOE_e4_dosage':  results_df['e4_dosage'].values}
adj_base = pd.DataFrame({
    'age': results_df['ageatdeath'].values,
    'sex': results_df['sex_bin'].values,
    'e4':  results_df['e4_carrier'].values})

log_rows = []
for st in _act:
    y = (results_df['continuum_subtype']==st).astype(int).values
    for pred_name, pred_vals in log_predictors.items():
        adj_cols = [c for c in adj_base.columns
                    if not any(kw in pred_name.lower() for kw in [c])]
        adj_df   = adj_base[adj_cols] if adj_cols else None
        res      = _logistic_one(y, pred_vals, pred_name, adj_df)
        log_rows.append({'subtype': f'S{st}', 'predictor': pred_name,
                         'n_subtype': int(y.sum()), **res})

log_df = pd.DataFrame(log_rows)
_, log_df['p_FDR'], _, _ = multipletests(log_df['p'].fillna(1), method='fdr_bh')
log_df['significant_FDR05'] = log_df['p_FDR'] < 0.05
log_df.sort_values(['subtype','p']).to_csv(
    os.path.join(stats_dir,'logistic_age_sex_apoe_vs_subtype.csv'), index=False)

def _fmt_log(row):
    return (f"{row['predictor']} (OR={row['OR']:.2f} "
            f"[{row['CI_lo']:.2f}-{row['CI_hi']:.2f}], q={row['p_FDR']:.3f})*")

slide_log = []
for st in _act:
    sub     = log_df[log_df['subtype']==f'S{st}'].copy()
    sig_sub = sub[sub['significant_FDR05']].copy()
    pos     = sig_sub[sig_sub['OR']>1].sort_values('p_FDR')
    neg     = sig_sub[sig_sub['OR']<1].sort_values('p_FDR')
    slide_log.append({
        'Subtype': f'S{st}',
        'Significant_positive_OR_gt1_FDR05':
            ';'.join([_fmt_log(r) for _,r in pos.iterrows()]) or 'none',
        'Significant_negative_OR_lt1_FDR05':
            ';'.join([_fmt_log(r) for _,r in neg.iterrows()]) or 'none'})
pd.DataFrame(slide_log).to_csv(
    os.path.join(stats_dir,'logistic_slide_table.csv'), index=False)
print(f"  Logistic pairs significant FDR q<0.05: {log_df['significant_FDR05'].sum()}")

print(f"\n{elapsed()} 24C: Clinical validation — MMSE and diagnosis")
clin_rows = []
v = results_df[['continuum_phi','MMSE']].dropna()
rho, p = spearmanr(v['continuum_phi'], v['MMSE'])
clin_rows.append({'test':'MMSE vs phi (overall Spearman)', 'statistic':round(rho,4),
                  'p':round(p,4), 'n':len(v), 'note':'MMSE capped at 30'})
for st in _act:
    sub = results_df[results_df['continuum_subtype']==st][['continuum_phi','MMSE']].dropna()
    if len(sub)>=10:
        rho_s, p_s = spearmanr(sub['continuum_phi'], sub['MMSE'])
        clin_rows.append({'test':f'MMSE vs phi S{st}', 'statistic':round(rho_s,4),
                          'p':round(p_s,4), 'n':len(sub), 'note':''})
grps_mmse = [results_df.loc[results_df['continuum_subtype']==st,'MMSE'].dropna().values
             for st in _act]
if len(grps_mmse) >= 2 and all(len(g)>=3 for g in grps_mmse):
    kw_h, kw_p = stats.kruskal(*grps_mmse)
    clin_rows.append({'test':'MMSE across subtypes (Kruskal-Wallis)',
                      'statistic':round(kw_h,4), 'p':round(kw_p,4),
                      'n':sum(len(g) for g in grps_mmse), 'note':''})
dx_groups = [results_df.loc[results_df['lastclindx']==dx,'continuum_phi'].values
             for dx in ['NORMAL','MCI','IMPAIRED','DEMENTED']
             if (results_df['lastclindx']==dx).sum()>=5]
kw_h2 = kw_p2 = float('nan')
if len(dx_groups)>=2:
    kw_h2, kw_p2 = stats.kruskal(*dx_groups)
    clin_rows.append({'test':'phi across diagnosis groups (Kruskal-Wallis)',
                      'statistic':round(kw_h2,4), 'p':round(kw_p2,4),
                      'n':sum(len(g) for g in dx_groups), 'note':''})
dx_vals   = ['NORMAL','MCI','IMPAIRED','DEMENTED']
pair_rows = []
for i, dx1 in enumerate(dx_vals):
    for dx2 in dx_vals[i+1:]:
        g1 = results_df.loc[results_df['lastclindx']==dx1,'continuum_phi'].dropna().values
        g2 = results_df.loc[results_df['lastclindx']==dx2,'continuum_phi'].dropna().values
        if len(g1)>=5 and len(g2)>=5:
            u, p_mw = stats.mannwhitneyu(g1, g2, alternative='two-sided')
            pair_rows.append({'comparison':f'{dx1} vs {dx2}', 'U':round(u,1),
                              'p':round(p_mw,4), 'n1':len(g1), 'n2':len(g2)})
if pair_rows:
    pair_df = pd.DataFrame(pair_rows)
    _, pair_df['p_FDR'],_,_ = multipletests(pair_df['p'].fillna(1), method='fdr_bh')
    pair_df.to_csv(os.path.join(stats_dir,'phi_by_diagnosis_pairwise.csv'), index=False)
pd.DataFrame(clin_rows).to_csv(
    os.path.join(stats_dir,'clinical_validation_tests.csv'), index=False)
print(f"  phi-MMSE overall: rho={rho:.3f}  p={p:.4f}")
print(f"  phi across diagnosis groups: H={kw_h2:.2f}  p={kw_p2:.4f}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 25 — Observed vs Predicted, soft (posterior-weighted) assignments
# ═══════════════════════════════════════════════════════════════════════════
#   Was a separate script; now part of the run so it always matches the model.
#   Uses the EXACT training z-scores (data_zscore in memory), so there is no
#   re-derivation mismatch.
#   Per subtype: one panel per biomarker. Dots = observed z, alpha scaled by
#   posterior weight qz[:,k]. Horizontal bars = 90% CI on that subject's phi
#   FOR THAT SUBTYPE. Line = predicted curve across the full phi 0->1.
#   Reports soft (posterior-weighted) and hard (unweighted) R^2 / RMSE.
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{elapsed()} SECTION 25: Observed vs predicted (soft assignments)")
sa_dir = os.path.join(OUTPUT_DIR, 'observed_vs_predicted')
os.makedirs(sa_dir, exist_ok=True)

qz_all, phi_k, philo_k, phihi_k = model.soft_assignments(X)

def _fit_stats(phi_i, z_j, pphi, mz_j, w):
    pred = np.interp(phi_i, pphi, mz_j)
    w = np.asarray(w, float); sw = w.sum()
    if sw <= 0 or len(z_j) < 2:
        return np.nan, np.nan
    mean_w = np.sum(w * z_j) / sw
    ss_res = np.sum(w * (z_j - pred) ** 2)
    ss_tot = np.sum(w * (z_j - mean_w) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan
    return (float(r2) if np.isfinite(r2) else np.nan), float(np.sqrt(ss_res / sw))

sa_rows = []
for st in _act:
    k = st - 1
    w_all = qz_all[:, k]
    keep  = w_all >= SOFT_WEIGHT_MIN
    if keep.sum() < 3:
        print(f"  S{st}: only {keep.sum()} contributing subjects — skipped")
        continue
    phi_i = phi_k[keep, k]; z_i = data_zscore[keep]; w_i = w_all[keep]
    lo_i  = philo_k[keep, k]; hi_i = phihi_k[keep, k]
    n_eff = float(w_all.sum())

    pphi, mu_c, _ = model.traj.gen_trajectory(k, n_pts=N_TRAJ_PTS)
    muz = np.asarray(mu_c) * bio_range + bio_min

    ncols = max(N_AMY, N_NFT)
    fig, axes = plt.subplots(2, ncols, figsize=(3.3*ncols, 7.6), squeeze=False)
    fig.patch.set_facecolor('white')
    for j in range(N_BIO):
        r_, c_ = (0, j) if j < N_AMY else (1, j - N_AMY)
        ax = axes[r_][c_]
        col = AMY_REGION_COLORS[j] if j < N_AMY else NFT_REGION_COLORS[j-N_AMY]
        al  = np.clip(w_i, 0.03, 1.0)
        if SHOW_PHI_CI:
            for xi in range(len(phi_i)):
                ax.plot([lo_i[xi], hi_i[xi]], [z_i[xi, j]]*2, color=col,
                        alpha=float(al[xi])*0.25, lw=0.6, zorder=1)
        ax.scatter(phi_i, z_i[:, j], s=24, color=col, alpha=al*0.55,
                   edgecolor='white', linewidths=0.3, zorder=2)
        ax.plot(pphi, muz[:, j], color=col, lw=2.2, zorder=3)
        r2s, rmses = _fit_stats(phi_i, z_i[:, j], pphi, muz[:, j], w_i)
        r2h, rmseh = _fit_stats(phi_i, z_i[:, j], pphi, muz[:, j],
                                np.ones_like(w_i))
        ax.set_title(f'{BIOMARKER_LABELS[j]}\n'
                     f'soft R\u00b2={r2s:.2f} RMSE={rmses:.2f}  (hard R\u00b2={r2h:.2f})',
                     fontsize=8, fontweight='bold')
        ax.set_xlim(0, 1); ax.set_xlabel('phi', fontsize=8)
        ax.set_ylabel('z', fontsize=8); ax.grid(alpha=0.18)
        ax.tick_params(labelsize=7.5)
        sa_rows.append(dict(subtype=st, biomarker=BIOMARKER_LABELS[j],
                            kind='amyloid' if j < N_AMY else 'nft',
                            n_contributing=int(keep.sum()),
                            n_eff=round(n_eff, 1),
                            phi_min=round(float(phi_i.min()), 3),
                            phi_max=round(float(phi_i.max()), 3),
                            soft_R2=round(r2s, 3) if np.isfinite(r2s) else np.nan,
                            soft_RMSE=round(rmses, 3),
                            hard_R2=round(r2h, 3) if np.isfinite(r2h) else np.nan,
                            hard_RMSE=round(rmseh, 3)))
    for c_ in range(N_AMY, ncols): axes[0][c_].set_visible(False)
    for c_ in range(N_NFT, ncols): axes[1][c_].set_visible(False)
    fig.suptitle(f'Subtype {st}  (n_eff={n_eff:.1f}, {int(keep.sum())} contributing '
                 f'subjects)  —  bar = 90% CI on phi  \u00b7  line = predicted  \u00b7  '
                 f'soft subtype membership\ntop row = amyloid, bottom row = NFT',
                 fontweight='bold', y=1.02, fontsize=10)
    plt.tight_layout()
    out = os.path.join(sa_dir, f'S{st}_observed_vs_predicted_soft.png')
    plt.savefig(out, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  saved {os.path.basename(out)}")

sa_df = pd.DataFrame(sa_rows)
sa_df.to_csv(os.path.join(sa_dir, 'observed_vs_predicted_fit.csv'), index=False)

# combined overview: all 14 markers per subtype on one axis
nc_o = min(4, n_plot); nr_o = max(1, (n_plot+nc_o-1)//nc_o)
fig, axes = plt.subplots(nr_o, nc_o, figsize=(6.2*nc_o, 5.2*nr_o), squeeze=False)
fig.patch.set_facecolor('white')
for pi, st in enumerate(_act):
    ax = axes[pi//nc_o][pi%nc_o]; k = st-1
    w_all = qz_all[:, k]; keep = w_all >= SOFT_WEIGHT_MIN
    if keep.sum() < 3:
        ax.set_visible(False); continue
    phi_i = phi_k[keep, k]; z_i = data_zscore[keep]; al = np.clip(w_all[keep],0.03,1.0)
    pphi, mu_c, _ = model.traj.gen_trajectory(k, n_pts=N_TRAJ_PTS)
    muz = np.asarray(mu_c)*bio_range + bio_min
    for j in range(N_BIO):
        col = AMY_REGION_COLORS[j] if j < N_AMY else NFT_REGION_COLORS[j-N_AMY]
        ax.plot(pphi, muz[:,j], color=col, lw=1.8,
                ls='-' if j<N_AMY else '--', alpha=0.9,
                label=BIOMARKER_LABELS[j])
        ax.scatter(phi_i, z_i[:,j], s=12, marker='o' if j<N_AMY else 'x',
                   color=col, alpha=al*0.30, linewidths=0.6, zorder=2)
    ax.set_title(f'Subtype {st}  n_eff={w_all.sum():.1f}', fontweight='bold', fontsize=10)
    ax.set_xlabel('phi (Disease Stage)'); ax.set_ylabel('Z-score')
    ax.set_xlim(0,1); ax.grid(alpha=0.18)
    if pi == 0: ax.legend(fontsize=6, ncol=2)
for idx in range(n_plot, nr_o*nc_o):
    axes[idx//nc_o][idx%nc_o].set_visible(False)
fig.suptitle('Observed vs Predicted (soft assignments)\n'
             'circles = amyloid z (solid curves) | crosses = NFT z (dashed curves)',
             fontweight='bold', y=1.005)
plt.tight_layout()
plt.savefig(os.path.join(sa_dir,'overview_observed_vs_predicted_soft.png'),
            dpi=170, bbox_inches='tight')
plt.close()
print(f"{elapsed()} Saved: soft-assignment figures to {sa_dir}/")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 26 — Trajectory-tail artifact regression test
# ═══════════════════════════════════════════════════════════════════════════
#   For each subtype x marker: the curve value at the last phi its subjects
#   reach, vs. the value at phi=1. A large spurious_rise paired with a small
#   phi_max is the tail-extrapolation artifact described in the module
#   docstring; with the regularization in Section 3 active, these should
#   all be small.
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{elapsed()} SECTION 26: Tail artifact report")
tail_rows = []
for st in _act:
    k = st - 1
    m_hard = subtypes == st
    if m_hard.sum() == 0: continue
    phi_max_h = float(phi[m_hard].max()); phi_min_h = float(phi[m_hard].min())
    w_all = qz_all[:, k]; keep = w_all >= SOFT_WEIGHT_MIN
    phi_max_s = float(phi_k[keep, k].max()) if keep.sum() else phi_max_h
    p_, mu_, _ = model.traj.gen_trajectory(k, n_pts=N_TRAJ_PTS)
    muz = mu_ * bio_range + bio_min
    n_knots_free = int(N_KNOTS - np.ceil(phi_max_h * N_KNOTS))
    for j, lab in enumerate(BIOMARKER_LABELS):
        v_at  = float(np.interp(phi_max_h, p_, muz[:, j]))
        v_end = float(muz[-1, j])
        tail_rows.append(dict(subtype=st, n_hard=int(m_hard.sum()),
                              biomarker=lab,
                              phi_min_hard=round(phi_min_h,3),
                              phi_max_hard=round(phi_max_h,3),
                              phi_max_soft=round(phi_max_s,3),
                              unconstrained_knots=n_knots_free,
                              z_at_last_data=round(v_at,3),
                              z_at_phi1=round(v_end,3),
                              spurious_rise=round(v_end - v_at,3)))
tail_df = pd.DataFrame(tail_rows).sort_values('spurious_rise', ascending=False)
tail_df.to_csv(os.path.join(OUTPUT_DIR,'tail_artifact_report.csv'), index=False)
print(f"  Largest extrapolated rises (should now be small):")
print(tail_df.head(10).to_string(index=False))
print(f"  max spurious_rise across all subtype x marker = "
      f"{tail_df['spurious_rise'].max():.3f}")

# ── Post-hoc summary report ───────────────────────────────────────────────
summary_lines = [
    "CONTINUUM — NEW cohort run summary",
    "="*70,
    f"Input: {UBER_NP_PATH}",
    f"N = {M} subjects | biomarkers = {N_BIO} | active subtypes = {n_active}/{K_FINAL}",
    f"Active subtypes: {_act}",
    "",
    "Trajectory-tail regularization",
    f"  INC_BIAS        = {INC_BIAS}   (default increment "
    f"{float(F.softplus(torch.tensor(INC_BIAS))*INC_SCALE):.4f} per knot)",
    f"  TRAJ_WD         = {TRAJ_WD}   (weight decay on trajectory params)",
    f"  LAMBDA_COV      = {LAMBDA_COV}",
    f"  max spurious_rise = {tail_df['spurious_rise'].max():.3f}",
    "",
    "Normalization",
    f"  SOFT_FLOOR = {SOFT_FLOOR} | cells at floor = {_pct_zero:.1f}%",
    f"  MMSE >30 capped: n={n_mmse_bad}",
    "",
    "K selection",
    f"  Min-CVIC K={opt_k_min} | 1SE rule K={opt_k_1se} (selected)",
    f"  Best mean LL={mean_ll[opt_k_min-1]:.4f} | Threshold={threshold:.4f}",
    "",
    "24A  SNP enrichment per subtype (SNPs not in model)",
    f"  Pairs tested: {len(enr_df)}",
    f"  Significant FDR q<0.05 (Mann-Whitney): {enr_df['sig_mannwhitney'].sum()}",
    f"  Significant FDR q<0.05 (genotype dist): {enr_df['sig_genotype_dist'].sum()}",
    "",
    "24B  Logistic regression: Age / Sex / APOE-e4 vs subtype",
    f"  Pairs tested: {len(log_df)}",
    f"  Significant FDR q<0.05: {log_df['significant_FDR05'].sum()}",
    "",
    "24C  Clinical validators",
    f"  phi-MMSE Spearman: rho={rho:.3f}  p={p:.4f}",
    f"  phi across diagnosis groups: H={kw_h2:.2f}  p={kw_p2:.4f}",
]
with open(os.path.join(stats_dir,'run_summary.txt'),'w') as f:
    f.write('\n'.join(summary_lines))
print(f"{elapsed()} Saved: post-hoc stats to {stats_dir}/")


# ═══════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════
total_time = _time.time() - _script_start
print(f"\n{'='*70}")
print(f"  ALL DONE — {total_time/60:.1f} minutes total")
print(f"{'='*70}")
print(f"  Output directory: {OUTPUT_DIR}")
print(f"\n  KEY RESULTS")
print(f"    Model prior     : PURE UNIFORM (no covariate influence)")
print(f"    K selection     : 1SE rule -> K={opt_k_1se} (raw min-CVIC K={opt_k_min})")
print(f"    Active subtypes : {n_active}/{K_FINAL}")
print(f"    phi-MMSE rho    : {rho_final:.3f}")
print(f"    Tail regularization : INC_BIAS={INC_BIAS} TRAJ_WD={TRAJ_WD} "
      f"LAMBDA_COV={LAMBDA_COV}")
print(f"    max spurious rise: {tail_df['spurious_rise'].max():.3f}")
print(f"\n  MODEL OUTPUTS")
print(f"    CVIC_1se_rule.png | k_selection_1se_detail.png | k_selection_1se.csv")
print(f"    training_diagnostics.png")
print(f"    trajectories_per_subtype.png | trajectory_landscape_2d.png")
print(f"    event_ordering_heatmap.png | staging_overview.png")
print(f"    phi_uncertainty.png | trajectory_divergence.png")
print(f"    biomarker_velocity.png | apoe_analysis.png")
print(f"\n  INDEPENDENT SNP ANALYSES")
print(f"    snp_subtype_heatmap.png | polarization_analysis.png")
print(f"    snp_vs_subtype.csv | snp_vs_phi.csv | snp_vs_polarization.csv")
print(f"\n  TRAJECTORY SHAPE FIGURES")
print(f"    trajectory_curves_amyloid_vs_nft.png")
print(f"    amyloid_vs_nft_ordering.png | nft_onset_braak_alignment.png")
print(f"    pathology_stages_all_subtypes.png")
print(f"\n  OBSERVED VS PREDICTED  (observed_vs_predicted/)")
print(f"    S*_observed_vs_predicted_soft.png")
print(f"    overview_observed_vs_predicted_soft.png")
print(f"    observed_vs_predicted_fit.csv")
print(f"\n  TRAJECTORY-TAIL ARTIFACT CHECK")
print(f"    tail_artifact_report.csv")
print(f"\n  POST-HOC STATS  (post_hoc_stats/)")
print(f"    snp_enrichment_all_pairs.csv | snp_enrichment_thresholded.csv")
print(f"    snp_enrichment_slide_table.csv")
print(f"    logistic_age_sex_apoe_vs_subtype.csv | logistic_slide_table.csv")
print(f"    clinical_validation_tests.csv | phi_by_diagnosis_pairwise.csv")
print(f"    run_summary.txt")
print(f"\n  DATA FILES")
print(f"    subject_results_full.csv | k_selection_1se.csv | data_zscore.npy")
print(f"    continuum_model.pt | training_history.json")
print(f"{'='*70}")