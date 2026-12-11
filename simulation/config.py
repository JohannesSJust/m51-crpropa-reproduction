"""
Central configuration for the reproduction of Figs. 2 and 3 of
Dörner et al. 2023, A&A 669, A111 ("Cosmic-ray electron transport in the galaxy M 51").

Every number is either
  [PAPER]       taken from the paper (section/equation/table given), or
  [ASSUMPTION]  not specified in the paper; chosen here with the reason given.

This module is pure Python (no CRPropa import), so it can also be used by the
analysis notebook. All lengths in kpc, energies in GeV, times in Myr unless
stated otherwise.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# ---------------------------------------------------------------------------
# Use of the m51 branch
# ---------------------------------------------------------------------------
# The branch's modules are called in the usual CRPropa way:
#   - energy losses: SynchrotronSelfCompton(field, U_RAD * eV/ccm)
#   - sources: radial distribution of SourceRadiusFromSFR, p(r) ~ Sigma_SFR(r)
#     (r drawn uniformly and accepted with Sigma(r))

# ---------------------------------------------------------------------------
# Galaxy geometry and models                                  [PAPER Sect. 2.5, Table 1]
# ---------------------------------------------------------------------------
R_MAX = 15.0  # kpc, radius of the cylindrical simulation volume  [PAPER Sect. 2.5]

MODELS = {
    # h_b: exponential scale height of the magnetic field   (Eq. 3)
    # h_d: half height of the escape volume, -h_d <= z <= h_d
    "A": {"h_b": 7.0, "h_d": 7.0},
    "B": {"h_b": 6.0, "h_d": 3.0},
    # Model C: both heights follow Eq. (5) (Table 1: "h = h(r_gc)" for h_b and h_d)
    "C": {"h_b": "eq5", "h_d": "eq5"},
}


def scale_height_eq5(r):
    """Variable scale height of model C, Eq. (5) [PAPER] (after Mulcahy et al. 2016)."""
    r = np.asarray(r, dtype=float)
    return np.clip(3.2 + 5.6 / 6.0 * (r - 6.0), 3.2, 8.8)


def heights(model, r):
    """(h_b(r), h_d(r)) in kpc for a model."""
    out = []
    for key in ("h_b", "h_d"):
        h = MODELS[model][key]
        out.append(scale_height_eq5(r) if h == "eq5" else np.full_like(np.asarray(r, float), h))
    return out


# ---------------------------------------------------------------------------
# Transport                                                   [PAPER Sect. 2.3, 2.4]
# ---------------------------------------------------------------------------
D0_VALUES = {"low": 2.0e28, "high": 6.6e28}  # cm^2/s, energy independent  [PAPER Sect. 2.4]


def wind_speed(sigma_sfr, f_adv=1.0):
    """
    Wind speed in km/s, Eq. (4) and Eq. (A.1) [PAPER]:
        v = f_adv * 10^3.23 * Sigma_SFR^0.41 km/s, Sigma_SFR in Msun/yr/kpc^2.
    The wind points away from the midplane, u = sgn(z) v(r) e_z, and does not
    depend on z [PAPER Sect. 2.3].
    """
    return f_adv * 10 ** 3.23 * np.clip(sigma_sfr, 0.0, None) ** 0.41


# ---------------------------------------------------------------------------
# Energy losses                                               [PAPER Sect. 2.1, Eq. 2]
# ---------------------------------------------------------------------------
U_RAD = 1.0  # eV/cm^3, passed to SynchrotronSelfCompton as U_RAD * eV/ccm (see above)

# ---------------------------------------------------------------------------
# Sources                                                     [PAPER Sect. 2.2, 2.6]
# ---------------------------------------------------------------------------
E_MIN_INJ = 0.1    # GeV  [PAPER Sect. 2.6: "energy range of 0.1 GeV to 50 GeV"]
E_MAX_INJ = 50.0   # GeV
INJ_INDEX = -2.0   # physical injection dN/dE ~ E^-2  [PAPER Sect. 2.6]

# [ASSUMPTION] Simulated spectrum dN/dE ~ E^-1 and reweighting to E^-2 in the analysis
# (weight w = E0^(INJ_INDEX - SIM_INDEX) = E0^-1). Reason: an E^-2 injection between
# 0.1 and 50 GeV puts only ~1.5 % of the particles above 6 GeV, and those (and the
# particles cooling from there into the fit range) set the upper end of the fit. Sampling uniformly in log E and reweighting gives the same
# expectation value with much smaller statistical errors at high energies. The paper
# does not say whether it injected E^-2 directly or reweighted.
SIM_INDEX = -1.0

# [ASSUMPTION] Vertical source distribution: thin Gaussian layer,
# p(z) ~ exp(-z^2 / h^2) with h = 0.1 kpc, cut at |z| <= 0.5 kpc (5 h).
# Reason: the paper only says sources follow the SFRD (radial). CRE sources (SNRs,
# star-forming regions) live in the thin star-forming disc whose scale height is
# ~0.1 kpc; this is much smaller than every escape height (>= 3 kpc) and every
# diffusion length, so the exact choice has a negligible effect on the spectra.
# Same functional form as the branch's SourceZpositionGauss module.
Z_SOURCE_H = 0.1     # kpc
Z_SOURCE_MAX = 0.5   # kpc

# [ASSUMPTION] Source sampling is done in numpy (double precision) and the prepared
# candidates are handed to ModuleList.run(CandidateVector). Radial positions are drawn
# by inverse-CDF sampling on a fine radial grid from p(r) ~ Sigma_SFR(r) (the
# distribution of SourceRadiusFromSFR, see above), with Sigma_SFR linearly
# interpolated between the measured radii, r <= R_MAX. Sampling outside CRPropa keeps
# the source positions reproducible from the run seed alone.
SOURCE_R_GRID = 0.001  # kpc, radial resolution of the inverse-CDF table

N_PARTICLES = 100_000  # [PAPER Sect. 2.6: 10^5 pseudo-particles]
PARTICLE_ID = 11       # electrons (|id| = 11 is required by SynchrotronSelfCompton)

# ---------------------------------------------------------------------------
# Numerics                                                    [PAPER Table 2]
# ---------------------------------------------------------------------------
STEP_MIN_PC = 0.1     # pc     DiffusionSDE minimum step
STEP_MAX_KPC = 10.0   # kpc    DiffusionSDE maximum step
E_MIN_BREAK = 0.1     # GeV    MinimumEnergy
T_MAX_MYR = 2500.0    # Myr    MaximumTime (2.5 Gyr)
N_SNAPSHOTS = 1000    # ObserverTimeEvolution: 1000 snapshots ...
DT_SNAPSHOT = 0.5     # Myr    ... every 500 kyr -> span 500 Myr
# NOTE: only the snapshot span (N_SNAPSHOTS * DT_SNAPSHOT = 500 Myr) enters the
# stationary solution; particles alive after 500 Myr are never recorded. T_MAX only
# costs CPU time. It is kept at the paper value by default; run_m51.py --tmax can
# lower it to the snapshot span to save time without changing the output.

# ---------------------------------------------------------------------------
# Analysis                                                    [PAPER Sect. 2.6, App. A]
# ---------------------------------------------------------------------------
FIT_E_MIN = 0.5    # GeV  [PAPER Sect. 2.6: power-law fits for 0.5 <= E/GeV <= 6]
FIT_E_MAX = 6.0
R_ANALYSIS_MAX = 13.5  # kpc  [PAPER App. A and Figs. 2/3: only r_gc < 13.5 kpc]

# [ASSUMPTION] 50 logarithmic energy bins between 0.1 and 50 GeV (~18.6 bins per
# decade, ~20 bins inside the fit range). Not given in the paper.
E_BINS = np.logspace(np.log10(E_MIN_INJ), np.log10(E_MAX_INJ), 51)

# [ASSUMPTION] z-selection (not stated in the paper). Default: whole line-of-sight
# column |z| <= h_d, because M51 is observed face-on and the observed spectral index
# at a given radius integrates along the line of sight. Alternatives computed in the
# notebook for comparison: thin midplane slab, and B^2-weighted column (synchrotron
# emissivity ~ n_e B^2 for the same electron spectrum shape).
Z_SELECTIONS = ("column", "midplane", "column_B2")
Z_MIDPLANE = 0.1  # kpc, half thickness of the midplane slab

# ---------------------------------------------------------------------------
# Run matrix
# ---------------------------------------------------------------------------
# Fig. 2: all three models, both D0, with advection (f_adv = 1) and without.
# Fig. 3: optimal f_adv from Table A.1 / Fig. 3 legend.        [PAPER]
FIG3_FADV = {
    ("A", "low"): 0.4, ("B", "low"): 0.2, ("C", "low"): 0.2,
    ("A", "high"): 0.3, ("B", "high"): 1e-3, ("C", "high"): 1e-2,
}


def run_name(model, d0, f_adv, tag=""):
    """
    Unique, sortable folder name for one simulation run. f_adv = 0 means no advection.
    `tag` marks runs with non-default numerics (timing experiments); the analysis
    notebook only looks for untagged runs.
    """
    adv = "noadv" if f_adv == 0 else f"fadv{f_adv:.0e}"
    return f"branch_model{model}_D{d0}_{adv}{tag}"


def all_runs():
    """List of (figure, model, d0, f_adv) for Figs. 2 and 3 (18 runs)."""
    runs = []
    for d0 in D0_VALUES:
        for model in MODELS:
            runs.append(("fig2", model, d0, 1.0))
            runs.append(("fig2", model, d0, 0.0))
    for (model, d0), f in FIG3_FADV.items():
        runs.append(("fig3", model, d0, f))
    return runs
