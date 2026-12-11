"""
Analysis tools for the M51 reproduction (Figs. 2 and 3 of Dörner et al. 2023).

Pipeline per simulation run:
  1. stream the snapshot file (electrons.txt.gz) in chunks,
  2. reweight the simulated E^-1 injection to the physical E^-2 (w = E0^-1),
  3. stack all snapshots up to a given time span (= stationary solution of a
     constant source, see config.py / run_m51.py),
  4. histogram in (r_gc, E) for every z-selection,
  5. fit a power law dN/dE ~ E^-alpha in 0.5-6 GeV per radial bin.
Results are cached as <run_dir>/spectra.npz, so the expensive step 1-4 runs once.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "simulation"))
import config as cfg          # noqa: E402
import make_inputs            # noqa: E402

# Time spans [Myr] for which stacked spectra are stored. 500 Myr is the full span of
# the paper's observer (1000 x 0.5 Myr); 250 Myr is only used for the convergence check.
SPANS = (250.0, 500.0)


# ---------------------------------------------------------------------------
# observations and binning
# ---------------------------------------------------------------------------
def load_observed():
    """Observed CRE index (extracted from Fig. 2): DataFrame r, alpha, err."""
    d = np.loadtxt(cfg.DATA_DIR / "paper_fig2_cre_index_obs.dat")
    # [ASSUMPTION] error bars in the figure are symmetric and treated as 1 sigma
    return pd.DataFrame({"r": d[:, 0], "alpha": d[:, 1], "err": 0.5 * (d[:, 2] + d[:, 3])})


def load_paper_sim_points():
    """
    Simulated CRE indices published in the paper (Figs. 2 and 3), extracted from the PDF.
    Columns: figure, d0 ('low'/'high'), model, f_adv (0 = no advection), r_gc, alpha,
    err (symmetric half error bar). Points outside the plotted y-range are missing.
    """
    d = pd.read_csv(cfg.DATA_DIR / "paper_sim_points.dat", sep=" ", comment="#")
    d["err"] = 0.5 * (d.err_low + d.err_high)
    return d


def radial_edges(r_obs):
    """
    [ASSUMPTION] Radial bins centered on the observed radii: edges at the midpoints
    between neighboring data points, inner edge 0, outer edge mirrored from the last
    midpoint. The paper does not give its binning; this choice compares simulation and
    data at the same radii with no gaps or overlaps.
    """
    r = np.asarray(r_obs)
    mid = 0.5 * (r[1:] + r[:-1])
    return np.concatenate([[0.0], mid, [r[-1] + (r[-1] - mid[-1])]])


# ---------------------------------------------------------------------------
# reading and histogramming
# ---------------------------------------------------------------------------
def snapshot_file(run_dir):
    """electrons.txt.gz (default) or electrons.txt (run with --no-gzip); None if absent."""
    for name in ("electrons.txt.gz", "electrons.txt"):
        if (Path(run_dir) / name).exists():
            return Path(run_dir) / name
    return None


def timing_table(sim_dir):
    """One row per run folder with the timing/lifetime/output blocks of run_info.json."""
    rows = []
    for f in sorted(Path(sim_dir).glob("*/run_info.json")):
        info = json.loads(f.read_text())
        if "timing" not in info:
            continue  # run not finished
        t, life = info["timing"], info["lifetimes"]
        snap = info.get("output", {})
        snap_row = next((v for k, v in snap.items() if k.startswith("electrons")), {})
        rows.append({
            "run": info["run"], "n": info["n_particles"], "threads": t["omp_threads"],
            "wall_min": t["run_wall_s"] / 60, "cpu_util": t["cpu_utilization"],
            "core_h_1e5": t["extrapolated_core_h_1e5"], "cpu_h_1e5": t["extrapolated_cpu_h_1e5"],
            "core_us_per_particle_Myr": t["core_us_per_particle_myr"],
            "life_mean_Myr": life["mean_myr"], "alive_at_span_w": life["alive_at_span_E-2_weighted"],
            "rows_per_particle_Myr": snap_row.get("rows_per_particle_myr"),
            "GB_1e5": snap.get("extrapolated_snapshot_bytes_1e5", np.nan) / 1e9,
        })
    return pd.DataFrame(rows)


def read_columns(path):
    """Column names from the CRPropa TextOutput header line ('#\\tT\\tE\\t...')."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            if line.startswith("#\t"):
                return line[1:].split()
    raise ValueError(f"no column header found in {path}")


def b_rms_squared(model, r, z):
    """B_rms^2 [muG^2] of the simulated field model (Eq. 3), for the B^2-weighted selection."""
    h_b, _ = cfg.heights(model, r)
    return (make_inputs.b_rms(r) * np.exp(-np.abs(z) / h_b)) ** 2


def accumulate(run_dir, r_edges, e_bins=cfg.E_BINS, chunksize=5_000_000):
    """
    Stream one run and return weighted histograms
        H[sel][span]  sum of weights      shape (n_r, n_E)
        H2[sel][span] sum of weights^2    (Poisson errors of weighted counts)
    """
    run_dir = Path(run_dir)
    info = json.loads((run_dir / "run_info.json").read_text())
    model = info["model"]
    path = snapshot_file(run_dir)
    if path is None:
        raise FileNotFoundError(f"no electrons.txt[.gz] in {run_dir}")
    names = read_columns(path)
    shape = (len(r_edges) - 1, len(e_bins) - 1)
    H = {s: {t: np.zeros(shape) for t in SPANS} for s in cfg.Z_SELECTIONS}
    H2 = {s: {t: np.zeros(shape) for t in SPANS} for s in cfg.Z_SELECTIONS}

    reader = pd.read_csv(path, sep=r"\s+", comment="#", names=names, chunksize=chunksize,
                         usecols=["T", "E", "X", "Y", "Z", "E0"], dtype=np.float64)
    for df in reader:
        R = np.hypot(df.X.values, df.Y.values)
        Z = df.Z.values
        E = df.E.values
        T = df["T"].values
        # reweighting simulated E^SIM_INDEX injection to physical E^INJ_INDEX
        w0 = df.E0.values ** (cfg.INJ_INDEX - cfg.SIM_INDEX)
        # CRPropa runs all modules in every step, so a particle crossing the boundary in a
        # snapshot step is recorded once just outside (|z| - h_d ~ 0.02 kpc, ~0.03 % of the
        # rows in the smoke test) before the escape observer removes it. Drop those rows.
        _, h_d = cfg.heights(model, R)
        w0 = np.where((np.abs(Z) <= h_d) & (R <= cfg.R_MAX), w0, 0.0)
        sel_w = {
            "column": w0,                                                  # full line of sight
            "midplane": np.where(np.abs(Z) < cfg.Z_MIDPLANE, w0, 0.0),     # thin slab
            "column_B2": w0 * b_rms_squared(model, R, Z),                  # synchrotron-weighted
        }
        for s, w in sel_w.items():
            for span in SPANS:
                m = T < span - 1e-6   # snapshots t = 0 ... span - dt
                h, _, _ = np.histogram2d(R[m], E[m], bins=[r_edges, e_bins], weights=w[m])
                h2, _, _ = np.histogram2d(R[m], E[m], bins=[r_edges, e_bins], weights=w[m] ** 2)
                H[s][span] += h
                H2[s][span] += h2
    return H, H2, info


def spectra(run_dir, r_edges, recompute=False):
    """Cached version of accumulate(); cache file <run_dir>/spectra.npz."""
    run_dir = Path(run_dir)
    cache = run_dir / "spectra.npz"
    if cache.exists() and not recompute:
        z = np.load(cache, allow_pickle=True)
        if np.allclose(z["r_edges"], r_edges) and np.allclose(z["e_bins"], cfg.E_BINS):
            return z["H"].item(), z["H2"].item(), z["info"].item()
    H, H2, info = accumulate(run_dir, r_edges)
    np.savez(cache, H=H, H2=H2, info=info, r_edges=r_edges, e_bins=cfg.E_BINS)
    return H, H2, info


# ---------------------------------------------------------------------------
# power-law fit
# ---------------------------------------------------------------------------
def fit_index(h, h2, e_bins=cfg.E_BINS, emin=cfg.FIT_E_MIN, emax=cfg.FIT_E_MAX, min_bins=4):
    """
    Spectral index alpha (dN/dE ~ E^-alpha) and its 1-sigma error for one radial bin.

    [ASSUMPTION] Weighted least squares of log10(dN/dE) vs log10(E) over the energy bins
    whose geometric centers lie in [emin, emax], with the Poisson errors of the weighted
    counts. The error is inflated by sqrt(chi2_red) if chi2_red > 1 (deviations from a
    pure power law, e.g. curvature by losses). The paper only gives the fit range.
    """
    dE = np.diff(e_bins)
    Ec = np.sqrt(e_bins[1:] * e_bins[:-1])
    m = (Ec >= emin) & (Ec <= emax) & (h > 0)
    if m.sum() < min_bins:
        return np.nan, np.nan
    y = np.log10(h[m] / dE[m])
    sy = np.sqrt(h2[m]) / h[m] / np.log(10)        # sigma of log10(dN/dE)
    x = np.log10(Ec[m])
    coef, cov = np.polyfit(x, y, 1, w=1 / sy, cov="unscaled")
    chi2_red = np.sum(((np.polyval(coef, x) - y) / sy) ** 2) / max(m.sum() - 2, 1)
    err = np.sqrt(cov[0, 0] * max(chi2_red, 1.0))
    return -coef[0], err


def index_profile(H, H2, selection="column", span=500.0):
    """alpha(r) and error for all radial bins."""
    h, h2 = H[selection][span], H2[selection][span]
    res = np.array([fit_index(h[i], h2[i]) for i in range(h.shape[0])])
    return res[:, 0], res[:, 1]


def chi2_red(alpha_sim, obs, r_max=cfg.R_ANALYSIS_MAX):
    """
    Reduced chi^2 of Eq. (A.2), restricted to r < 13.5 kpc:
    sum(((alpha_sim - alpha_obs) / sigma)^2) / (N - 1).
    """
    m = (obs.r.values < r_max) & np.isfinite(alpha_sim)
    return np.sum(((alpha_sim[m] - obs.alpha.values[m]) / obs.err.values[m]) ** 2) / (m.sum() - 1)
