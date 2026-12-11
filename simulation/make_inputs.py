"""
Convert the data extracted from the paper (../data/paper_fig1_*.dat) into the
table files expected by the loaders of the m51 CRPropa branch.

The branch's loaders use *different units per module* (read from the C++ sources):
  ModulatedTurbulentField(field, path, h)   2 columns: r [kpc], B_rms [gauss]
  ModulatedTurbulentField(field, path)      3 columns: r [kpc], B_rms [gauss], h_b [kpc]
  AdvectionFieldFromList(path, scale)       2 columns: r [kpc], v [m/s]  (v is multiplied by scale)
  ObserverScaleHeight(Rmax, path)           2 columns: r [m],   z_max [m]   (raw SI, no conversion!)
All loaders skip lines starting with '#' and interpolate linearly, clamping to
the first/last value outside the tabulated range.

Usage (to inspect the generated files):
  python make_inputs.py [output_dir]      # default: ./inputs
"""
import sys
from pathlib import Path

import numpy as np

import config as cfg

KPC_IN_M = 3.0856775814913673e19  # CRPropa's kpc in meters (Units.h)


def load_paper_profiles():
    """Radial B_rms [muG] and Sigma_SFR [Msun/yr/kpc^2] profiles extracted from Fig. 1."""
    b = np.loadtxt(cfg.DATA_DIR / "paper_fig1_B_profile.dat")
    s = np.loadtxt(cfg.DATA_DIR / "paper_fig1_SFRD_profile.dat")
    r_b, B = b[:, 0], b[:, 1]
    # Fig. 1 shows B = 0 beyond the last measured point ("vanishing magnetic field",
    # Sect. 3); the extraction returns ~1e-4 muG there because markers sit on the axis.
    B = np.where(B < 0.01, 0.0, B)
    return r_b, B, s[:, 0], s[:, 1]


# [ASSUMPTION] Tables are written on a fine radial grid (0.05 kpc). Linear interpolation
# of B and Sigma between the measured radii is identical to what the loaders would do on
# the coarse grid; the fine grid is needed so that the kinks of Eq. (5) at 6 and 12 kpc
# and the nonlinear wind law v ~ Sigma^0.41 are represented without extra smoothing.
R_FINE = np.arange(0.0, cfg.R_MAX + 0.5 + 1e-9, 0.05)


def sigma_sfr(r):
    _, _, r_s, S = load_paper_profiles()
    return np.interp(r, r_s, S)


def b_rms(r):
    r_b, B, _, _ = load_paper_profiles()
    return np.interp(r, r_b, B)


def write_inputs(outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    r = R_FINE
    B_gauss = b_rms(r) * 1e-6

    # magnetic field, constant scale height (models A, B): h_b is passed to the constructor
    np.savetxt(outdir / "B_profile.dat", np.c_[r, B_gauss], fmt="%.6e",
               header="r[kpc] B_rms[gauss]  (from Fig. 1; h_b given in the constructor)")

    # magnetic field, variable scale height (model C, Table 1 / Eq. 5)
    np.savetxt(outdir / "B_profile_modelC.dat", np.c_[r, B_gauss, cfg.scale_height_eq5(r)],
               fmt="%.6e", header="r[kpc] B_rms[gauss] h_b[kpc]  (h_b from Eq. 5)")

    # wind speed for f_adv = 1 (f_adv enters as AdvectionFieldFromList's scale argument)
    v_ms = cfg.wind_speed(sigma_sfr(r)) * 1e3
    np.savetxt(outdir / "wind_fadv1.dat", np.c_[r, v_ms], fmt="%.6e",
               header="r[kpc] v[m/s]  (Eq. 4 with f_adv = 1, Sigma_SFR from Fig. 1)")

    # escape boundary |z| = h_d(r) for every model (SI units for ObserverScaleHeight)
    for model in cfg.MODELS:
        _, h_d = cfg.heights(model, r)
        np.savetxt(outdir / f"escape_height_model{model}.dat",
                   np.c_[r * KPC_IN_M, h_d * KPC_IN_M], fmt="%.8e",
                   header=f"r[m] h_d[m]  model {model}  (raw SI units, as ObserverScaleHeight expects)")
    return outdir


if __name__ == "__main__":
    out = write_inputs(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "inputs")
    print("wrote input tables to", out)
