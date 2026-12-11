"""
One CRPropa simulation run for the M51 reproduction (Dörner et al. 2023, Figs. 2 and 3).

Requires the m51 branch of CRPropa (github.com/JulienDoerner/CRPropa3, branch m51),
which provides ModulatedTurbulentField, AdvectionFieldFromList, QLTDiffusion,
DiffusionSDE with a diffusion tensor, SynchrotronSelfCompton and ObserverScaleHeight.
Sources are sampled in numpy (see config.py for the reasons).

Examples
--------
  # single run: model C, D0 = 2e28 cm^2/s, f_adv = 0.2
  python run_m51.py --model C --d0 low --fadv 0.2 --outdir /scratch/m51

  # no advection
  python run_m51.py --model A --d0 high --fadv 0 --outdir /scratch/m51

  # i-th run of the Fig. 2/3 run matrix (for array jobs, see run_all.sh)
  python run_m51.py --index 7 --outdir /scratch/m51

  # quick smoke test
  python run_m51.py --model C --d0 low --fadv 0.2 -n 100 --tmax 500 --outdir /tmp/m51_test

  # timing experiment: is the cost in propagation or in writing output?
  # (same model and seed; the observer still shortens the steps, so the propagation
  #  is identical and the time difference is the output cost)
  python run_m51.py --model A --d0 low --fadv 0 -n 100 --tmax 500 --outdir /tmp/m51_t
  python run_m51.py --model A --d0 low --fadv 0 -n 100 --tmax 500 --outdir /tmp/m51_t --no-output
  python run_m51.py --model A --d0 low --fadv 0 -n 100 --tmax 500 --outdir /tmp/m51_t --no-gzip

Output (per run): <outdir>/<run_name>/
  electrons.txt[.gz]     snapshots (T [Myr], E [GeV], X, Y, Z [kpc], E0 [GeV])
  end_escape.txt[.gz]    particles leaving the galaxy (|z| > h_d or r > R_max)
  end_minenergy.txt[.gz] particles falling below E_min
  end_maxtime.txt[.gz]   particles reaching MaximumTime
  inputs/                the tables the simulation actually used
  run_info.json          all parameters, plus "timing", "lifetimes" and "output" blocks

Every particle ends in exactly one of the three end_* files, which gives exact
lifetimes without slowing the run down. Counting propagation steps directly would
need either a change to the C++ code or a Python module called on every step,
which would distort the very timing it is supposed to measure.
"""
import argparse
import gzip
import json
import os
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import config as cfg
import make_inputs

import crpropa as crp


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", type=int, help="index into config.all_runs() (overrides model/d0/fadv)")
    p.add_argument("--model", choices=list(cfg.MODELS), help="geometry model A, B or C (Table 1)")
    p.add_argument("--d0", choices=list(cfg.D0_VALUES), help="'low' = 2e28, 'high' = 6.6e28 cm^2/s")
    p.add_argument("--fadv", type=float, help="wind normalization f_adv; 0 = no advection")
    p.add_argument("-n", "--nparticles", type=int, default=cfg.N_PARTICLES)
    p.add_argument("--tmax", type=float, default=cfg.T_MAX_MYR,
                   help="MaximumTime in Myr (paper: 2500). Values >= 500 do not change the output.")
    p.add_argument("--seed", type=int, default=None, help="random seed (default: derived from run index)")
    p.add_argument("--outdir", required=True, type=Path,
                   help="base output directory (use local or scratch disk; "
                        "a run without advection can write several GB)")
    # --- numerics / timing options (defaults = paper setup) -------------------------
    p.add_argument("--dt-snapshot", type=float, default=cfg.DT_SNAPSHOT,
                   help=f"snapshot spacing in Myr (paper: {cfg.DT_SNAPSHOT}). The span "
                        f"{cfg.N_SNAPSHOTS * cfg.DT_SNAPSHOT:g} Myr is kept fixed, so the number of "
                        "snapshots changes. DEVIATES from Table 2 if changed; keep it well below the "
                        "shortest loss time in the fit range (~10 Myr at 6 GeV in the center).")
    p.add_argument("--no-gzip", action="store_true",
                   help="write plain text instead of .gz (gzip runs inside the same OpenMP "
                        "critical section as the writing and may serialize the threads)")
    p.add_argument("--no-output", action="store_true",
                   help="timing experiment: keep the snapshot observer (identical steps) but write "
                        "no snapshots; the end_* files are still written")
    p.add_argument("--no-tag", action="store_true",
                   help="do not append the non-default options to the run name (use only if you "
                        "deliberately want the analysis to pick up such a run)")
    a = p.parse_args(argv)
    if a.index is None and None in (a.model, a.d0, a.fadv):
        p.error("give either --index or all of --model, --d0, --fadv")
    span = cfg.N_SNAPSHOTS * cfg.DT_SNAPSHOT
    if abs(span / a.dt_snapshot - round(span / a.dt_snapshot)) > 1e-9:
        p.error(f"--dt-snapshot must divide the snapshot span of {span:g} Myr")
    return a


def sample_sources(n, rng):
    """
    Source positions [kpc] and energies [GeV] (numpy, double precision; see config.py).

    r:   inverse CDF of p(r) ~ Sigma(r), 0 <= r <= R_MAX
    phi: uniform
    z:   p(z) ~ exp(-z^2/h^2) = Gaussian with sigma = h/sqrt(2), truncated at |z| <= z_max
    E:   dN/dE ~ E^SIM_INDEX between E_MIN_INJ and E_MAX_INJ (reweighted in the analysis)
    """
    r_grid = np.arange(0.0, cfg.R_MAX + 0.5 * cfg.SOURCE_R_GRID, cfg.SOURCE_R_GRID)
    pdf = make_inputs.sigma_sfr(r_grid)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(r_grid))])
    r = np.interp(rng.random(n) * cdf[-1], cdf, r_grid)
    phi = rng.random(n) * 2 * np.pi

    z = np.empty(0)
    while z.size < n:  # truncated Gaussian by rejection (acceptance > 99.9 %)
        draw = rng.normal(0.0, cfg.Z_SOURCE_H / np.sqrt(2), 2 * n)
        z = np.concatenate([z, draw[np.abs(draw) <= cfg.Z_SOURCE_MAX]])
    z = z[:n]

    g = cfg.SIM_INDEX + 1
    lo, hi = cfg.E_MIN_INJ, cfg.E_MAX_INJ
    u = rng.random(n)
    E = lo * (hi / lo) ** u if g == 0 else (lo ** g + u * (hi ** g - lo ** g)) ** (1 / g)
    return r * np.cos(phi), r * np.sin(phi), z, E


def build_candidates(n, seed):
    """CandidateVector of electrons at t = 0 (burst injection, see observer below)."""
    rng = np.random.default_rng(seed)
    x, y, z, E = sample_sources(n, rng)
    cands = crp.CandidateVector()
    for xi, yi, zi, Ei in zip(x, y, z, E):
        # direction is irrelevant for SDE propagation but must be a unit vector
        state = crp.ParticleState(cfg.PARTICLE_ID, float(Ei) * crp.GeV,
                                  crp.Vector3d(float(xi), float(yi), float(zi)) * crp.kpc,
                                  crp.Random.instance().randVector())
        # CandidateVector holds ref_ptr<Candidate> and has no implicit conversion;
        # Referenced objects share their reference count with Python, so this is safe
        cands.push_back(crp.CandidateRefPtr(crp.Candidate(state)))
    return cands


def build_field(model, inputs):
    """
    B_rms(r, z) = B(r) exp(-|z| / h_b)  (Eq. 3).

    ModulatedTurbulentField needs a TurbulentField instance, but only its B_rms profile
    (getBrmsAtPosition) is used: by SynchrotronSelfCompton for the losses. The random
    field vectors are never used, because transport is described by the diffusion
    tensor (isotropic, below). [ASSUMPTION] A small 32^3 grid is therefore sufficient
    and only serves as a carrier; its size and spectrum have no influence on the result.
    """
    pc = crp.pc
    spectrum = crp.SimpleTurbulenceSpectrum(1 * crp.muG, 20 * pc, 100 * pc, 5.0 / 3.0)
    turb = crp.SimpleGridTurbulence(spectrum, crp.GridProperties(crp.Vector3d(0.0), 32, 5 * pc), 42)
    if cfg.MODELS[model]["h_b"] == "eq5":
        return crp.ModulatedTurbulentField(turb, str(inputs / "B_profile_modelC.dat"))
    return crp.ModulatedTurbulentField(turb, str(inputs / "B_profile.dat"), cfg.MODELS[model]["h_b"] * crp.kpc)


def omp_threads():
    """Number of OpenMP threads CRPropa will use (libgomp default: all usable cores)."""
    if os.environ.get("OMP_NUM_THREADS"):
        return int(os.environ["OMP_NUM_THREADS"].split(",")[0])
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count()


def cpu_seconds():
    """User + system CPU time of this process, summed over all its threads."""
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime


def make_output(path):
    """TextOutput with only the columns the analysis needs (keeps the files ~3x smaller)."""
    out = crp.TextOutput(str(path), crp.Output.Event3D)
    out.disableAll()
    for col in (crp.Output.TimeColumn, crp.Output.CurrentEnergyColumn,
                crp.Output.CurrentPositionColumn, crp.Output.SourceEnergyColumn):
        out.enable(col)
    out.setLengthScale(crp.kpc)
    out.setEnergyScale(crp.GeV)
    out.setTimeScale(crp.Myr)
    return out


def count_rows(path):
    """Number of data rows in a (gzipped) text output, streamed in 16 MB blocks."""
    opener = gzip.open if str(path).endswith(".gz") else open
    rows = 0
    with opener(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            rows += block.count(b"\n")
    header = 0
    with opener(path, "rt") as f:  # subtract the header ('#' lines at the top)
        for line in f:
            if not line.startswith("#"):
                break
            header += 1
    return rows - header


def load_ends(path):
    """End-of-life rows (T, E, X, Y, Z, E0) or an empty array if no particle ended this way."""
    if not path.exists() or path.stat().st_size == 0:
        return np.empty((0, 6))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "input contained no data" for empty gzip streams
        try:
            arr = np.loadtxt(path, comments="#", ndmin=2)
        except (ValueError, OSError, EOFError):
            return np.empty((0, 6))
    return arr if arr.size else np.empty((0, 6))


def lifetime_summary(outdir, ext, n_particles, span_myr):
    """
    Lifetimes from the end_* files. `alive_at_span_*` is the fraction of particles still
    alive at the end of the snapshot span: the part of the steady-state sum that the
    stacking truncates (unweighted, and weighted to the physical E^-2 injection).
    """
    ends = {k: load_ends(outdir / f"end_{k}{ext}") for k in ("escape", "minenergy", "maxtime")}
    # CRPropa runs every module in every step, so a particle that hits MaximumTime (or
    # E_min) and crosses the boundary in the same step is logged twice, with identical
    # rows. Drop such escape rows. (E0 alone cannot identify particles: it is printed
    # with 6 significant digits, so different particles can share it.)
    other = {tuple(r) for k in ("minenergy", "maxtime") for r in ends[k]}
    dup = np.array([tuple(r) in other for r in ends["escape"]], dtype=bool)
    ends["escape"] = ends["escape"][~dup] if len(dup) else ends["escape"]
    allends = np.vstack(list(ends.values()))
    T, E0 = allends[:, 0], allends[:, 5]
    w = E0 ** (cfg.INJ_INDEX - cfg.SIM_INDEX) if len(E0) else E0
    alive = T >= span_myr - 1e-6
    return {
        "n_logged": int(len(T)), "n_injected": n_particles, "n_double_logged_removed": int(dup.sum()),
        "n_escape": len(ends["escape"]), "n_minenergy": len(ends["minenergy"]), "n_maxtime": len(ends["maxtime"]),
        "particle_myr_total": float(T.sum()),
        "particle_myr_within_span": float(np.minimum(T, span_myr).sum()),
        "mean_myr": float(T.mean()) if len(T) else None,
        "median_myr": float(np.median(T)) if len(T) else None,
        "p90_myr": float(np.percentile(T, 90)) if len(T) else None,
        "alive_at_span_unweighted": float(alive.mean()) if len(T) else None,
        "alive_at_span_E-2_weighted": float(w[alive].sum() / w.sum()) if len(T) else None,
    }


def run(model, d0_key, f_adv, n_particles, tmax_myr, seed, outbase,
        dt_snapshot=cfg.DT_SNAPSHOT, gzip_output=True, write_snapshots=True, tag=None):
    timing = {}
    t_start = time.perf_counter()
    span = cfg.N_SNAPSHOTS * cfg.DT_SNAPSHOT
    n_snap = int(round(span / dt_snapshot))
    if tag is None:  # mark non-default numerics in the run name
        tag = ("" if dt_snapshot == cfg.DT_SNAPSHOT else f"_dt{dt_snapshot:g}") \
            + ("" if gzip_output else "_nogz") + ("" if write_snapshots else "_noout")
    name = cfg.run_name(model, d0_key, f_adv, tag)
    outdir = Path(outbase) / name
    ext = ".txt.gz" if gzip_output else ".txt"
    inputs = make_inputs.write_inputs(outdir / "inputs")
    crp.Random.seedThreads(seed)

    sim = crp.ModuleList()
    sim.setShowProgress(True)

    # --- transport: isotropic, energy-independent diffusion (+ wind) ----------------
    # QLTDiffusion(epsilon=1, kappa0=D0, alpha=0): D_par = D_perp = D0 for all energies.
    # With epsilon = 1 the direction of the guiding field is irrelevant, so a uniform
    # field is used only to define the (arbitrary) local frame.             [PAPER 2.4]
    D0 = cfg.D0_VALUES[d0_key] * crp.cm ** 2 / crp.sec
    tensor = crp.QLTDiffusion(1.0, D0, 0.0)
    guide = crp.UniformMagneticField(crp.Vector3d(1, 0, 0) * crp.muG)
    if f_adv > 0:
        wind = crp.AdvectionFieldFromList(str(inputs / "wind_fadv1.dat"), f_adv)  # [PAPER Eq. 4, A.1]
        sde = crp.DiffusionSDE(guide, wind, tensor)
    else:
        sde = crp.DiffusionSDE(guide, tensor)
    sde.setMinimumStep(cfg.STEP_MIN_PC * crp.pc)       # [PAPER Table 2]
    sde.setMaximumStep(cfg.STEP_MAX_KPC * crp.kpc)
    # NOTE: with the uniform guide field the step grows by 4x per step up to the maximum
    # step, i.e. 10 kpc / c = 33 kyr of particle time; the snapshot observer shortens
    # steps to land on every snapshot time.
    sim.add(sde)

    # --- continuous synchrotron + inverse Compton losses, Eq. (2) ------------------
    field = build_field(model, inputs)
    u_rad = cfg.U_RAD * crp.eV / crp.ccm   # see config.py
    sim.add(crp.SynchrotronSelfCompton(field, u_rad))

    # --- snapshots for the stationary solution ------------------------------------
    # All pseudo-particles start at t = 0 (burst injection). Stacking all snapshots
    # equals the steady state of a constant source (Merten et al. 2017).  [PAPER 2.6]
    obs = crp.Observer()
    obs.add(crp.ObserverTimeEvolution(0.0, dt_snapshot * crp.Myr, n_snap))
    obs.setDeactivateOnDetection(False)
    outputs = []
    if write_snapshots:
        out = make_output(outdir / f"electrons{ext}")
        obs.onDetection(out)
        outputs.append(out)
    sim.add(obs)

    # --- break conditions (every rejected particle is logged with its end time) -----
    emin = crp.MinimumEnergy(cfg.E_MIN_BREAK * crp.GeV)   # [PAPER Table 2]
    tmaxc = crp.MaximumTime(tmax_myr * crp.Myr)
    for cond, label in ((emin, "minenergy"), (tmaxc, "maxtime")):
        o = make_output(outdir / f"end_{label}{ext}")
        cond.onReject(o)
        outputs.append(o)
        sim.add(cond)

    # --- escape: |z| > h_d(r) or r > R_max -----------------------------------------
    # One module for all models (constant h_d for A/B, Eq. 5 for C).  [PAPER 2.5, Table 1]
    esc = crp.Observer()
    esc.add(crp.ObserverScaleHeight(cfg.R_MAX * crp.kpc, str(inputs / f"escape_height_model{model}.dat")))
    esc.setDeactivateOnDetection(True)
    bout = make_output(outdir / f"end_escape{ext}")
    esc.onDetection(bout)
    outputs.append(bout)
    sim.add(esc)

    threads = omp_threads()
    info = dict(run=name, model=model, d0_cm2_s=cfg.D0_VALUES[d0_key], f_adv=f_adv,
                u_rad_passed=u_rad, n_particles=n_particles, tmax_myr=tmax_myr, seed=seed,
                n_snapshots=n_snap, dt_snapshot_myr=dt_snapshot, span_myr=span,
                deviates_from_paper_numerics=(dt_snapshot != cfg.DT_SNAPSHOT),
                gzip=gzip_output, snapshots_written=write_snapshots,
                sim_index=cfg.SIM_INDEX, inj_index=cfg.INJ_INDEX,
                e_inj_gev=[cfg.E_MIN_INJ, cfg.E_MAX_INJ],
                z_source_h_kpc=cfg.Z_SOURCE_H, z_source_max_kpc=cfg.Z_SOURCE_MAX,
                omp_threads=threads, omp_num_threads_env=os.environ.get("OMP_NUM_THREADS"),
                host=os.uname().nodename, crpropa=crp.__file__)
    (outdir / "run_info.json").write_text(json.dumps(info, indent=2))
    print(sim)
    timing["setup_s"] = time.perf_counter() - t_start

    t0 = time.perf_counter()
    candidates = build_candidates(n_particles, seed)  # keep a reference during the run
    timing["build_candidates_s"] = time.perf_counter() - t0

    cpu0, t0 = cpu_seconds(), time.perf_counter()
    sim.run(candidates, True)
    timing["run_wall_s"] = time.perf_counter() - t0
    timing["run_cpu_s"] = cpu_seconds() - cpu0

    t0 = time.perf_counter()
    for o in outputs:
        o.close()
    timing["close_s"] = time.perf_counter() - t0

    # --- timing summary ------------------------------------------------------------
    # core_h = what a cluster bills (wall time x reserved cores); cpu_h = time the
    # threads actually computed. utilization << 1 means threads were waiting, e.g. on
    # the OpenMP critical section around writing output.
    life = lifetime_summary(outdir, ext, n_particles, span)
    wall, cpu = timing["run_wall_s"], timing["run_cpu_s"]
    timing.update({
        "omp_threads": threads,
        "cpu_utilization": cpu / (wall * threads) if wall > 0 else None,
        "wall_per_particle_s": wall / n_particles,
        "cpu_per_particle_s": cpu / n_particles,
        "core_us_per_particle_myr": wall * threads / life["particle_myr_total"] * 1e6 if life["particle_myr_total"] else None,
        "extrapolated_core_h_1e5": wall * threads / n_particles * 1e5 / 3600,
        "extrapolated_cpu_h_1e5": cpu / n_particles * 1e5 / 3600,
        "total_wall_s": time.perf_counter() - t_start,
    })
    output = {}
    for f in sorted(outdir.glob("*.txt*")):
        output[f.name] = {"bytes": f.stat().st_size}
    if write_snapshots:
        snap = outdir / f"electrons{ext}"
        t0 = time.perf_counter()
        output[snap.name]["rows"] = count_rows(snap)
        timing["count_rows_s"] = time.perf_counter() - t0
        if life["particle_myr_within_span"]:
            output[snap.name]["rows_per_particle_myr"] = output[snap.name]["rows"] / life["particle_myr_within_span"]
        output["extrapolated_snapshot_bytes_1e5"] = output[snap.name]["bytes"] / n_particles * 1e5
    info.update(timing=timing, lifetimes=life, output=output)
    (outdir / "run_info.json").write_text(json.dumps(info, indent=2))

    print(f"done: {name}")
    print(f"  wall {wall / 60:.1f} min on {threads} threads, CPU utilization {timing['cpu_utilization']:.2f}")
    print(f"  extrapolated to 1e5 particles: {timing['extrapolated_core_h_1e5']:.1f} core-h "
          f"({timing['extrapolated_cpu_h_1e5']:.1f} CPU-h)")
    print(f"  lifetimes: mean {life['mean_myr']:.1f} Myr, median {life['median_myr']:.1f} Myr; "
          f"alive at {span:g} Myr: {life['alive_at_span_unweighted']:.3f} "
          f"(E^-2 weighted {life['alive_at_span_E-2_weighted']:.3f})")
    if life["n_logged"] != n_particles:
        print(f"  WARNING: {life['n_logged']} end-of-life entries for {n_particles} particles")


def main(argv=None):
    a = parse_args(argv)
    if a.index is not None:
        _, model, d0, fadv = cfg.all_runs()[a.index]
        seed = a.seed if a.seed is not None else 1000 + a.index
    else:
        model, d0, fadv = a.model, a.d0, a.fadv
        seed = a.seed if a.seed is not None else 12345
    run(model, d0, fadv, a.nparticles, a.tmax, seed, a.outdir,
        dt_snapshot=a.dt_snapshot, gzip_output=not a.no_gzip, write_snapshots=not a.no_output,
        tag="" if a.no_tag else None)


if __name__ == "__main__":
    sys.exit(main())
