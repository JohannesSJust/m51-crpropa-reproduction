# M51 cosmic-ray electron transport: Figs. 2 and 3

Reproduction of Figs. 2 and 3 of Dörner, Reichherzer, Becker Tjus & Heesen 2023, *Cosmic-ray electron transport in the galaxy M 51*, A&A 669, A111. It is built only from the paper and the public `m51` branch of CRPropa ([github.com/JulienDoerner/CRPropa3](https://github.com/JulienDoerner/CRPropa3/tree/m51), commit `66d52317`).

The simulations use the branch's modules: energy losses with `SynchrotronSelfCompton(field, 1*eV/ccm)`, and source radii distributed as in `SourceRadiusFromSFR`, p(r) ∝ Σ_SFR(r). All parameters and assumptions are in `simulation/config.py`.

The simulations run in a container with the `m51` CRPropa build. The analysis runs on the host with standard Python packages.

## 1. Simulations (container)

The 18 runs are already in `runs/branch/`, with their cached spectra (`spectra.npz`). Rerunning them is optional; skip to step 2 to make the plots.

```
docker run --rm -v "$PWD":/work -w /work/simulation ghcr.io/johannessjust/crpropa3-m51:latest \
  ./run_all.sh /work/runs/branch --tmax 500
rm runs/branch/*/spectra.npz
```

- `:latest` is built for arm64 (Apple Silicon). The runs in this repository were made with it (`sha256:28ba11f26c25f6f8250a10337a392fd0b2aa8c17dfca049d3949f84fb2831eee`). On Intel/AMD machines, use `:amd64`, built from the same recipe.
- The full set takes about 20 min on 8 cores and writes about 4 GB of snapshot files (`electrons.txt.gz`). These files are not included in the repository.
- `--tmax 500` stops each particle after the last snapshot at 500 Myr. The output is the same as with the paper's 2.5 Gyr.
- Delete the cached `spectra.npz` after a rerun, so the analysis reads the new snapshots.

## 2. Analysis and plots (host)

```
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cd analysis
jupyter nbconvert --to notebook --execute m51_analysis_branch.ipynb --output m51_analysis_branch_executed.ipynb
```

With the cached spectra this takes seconds. The figures are written to `analysis/figures_branch/`: `fig2_branch_column.pdf` and `fig3_branch_column.pdf`, plus the input profiles and a z-selection diagnostic. Tested with Python 3.14.

## Contents

```
data/         values read from the paper's figures (extract_from_paper.py; needs pymupdf and the paper PDF)
simulation/   config.py (all parameters), make_inputs.py, run_m51.py (one run), run_all.sh (all 18)
analysis/     m51tools.py, paper_style.py, m51_analysis_branch.ipynb, figures_branch/
runs/branch/  one folder per run: inputs/, end_*.txt.gz, run_info.json, spectra.npz
```

## License

- **Code** (`simulation/`, `analysis/` except `figures_branch/`, `data/extract_from_paper.py`): GNU General Public License v3.0, see `LICENSE`.
- **Data and figures** (`data/*.dat`, `runs/`, `analysis/figures_branch/`): CC BY 4.0, see `LICENSE-data`. The values in `data/*.dat` were read from the figures of Dörner et al. 2023; please cite that paper as well.
- **Container images:** they contain CRPropa (GPL-3.0; [github.com/JulienDoerner/CRPropa3](https://github.com/JulienDoerner/CRPropa3/tree/m51), branch `m51`, commit `66d52317`). Its source and license are included in the image under `/opt/CRPropa3`. The Ubuntu packages in the image are under their own licenses.
