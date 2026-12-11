"""
Exact layout of Figs. 2 and 3 of Doerner et al. 2023 (A&A 669, A111).

All numbers below were measured from the vector graphics of the published PDF
(page 4, PyMuPDF `get_drawings` / `get_text`), in PDF points of the printed page:
axes frames, legend frames, font sizes, marker sizes and line widths.

The figures are matplotlib figures with default style, printed scaled down:
tick labels appear at 8.77 pt (Fig. 2) and 7.85 pt (Fig. 3), i.e. 10 pt scaled by
0.877 and 0.785. Marker sizes (6 pt), line widths (1.5 pt), title size (12 pt) and
legend font (10 pt) all scale by the same factors, so we rebuild each figure at its
original (unscaled) size with matplotlib defaults and place the axes and the legend
at the measured positions. Saved without bbox_inches="tight", so the canvas is fixed.

Measured style (both figures, unless noted):
  - two panels, D0 = 2e28 (left) and 6.6e28 cm^2/s (right), shared y-axis
  - x: 0-15 kpc, ticks every 2.5; y: 1.8-3.6 (Fig. 2) / 1.9-3.6 (Fig. 3), ticks every 0.2
  - dotted grey line at r = 13.5 kpc; observed points beyond it in grey ('x')
  - data: black 'x' with error bars
  - Fig. 2: open markers (A '^', B 'd', C 'o'); blue = with advection, green = without;
    figure legend above, 3 columns: line handles for the colors, grey filled markers for the models
  - Fig. 3: filled markers, tab colors (A C0, B C1, C C2); low D0: A '<', B 'd', C 'o';
    high D0: A 'x', B 'p', C '*'; figure legend above, 4 columns, errorbar handles
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

import config as cfg

# Page geometry [pt] of the printed figures. canvas = region we rebuild (contains all
# labels; for both figures the legend is centered on it, as in the originals).
GEOM = {
    "fig2": dict(scale=0.87697,
                 canvas=(50.40, 79.20, 555.50, 358.00),
                 axes=((113.49, 133.98, 291.43, 324.67), (327.02, 133.98, 504.97, 324.67)),
                 legend=(169.4, 83.6, 436.5, 111.9), ncol=3, ylim=(1.8, 3.6),
                 title="$D_0 = {v}$ cm$^2$/s"),
    "fig3": dict(scale=0.78541,
                 canvas=(72.65, 409.90, 522.65, 667.00),
                 axes=((109.48, 470.21, 296.38, 637.03), (319.75, 470.21, 506.65, 637.03)),
                 legend=(94.6, 413.8, 500.7, 442.9), ncol=4, ylim=(1.9, 3.6),
                 title="$D_0 = {v}$cm$^2$/s"),   # no space before the unit in Fig. 3
}
D0_TEX = {"low": "2\\cdot10^{28}", "high": "6.6\\cdot10^{28}"}

# Fig. 2 styles
FIG2_COLOR = {True: "b", False: "g"}           # with / without advection: (0,0,1), (0,0.5,0)
FIG2_MARKER = {"A": "^", "B": "d", "C": "o"}
# Fig. 3 styles
FIG3_COLOR = {"A": "C0", "B": "C1", "C": "C2"}
FIG3_MARKER = {("A", "low"): "<", ("B", "low"): "d", ("C", "low"): "o",
               ("A", "high"): "x", ("B", "high"): "p", ("C", "high"): "*"}

OUTER_FILE = cfg.DATA_DIR / "paper_fig2_cre_index_obs_outer.dat"


def _frac(rect, canvas):
    x0, y0, x1, y1 = canvas
    return [(rect[0] - x0) / (x1 - x0), (y1 - rect[3]) / (y1 - y0),
            (rect[2] - rect[0]) / (x1 - x0), (rect[3] - rect[1]) / (y1 - y0)]


def _canvas(name):
    """
    Canvas in page pt, enlarged to a figure size that is a multiple of 0.25 in.
    matplotlib truncates the figure size to whole pixels (figure.dpi), which would
    shift everything by up to 1 px; multiples of 0.25 in are exact for any integer dpi
    divisible by 4 and exact in binary floating point. Enlarged symmetrically in x
    (keeps the legend centered), downward in y.
    """
    g = GEOM[name]
    s, (x0, y0, x1, y1) = g["scale"], g["canvas"]
    w = np.ceil((x1 - x0) / s / 72 * 4) / 4
    h = np.ceil((y1 - y0) / s / 72 * 4) / 4
    cx = 0.5 * (x0 + x1)
    return (w, h), (cx - 0.5 * w * 72 * s, y0, cx + 0.5 * w * 72 * s, y0 + h * 72 * s)


def figure(name, ylim=None, ylabel="CRE index $\\alpha$", r_max=cfg.R_ANALYSIS_MAX):
    """
    Empty figure with the paper's layout. name: 'fig2' or 'fig3'.
    Returns fig, {'low': ax_left, 'high': ax_right}. `ylim` overrides the paper's
    y-range (e.g. for residual plots); the y tick spacing stays 0.2.
    """
    g = GEOM[name]
    size, cv = _canvas(name)
    fig = plt.figure(figsize=size)
    ax_l = fig.add_axes(_frac(g["axes"][0], cv))
    ax_r = fig.add_axes(_frac(g["axes"][1], cv), sharey=ax_l)
    ax_r.tick_params(labelleft=False)
    axes = {"low": ax_l, "high": ax_r}
    for d0, ax in axes.items():
        ax.set_title(g["title"].format(v=D0_TEX[d0]))
        ax.set_xlim(0, 15)
        ax.xaxis.set_major_locator(MultipleLocator(2.5))
        ax.set_xlabel("$r_\\mathrm{gc}$ [kpc]")
        ax.axvline(r_max, color="grey", ls=":")
    ax_l.yaxis.set_major_locator(MultipleLocator(0.2))
    ax_l.set_ylim(*(ylim or g["ylim"]))
    ax_l.set_ylabel(ylabel)
    fig._paper_name = name
    return fig, axes


def plot_data(ax, obs, outer=True):
    """Observed indices as in the paper (black 'x'); grey points beyond 13.5 kpc."""
    h = ax.errorbar(obs.r, obs.alpha, obs.err, fmt="x", color="k")
    if outer and OUTER_FILE.exists():
        d = np.loadtxt(OUTER_FILE, ndmin=2)
        ax.errorbar(d[:, 0], d[:, 1], 0.5 * (d[:, 2] + d[:, 3]), fmt="x", color="grey")
    return h


def plot_sim(ax, r, a, e, figname, model, d0, f_adv):
    """One simulated index profile in the paper's style for this figure and run."""
    m = np.isfinite(a)
    r, a, e = np.asarray(r)[m], np.asarray(a)[m], np.asarray(e)[m]
    if figname == "fig2":
        c = FIG2_COLOR[f_adv != 0]
        return ax.errorbar(r, a, e, ls="", marker=FIG2_MARKER[model], color=c, mfc="none")
    return ax.errorbar(r, a, e, ls="", marker=FIG3_MARKER[(model, d0)], color=FIG3_COLOR[model])


def fadv_tex(f):
    """f_adv as printed in the Fig. 3 legend: 0.4 -> '0.4', 1e-3 -> '10^{-3}'."""
    if 0 < f < 0.1 and np.isclose(np.log10(f), round(np.log10(f))):
        return f"10^{{{round(np.log10(f))}}}"
    return f"{f:g}"


def fig3_label(model, f_adv):
    return f"mod {model} $f_\\mathrm{{adv}} = {fadv_tex(f_adv)}$"


def _legend(fig, handles, labels):
    g = GEOM[fig._paper_name]
    cv, lg = _canvas(fig._paper_name)[1], g["legend"]
    anchor = (((lg[0] + lg[2]) / 2 - cv[0]) / (cv[2] - cv[0]), (cv[3] - lg[1]) / (cv[3] - cv[1]))
    return fig.legend(handles, labels, ncol=g["ncol"], loc="upper center",
                      bbox_to_anchor=anchor, borderaxespad=0)


def fig2_legend(fig, data_handle=None):
    """Fig. 2 legend: colors = advection, grey markers = models, then data (if given)."""
    h = [Line2D([], [], color=FIG2_COLOR[True]), Line2D([], [], color=FIG2_COLOR[False])]
    h += [Line2D([], [], ls="", marker=FIG2_MARKER[m], color="grey") for m in cfg.MODELS]
    lab = ["with advection", "without advection"] + [f"model {m}" for m in cfg.MODELS]
    if data_handle is not None:
        h.append(data_handle); lab.append("data")
    return _legend(fig, h, lab)


def fig3_legend(fig, entries):
    """Fig. 3 legend from [(handle, label)], in the paper's order:
    low-D0 runs A, B, C, data, then high-D0 runs A, B, C (4 columns, filled column-wise).
    An entry None leaves its slot empty (e.g. no data in residual plots), so that all
    other entries keep the paper's positions."""
    blank = (Line2D([], [], ls="none"), "")
    entries = [blank if e is None else e for e in entries]
    return _legend(fig, [e[0] for e in entries], [e[1] for e in entries])


def save(fig, path):
    fig.savefig(path)          # fixed canvas: no bbox_inches="tight"
