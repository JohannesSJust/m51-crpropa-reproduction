"""
Extract the numerical input data for the M51 reproduction directly from the
paper PDF (Dörner et al. 2023, A&A 669, A111).

The figures in the published PDF are vector graphics, so marker positions and
error bars are stored as exact drawing coordinates. We read those coordinates
and convert them to data units using the axis tick marks/labels of each panel.
This is exact up to the plotting precision of the PDF (~0.01 pt), i.e. much
better than manual digitization.

Extracted quantities (written next to this script):
  paper_fig1_B_profile.dat      r_gc [kpc], B_rms [muG], lower/upper error [muG]
  paper_fig1_SFRD_profile.dat   r_gc [kpc], Sigma_SFR [Msun/yr/kpc^2], lower/upper error
  paper_fig2_cre_index_obs.dat  r_gc [kpc], CRE index alpha, lower/upper error

Usage:
  python extract_from_paper.py /path/to/M_51_electron_transport.pdf

Requires: pymupdf (pip install pymupdf)
"""
import sys
from pathlib import Path

import numpy as np
import pymupdf

OUTDIR = Path(__file__).resolve().parent

# Colors used in the figures (matplotlib default "tab" colors and black)
BLUE = (0.122, 0.467, 0.706)
ORANGE = (1.0, 0.498, 0.055)
BLACK = (0.0, 0.0, 0.0)
PURE_BLUE = (0.0, 0.0, 1.0)     # Fig. 2: with advection
DARK_GREEN = (0.0, 0.5, 0.0)    # Fig. 2: without advection
TAB_GREEN = (0.173, 0.627, 0.173)  # Fig. 3: model C
GREY = (0.502, 0.502, 0.502)     # Figs. 2/3: observed points beyond 13.5 kpc


def same_color(c1, c2, tol=2e-3):
    return c1 is not None and all(abs(a - b) < tol for a, b in zip(c1, c2))


def numeric_labels(page, clip):
    """All text spans inside `clip` that parse as a number: [(value, bbox)]."""
    out = []
    for block in page.get_text("dict", clip=clip)["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                txt = span["text"].strip().replace("−", "-")
                try:
                    out.append((float(txt), pymupdf.Rect(span["bbox"])))
                except ValueError:
                    pass
    return out


def short_lines(drawings, clip, max_len=4.0):
    """Short straight line segments (tick marks) inside `clip`: [(p0, p1, color)]."""
    ticks = []
    for d in drawings:
        if len(d["items"]) != 1 or d["items"][0][0] != "l":
            continue
        p0, p1 = d["items"][0][1], d["items"][0][2]
        if not (clip.contains(p0) and clip.contains(p1)):
            continue
        if 0 < abs(p1 - p0) <= max_len:
            ticks.append((p0, p1, d.get("color")))
    return ticks


def calibrate(labels, ticks, axis, tick_color=None):
    """
    Linear map page-coordinate -> data value for one axis.

    Each numeric tick label is matched to the closest tick mark of the correct
    orientation (vertical ticks for the x-axis, horizontal ticks for the y-axis).
    Falls back to the label center if no tick mark is found.
    """
    pos, val = [], []
    for v, bb in labels:
        center = (bb.x0 + bb.x1) / 2 if axis == "x" else (bb.y0 + bb.y1) / 2
        best = None
        for p0, p1, col in ticks:
            if tick_color is not None and not same_color(col, tick_color):
                continue
            if axis == "x" and abs(p0.x - p1.x) < 1e-3:      # vertical tick
                coord, dist = p0.x, abs(p0.x - center) + abs(p0.y - bb.y0)
            elif axis == "y" and abs(p0.y - p1.y) < 1e-3:    # horizontal tick
                coord, dist = p0.y, abs(p0.y - center) + min(abs(p0.x - bb.x1), abs(p0.x - bb.x0))
            else:
                continue
            if dist < 12 and (best is None or dist < best[1]):
                best = (coord, dist)
        pos.append(best[0] if best else center)
        val.append(v)
    a, b = np.polyfit(pos, val, 1)
    resid = np.max(np.abs(np.polyval([a, b], pos) - np.array(val)))
    return (lambda c: a * np.asarray(c) + b), resid


def markers(drawings, clip, color, n_items):
    """
    Centers of marker paths with a given color and number of path items. Filled markers
    match on the fill color, open markers (no fill, e.g. Fig. 2) on the stroke color.
    The bounding-box center equals the data point for all symmetric matplotlib markers;
    for pentagons/stars it is off by <0.3 pt (<0.005 in the CRE index).
    """
    pts = []
    for d in drawings:
        r = d["rect"]
        if not clip.contains(r) or len(d["items"]) != n_items:
            continue
        col = d.get("fill") if d.get("fill") is not None else d.get("color")
        if same_color(col, color) and 1 < r.width < 8 and r.height < 8:
            pts.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    return sorted(set((round(x, 3), round(y, 3)) for x, y in pts))


def errorbars(drawings, clip, color, min_width=0.8):
    """Vertical error-bar lines (stroke width >= min_width): [(x, y_top, y_bottom)]."""
    bars = []
    for d in drawings:
        if len(d["items"]) != 1 or d["items"][0][0] != "l" or d.get("fill") is not None:
            continue
        if not same_color(d.get("color"), color) or (d.get("width") or 0) < min_width:
            continue
        p0, p1 = d["items"][0][1], d["items"][0][2]
        if abs(p0.x - p1.x) < 1e-3 and clip.contains(p0) and clip.contains(p1):
            bars.append((p0.x, min(p0.y, p1.y), max(p0.y, p1.y)))
    return bars


def series(drawings, clip, color, n_items, fx, fy):
    """Marker values with asymmetric errors from matching error bars."""
    bars = errorbars(drawings, clip, color)
    rows = []
    for x, y in markers(drawings, clip, color, n_items):
        match = [b for b in bars if abs(b[0] - x) < 0.3 and b[1] - 0.5 <= y <= b[2] + 0.5]
        val = float(fy(y))
        if match:
            _, ytop, ybot = match[0]
            lo, hi = val - float(fy(ybot)), float(fy(ytop)) - val
        else:
            lo = hi = 0.0  # no error bar drawn (error smaller than the marker)
        rows.append((float(fx(x)), val, lo, hi))
    return np.array(sorted(rows))


def write(name, arr, header):
    path = OUTDIR / name
    np.savetxt(path, arr, fmt="%.5g", header=header)  # 5 significant digits (PDF precision)
    print(f"wrote {path.name}: {len(arr)} rows")


def main(pdf_path):
    doc = pymupdf.open(pdf_path)

    # ---------------- Fig. 1 (page 2): B_rms and SFRD radial profiles ----------
    page = doc[1]
    dr = page.get_drawings()
    axes = pymupdf.Rect(329.0, 83.0, 528.0, 212.5)          # plot frame of Fig. 1
    full = pymupdf.Rect(300, 75, 560, 235)                  # frame + tick labels
    ticks = short_lines(dr, full)
    lab = numeric_labels(page, full)
    xlab = [l for l in lab if l[1].y0 > axes.y1]                       # below frame
    ylab_l = [l for l in lab if l[1].x1 < axes.x0 and l[1].y0 < axes.y1]  # left: B
    # right: SFRD; only the tick-label column directly next to the frame (the axis
    # title contains superscripts "1"/"2" that would otherwise parse as numbers)
    ylab_r = [l for l in lab if axes.x1 < l[1].x0 < axes.x1 + 6 and l[1].y0 < axes.y1]
    fx, rx = calibrate(xlab, ticks, "x")
    # left axis ticks are drawn in blue (B), right axis ticks in orange (SFRD)
    fyB, rB = calibrate(ylab_l, ticks, "y", tick_color=BLUE)
    fyS, rS = calibrate(ylab_r, ticks, "y", tick_color=ORANGE)
    print(f"Fig.1 calibration residuals: x {rx:.2e}, B {rB:.2e}, SFRD {rS:.2e}")

    clip = pymupdf.Rect(axes.x0 - 1, axes.y0 - 1, axes.x1 + 1, axes.y1 + 1)
    # blue circles (8 Bezier items) = B_rms, orange diamonds (4 line items) = SFRD
    B = series(dr, clip, BLUE, 8, fx, fyB)
    S = series(dr, clip, ORANGE, 4, fx, fyS)
    write("paper_fig1_B_profile.dat", B,
          "Extracted from Fig. 1 of Doerner et al. 2023 (data: Heesen et al. 2019, 2022)\n"
          "r_gc[kpc] B_rms[muG] err_low[muG] err_high[muG]")
    write("paper_fig1_SFRD_profile.dat", S,
          "Extracted from Fig. 1 of Doerner et al. 2023 (data: Heesen et al. 2019, 2022)\n"
          "r_gc[kpc] Sigma_SFR[Msun/yr/kpc^2] err_low err_high")

    # ---------------- Fig. 2 (page 4): observed CRE spectral index -------------
    # The same data points are shown in Figs. 2 and 3; we use the left panel of Fig. 2.
    page = doc[3]
    dr = page.get_drawings()
    full = pymupdf.Rect(30, 95, 300, 345)
    frame = [d for d in dr if same_color(d.get("color"), BLACK) and len(d["items"]) == 1
             and d["items"][0][0] == "l" and full.contains(d["rect"]) and
             max(d["rect"].width, d["rect"].height) > 100]
    xs = [d["rect"].x0 for d in frame if d["rect"].width < 1] + [d["rect"].x1 for d in frame if d["rect"].width < 1]
    ys = [d["rect"].y0 for d in frame if d["rect"].height < 1]
    axes = pymupdf.Rect(min(xs), min(ys), max(xs), max(ys))
    ticks = short_lines(dr, full)
    lab = numeric_labels(page, full)
    xlab = [l for l in lab if l[1].y0 > axes.y1]
    ylab = [l for l in lab if l[1].x1 < axes.x0]
    fx, rx = calibrate(xlab, ticks, "x")
    fy, ry = calibrate(ylab, ticks, "y")
    print(f"Fig.2 axes {axes}; calibration residuals: x {rx:.2e}, y {ry:.2e}")

    clip = pymupdf.Rect(axes.x0 - 1, axes.y0 - 1, axes.x1 + 1, axes.y1 + 1)
    # black 'x' markers are drawn as one path with 2 line items
    D = series(dr, clip, BLACK, 2, fx, fy)
    write("paper_fig2_cre_index_obs.dat", D,
          "Extracted from Fig. 2 (left) of Doerner et al. 2023 (data: Heesen et al. 2019)\n"
          "Only points inside the analysis range (r_gc < 13.5 kpc); the grey points beyond 13.5 kpc\n"
          "are excluded from the analysis and stored in paper_fig2_cre_index_obs_outer.dat.\n"
          "ASSUMPTION: the drawn error bars are treated as 1 sigma (not stated in the paper).\n"
          "r_gc[kpc] alpha err_low err_high")

    # grey 'x' markers beyond the dotted 13.5 kpc line: observed points outside the
    # analysis range. They are clipped by the axes in the paper, but the PDF keeps the
    # full paths (incl. the one beyond 15 kpc), so they can be read off like the others.
    # Used only to draw the figures like the paper; never used in fits or chi^2.
    outer = pymupdf.Rect(axes.x0, 60, axes.x1 + 20, axes.y1)
    G = series(dr, outer, GREY, 2, fx, fy)
    write("paper_fig2_cre_index_obs_outer.dat", G,
          "Extracted from Fig. 2 (left) of Doerner et al. 2023: grey points beyond r_gc = 13.5 kpc\n"
          "(outside the plotted y-range in the paper; for plotting only, not used in the analysis)\n"
          "The point at 15.5 kpc lies beyond the plotted x-range (invisible in the paper); its\n"
          "error-bar path does not enclose its marker, so its error is not recoverable (written as 0).\n"
          "r_gc[kpc] alpha err_low err_high")

    extract_sim_points(doc[3])


def panel_axes(drawings, region):
    """Plot frame of one panel: bounding box of the long black frame lines inside `region`."""
    frame = [d for d in drawings if same_color(d.get("color"), BLACK) and len(d["items"]) == 1
             and d["items"][0][0] == "l" and region.contains(d["rect"])
             and max(d["rect"].width, d["rect"].height) > 100]
    xs = [d["rect"].x0 for d in frame] + [d["rect"].x1 for d in frame]
    ys = [d["rect"].y0 for d in frame] + [d["rect"].y1 for d in frame]
    return pymupdf.Rect(min(xs), min(ys), max(xs), max(ys))


def extract_sim_points(page):
    """
    Simulated CRE indices of the paper itself (Figs. 2 and 3), used only to compare the
    reproduction with the published results. Series are identified by color and marker
    shape (number of path items) as given in the figure legends.
    """
    dr = page.get_drawings()
    regions = {  # (figure, panel): search region on page 4
        ("fig2", "low"): pymupdf.Rect(30, 95, 297, 345), ("fig2", "high"): pymupdf.Rect(297, 95, 570, 345),
        ("fig3", "low"): pymupdf.Rect(30, 440, 297, 690), ("fig3", "high"): pymupdf.Rect(297, 440, 570, 690),
    }
    # (color, path items) -> (model, f_adv); f_adv = 0 means without advection
    series_def = {
        "fig2": {(PURE_BLUE, 3): ("A", 1.0), (PURE_BLUE, 4): ("B", 1.0), (PURE_BLUE, 8): ("C", 1.0),
                 (DARK_GREEN, 3): ("A", 0.0), (DARK_GREEN, 4): ("B", 0.0), (DARK_GREEN, 8): ("C", 0.0)},
        ("fig3", "low"): {(BLUE, 3): ("A", 0.4), (ORANGE, 4): ("B", 0.2), (TAB_GREEN, 8): ("C", 0.2)},
        ("fig3", "high"): {(BLUE, 2): ("A", 0.3), (ORANGE, 5): ("B", 1e-3), (TAB_GREEN, 10): ("C", 1e-2)},
    }
    rows = []
    for fig in ("fig2", "fig3"):
        left = regions[(fig, "low")]
        ax_l = panel_axes(dr, left)
        ticks_l = short_lines(dr, left)
        lab_l = numeric_labels(page, left)
        # tick labels only from a narrow band next to the axis (the regions also contain
        # caption/body text with numbers such as "Fig. 3." or "3. Results")
        fy, ry = calibrate([l for l in lab_l if ax_l.x0 - 25 < l[1].x1 <= ax_l.x0 and
                            ax_l.y0 - 8 < l[1].y0 < ax_l.y1], ticks_l, "y")
        for panel in ("low", "high"):
            reg = regions[(fig, panel)]
            ax = panel_axes(dr, reg)
            lab = numeric_labels(page, reg)
            fx, rx = calibrate([l for l in lab if ax.y1 <= l[1].y0 < ax.y1 + 15 and
                                ax.x0 - 10 < l[1].x0 < ax.x1 + 10], short_lines(dr, reg), "x")
            # right panels share the y axis with the left panels (sharey): same frame height
            assert abs(ax.y0 - ax_l.y0) < 0.5 and abs(ax.y1 - ax_l.y1) < 0.5, "panels not aligned"
            print(f"{fig} {panel}: axes {ax}, calibration residuals x {rx:.1e}, y {ry:.1e}")
            clip = pymupdf.Rect(ax.x0 - 1, ax.y0 - 1, ax.x1 + 1, ax.y1 + 1)
            sdef = series_def[fig] if fig == "fig2" else series_def[(fig, panel)]
            for (color, n_items), (model, f_adv) in sdef.items():
                for r, a, lo, hi in series(dr, clip, color, n_items, fx, fy):
                    rows.append((fig, panel, model, f_adv, r, a, lo, hi))
    path = OUTDIR / "paper_sim_points.dat"
    with open(path, "w") as f:
        f.write("# Simulated CRE indices of Doerner et al. 2023, extracted from Figs. 2 and 3\n"
                "# d0: low = 2e28, high = 6.6e28 cm^2/s; f_adv = 0: without advection\n"
                "# Points outside the plotted y-range are missing in the figures and here.\n"
                "figure d0 model f_adv r_gc alpha err_low err_high\n")
        for row in rows:
            f.write("%s %s %s %g %.5g %.5g %.5g %.5g\n" % row)
    print(f"wrote {path.name}: {len(rows)} points")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "M_51_electron_transport.pdf")
