"""Draw the report flowchart of the kite sizing model (kite_sizing_flowchart.pdf, next to this script)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

plt.rcParams.update({"font.size": 8, "savefig.bbox": "tight", "savefig.dpi": 400, "pdf.fonttype": 42})
HEAD, BODY = 8, 7
INK, ARROW = "#222222", "#4a4a4a"
STY = {k: ("#FFFFFF", "#333333") for k in ("input", "kite", "wind", "dec", "out")}

W, H = 6.3, 6.72
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x0, y0, x1, y1, head, body, kind):
    f, e = STY[kind]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=f, ec=e, lw=1.0, zorder=2))
    ax.text((x0 + x1) / 2, y1 - 0.07, head, ha="center", va="top", fontsize=HEAD, fontweight="bold", color=INK, zorder=3)
    if body:
        ax.text((x0 + x1) / 2, y1 - 0.25, body, ha="center", va="top", fontsize=BODY, color=INK, linespacing=1.3, zorder=3)


def frame(x0, y0, x1, y1, label, kind, lx):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.1",
                                fc="none", ec="#555555", lw=1.0, ls=(0, (4, 2.5)), zorder=1))
    ax.text(lx, y1 - 0.06, label, ha="left", va="top", fontsize=HEAD, style="italic", color="#333333",
            fontweight="bold", zorder=3)


def arrow(pts, label=None, lpos=None):
    xs, ys = zip(*pts)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=ARROW, lw=1.0, zorder=1.5)
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=1.6,
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color=ARROW, shrinkA=0, shrinkB=0, mutation_scale=9))
    if label:
        ax.text(*lpos, label, ha="left", va="center", fontsize=BODY, color=ARROW, style="italic", zorder=3)


# Inputs
iy0, iy1 = 6.02, 6.66
xs_in = [(0.15, 2.10), (2.175, 4.125), (4.20, 6.15)]
box(xs_in[0][0], iy0, xs_in[0][1], iy1, "Design inputs", "flying heights, target power,\nmaximum tether force", "input")
box(xs_in[1][0], iy0, xs_in[1][1], iy1, "Wind class", "how often each wind\nspeed occurs", "input")
box(xs_in[2][0], iy0, xs_in[2][1], iy1, "Fixed parameters", "kite and tether properties,\nreeling limits", "input")

# A
ay0, ay1 = 5.3, 5.74
box(0.6, ay0, 5.7, ay1, "A   Geometry and tether",
    "tether length and thickness from the flying heights and the maximum force", "kite")
for x0, x1 in xs_in:
    arrow([((x0 + x1) / 2, iy0), ((x0 + x1) / 2, ay1)])

# Sizing loop and B
frame(0.1, 0.92, 6.2, 5.1, "Sizing loop: adjust the kite area", "kite", 0.6)
by0, by1 = 4.3, 4.74
box(0.6, by0, 5.7, by1, "B   Kite of the trial area", "mass and drag of a kite with this area", "kite")
arrow([(3.15, ay0), (3.15, by1)])

# Loop over the wind speeds: C, D, E, F
frame(0.45, 2.52, 5.85, 4.14, "For every wind speed", "wind", 1.62)
cy0, cy1 = 3.22, 3.84
bx = [(0.6, 2.1), (2.4, 3.9), (4.2, 5.7)]
box(bx[0][0], cy0, bx[0][1], cy1, "C   Reel-out", "pulling force and\npower produced", "wind")
box(bx[1][0], cy0, bx[1][1], cy1, "D   Reel-in", "energy used to pull\nthe kite back", "wind")
box(bx[2][0], cy0, bx[2][1], cy1, "E   Full cycle", "net power over one\npumping cycle", "wind")
ym = (cy0 + cy1) / 2
arrow([(bx[0][1], ym), (bx[1][0], ym)])
arrow([(bx[1][1], ym), (bx[2][0], ym)])
arrow([(1.35, by0), (1.35, cy1)])
fy0, fy1 = 2.6, 3.04
box(0.6, fy0, 5.7, fy1, "F   Best operating point",
    "keep the reeling speed and force with the most net power; depower in strong wind", "wind")
arrow([(4.95, cy0), (4.95, fy1)])
arrow([(1.35, fy1), (1.35, cy0)], "try other settings", (1.43, (fy1 + cy0) / 2))

# G and the check
gy0, gy1 = 1.92, 2.36
box(0.6, gy0, 5.7, gy1, "G   Mean power", "average over all wind speeds, weighted by how often each occurs", "kite")
arrow([(3.15, fy0), (3.15, gy1)])
dcx, dcy, dw, dh = 3.15, 1.42, 0.72, 0.3
ax.add_patch(Polygon([(dcx - dw, dcy), (dcx, dcy + dh), (dcx + dw, dcy), (dcx, dcy - dh)],
                     closed=True, fc=STY["dec"][0], ec=STY["dec"][1], lw=1.0, zorder=2))
ax.text(dcx, dcy, "mean power\n= target?", ha="center", va="center", fontsize=HEAD, fontweight="bold",
        color=INK, zorder=3, linespacing=1.1)
arrow([(dcx, gy0), (dcx, dcy + dh)])
arrow([(dcx - dw, dcy), (0.3, dcy), (0.3, (by0 + by1) / 2), (0.6, (by0 + by1) / 2)],
      "no: larger or smaller kite", (0.42, dcy + 0.11))

# H
hy0, hy1 = 0.06, 0.6
box(0.6, hy0, 5.7, hy1, "H   Results",
    "kite and tether size and mass, power curve, hours out of operation, loading factor", "out")
arrow([(dcx, dcy - dh), (dcx, hy1)], "yes", (dcx + 0.08, (dcy - dh + hy1) / 2))

fig.savefig(Path(__file__).with_name("kite_sizing_flowchart.pdf"))
