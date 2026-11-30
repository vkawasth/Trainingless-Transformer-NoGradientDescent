#!/usr/bin/env python3
"""Fig. fig:study97: the six candidate objects of Study 97 as constructible sheaves on the torus T^2 = M_R/M (cell complex K_3).
Each panel shades every cell (vertex, edge, triangle) by the dimension of the stalk of the representation; the shift is printed.
Data: engine/study97_wrapped/results97.json (stalk dimensions); geometry rebuilt from core97.Torus(3)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(HERE, "..", "engine", "study97_wrapped"); sys.path.insert(0, W)
from core97 import Torus, planar_faces
R = json.load(open(os.path.join(W, "results97.json"))); res = R["results"]["32003"]
T = Torus(3); N = 3
BG, INK, MUTED, GRID = "#FAFAF7", "#2b2b2b", "#6b6b6b", "#d9d9d3"
SHADES = ["#FAFAF7", "#c7d3e6", "#7f98c2", "#3b5b92", "#1f3561"]
titles = ["F1 = O_E1(-1)", "F2 = O_E2(-1)", "F3 = O(-H)", "F4 = O(E3-H)", "F5 = O", "F6 = O(H)"]
desc = ["cone(O(-H) -> O(E1-H)), shift 1", "cone(O(-H) -> O(E2-H)), shift 1", "closed triangle, shift 0", "closed segment, shift 0",
        "skyscraper at the origin, shift 0", "open triangle, shift 2"]
def verts(c):
    t, i, j = c
    return np.array([(f[1], f[2]) for f in planar_faces(c) if f[0] == "v"] if t != "v" else [(i, j)], float) / N
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, axs = plt.subplots(2, 3, figsize=(13.5, 9.4), facecolor=BG)
for k, ax in enumerate(axs.ravel()):
    ax.set_facecolor(BG); ax.set_aspect("equal"); ax.set_xlim(-0.04, 1.04); ax.set_ylim(-0.04, 1.04); ax.axis("off")
    d = res["stalk_dims"][k]
    for n, c in enumerate(T.cells):
        if c[0] in ("L", "U") and d[n]:
            ax.add_patch(Polygon(verts(c), closed=True, facecolor=SHADES[min(d[n], 4)], edgecolor="none"))
    for n, c in enumerate(T.cells):
        if c[0] in ("h", "u", "d"):
            v = verts(c); ax.plot(v[:, 0], v[:, 1], color=GRID if not d[n] else SHADES[min(d[n], 4)], lw=0.8 if not d[n] else 3.2, solid_capstyle="round", zorder=2)
    for n, c in enumerate(T.cells):
        if c[0] == "v" and d[n]:
            v = verts(c)[0]; ax.scatter(*v, s=40 + 25 * d[n], color=SHADES[min(d[n], 4)], zorder=3, edgecolors=INK, lw=0.6)
            if d[n] > 1:
                ax.annotate(str(d[n]), v, xytext=(5, 5), textcoords="offset points", fontsize=8.5, color=INK)
    # the stratification circles (x = 0, y = 0, x + y = 1) drawn on the fundamental square
    for seg in ([(0, 0), (1, 0)], [(0, 1), (1, 1)], [(0, 0), (0, 1)], [(1, 0), (1, 1)], [(1, 0), (0, 1)]):
        s = np.array(seg); ax.plot(s[:, 0], s[:, 1], color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.set_title(titles[k], fontsize=12.5, weight="bold", color=INK); ax.text(0.5, -0.09, desc[k], ha="center", fontsize=9.5, color=MUTED, transform=ax.transData)
for dim, lab in ((1, "stalk dimension 1"), (2, "stalk dimension 2"), (3, "stalk dimension 3")):
    axs[0, 0].scatter([], [], s=90, marker="s", color=SHADES[dim], label=lab)
axs[0, 0].plot([], [], color=MUTED, lw=1.0, ls=(0, (4, 3)), label="FLTZ circles <rho, theta> = 0 (opposite sides identified)")
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.01))
fig.savefig(os.path.join(HERE, "fig_study97.png"), dpi=190, facecolor=BG, bbox_inches="tight")
print("written fig_study97.png", [max(x) for x in res["stalk_dims"]])
