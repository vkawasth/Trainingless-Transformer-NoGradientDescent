#!/usr/bin/env python3
"""Fig. fig:study100: Study 100 registered run. Top: Arg-degree of the six dP6 thimbles at the convergence rung R* = 1500. Bottom:
thimble 2 along the ladder R = 480, 1500, 4800, 48000 (its lobe recedes onto the stop lines). Data: engine/study100_ladder/results100.json
and rung_k.pkl; lines from geom100."""
import json, os, sys, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
HERE = os.path.dirname(os.path.abspath(__file__)); S = os.path.join(HERE, "..", "engine", "study100_ladder"); sys.path.insert(0, S)
from geom100 import V, PHI, TWO_PI, LADDER
R = json.load(open(os.path.join(S, "results100.json"))); g = np.array(R["grid"]); n = int(round(np.sqrt(len(g))))
P = json.load(open(os.path.join(S, "prediction100.json")))
tr75 = pickle.load(open(os.path.join(S, "..", "study75_cat", "transport75.pkl"), "rb"))
def loop(k, p):
    if k == 0:
        u = tr75[p]["u"]; return (u[::-1] if P["flips"][p] else u).imag
    return pickle.load(open(os.path.join(S, f"rung_{k}.pkl"), "rb"))[p]["u"].imag
BG, INK, MUTED = "#FAFAF7", "#2b2b2b", "#6b6b6b"
cmap = ListedColormap(["#3b5b92", "#7f98c2", "#F1F0EA", "#e0a46c", "#c8641e", "#8a3f10"]); norm = BoundaryNorm([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
names = ["F1 = O_E1(-1)", "F2 = O_E2(-1)", "F3 = O(-H)", "F4 = O(E3-H)", "F5 = O", "F6 = O(H)"]
def panel(ax, k, p, title):
    ax.set_facecolor(BG); ax.set_aspect("equal")
    ax.imshow(np.array(R["degrees"][f"{k},{p}"]).reshape(n, n), origin="lower", extent=[0, TWO_PI, 0, TWO_PI], cmap=cmap, norm=norm, interpolation="nearest")
    a = loop(k, p) % TWO_PI; ax.scatter(a[::4, 0], a[::4, 1], s=0.12, color=INK, alpha=0.6)
    xs = np.linspace(0, TWO_PI, 300)
    for r in V:
        for m in range(-3, 4):
            cc = PHI + TWO_PI * m
            if r[1] != 0: ax.plot(xs, (cc - r[0] * xs) / r[1], color=MUTED, lw=0.6, ls=(0, (4, 3)))
            else: ax.axvline(cc / r[0], color=MUTED, lw=0.6, ls=(0, (4, 3)))
    for m in range(-1, 3):
        ax.axvline(np.pi, color="#9a6fb0", lw=0.6, alpha=0.5); ax.axhline(np.pi, color="#9a6fb0", lw=0.6, alpha=0.5); ax.plot(xs, np.pi + TWO_PI * m - xs, color="#9a6fb0", lw=0.6, alpha=0.5)
    ax.set_xlim(0, TWO_PI); ax.set_ylim(0, TWO_PI); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color("#b9b9b3")
    ax.set_title(title, fontsize=10, weight="bold", color=INK)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig = plt.figure(figsize=(15, 6.4), facecolor=BG); gs = fig.add_gridspec(2, 6, hspace=0.32, wspace=0.08)
ks = R["Rstar"]
for p in range(6):
    panel(fig.add_subplot(gs[0, p]), ks, p, f"thimble {p + 1} → {names[p]}")
fig.text(0.5, 0.94, f"All six thimbles at the convergence rung R* = {LADDER[ks]:.0f}", ha="center", fontsize=12, weight="bold", color=INK)
for j, k in enumerate((0, 1, 2, 4)):
    panel(fig.add_subplot(gs[1, 1 + j]), k, 1, f"thimble 2, R = {LADDER[k]:.0f}")
fig.text(0.5, 0.47, "Thimble 2 along the ladder: its lobe recedes onto the stop lines", ha="center", fontsize=12, weight="bold", color=INK)
ax0 = fig.add_subplot(gs[1, 0]); ax0.axis("off")
for v, lab in ((-1, "degree −1"), (0, "degree 0"), (1, "degree +1"), (2, "degree +2"), (3, "degree +3")):
    ax0.scatter([], [], marker="s", s=80, color=cmap(norm(v)), label=lab)
ax0.plot([], [], color=MUTED, lw=0.8, ls=(0, (4, 3)), label="stop lines ⟨ρ, θ⟩ = 0.3"); ax0.plot([], [], color="#9a6fb0", lw=0.8, label="kagome lines at π")
ax0.scatter([], [], s=6, color=INK, label="Arg of the vanishing cycle"); ax0.legend(loc="center", frameon=False, fontsize=8.8)
fig.savefig(os.path.join(HERE, "fig_study100.png"), dpi=180, facecolor=BG, bbox_inches="tight"); print("written")
