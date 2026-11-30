#!/usr/bin/env python3
"""Fig. fig:study98: the Arg-degree of each actual thimble on T^2 (registered run of Study 98), with the six lines <rho, theta> = 0.3
and the Arg image of each vanishing cycle (the thimble's boundary). Data: engine/study98_thimbles/results98.json, transport75.pkl."""
import json, os, sys, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
HERE = os.path.dirname(os.path.abspath(__file__)); S = os.path.join(HERE, "..", "engine", "study98_thimbles"); sys.path.insert(0, S)
from core98 import TP, RAYS, THETA0, TWO_PI
R = json.load(open(os.path.join(S, "results98.json"))); tr = pickle.load(open(TP, "rb"))
g = np.array(R["grid"]); n = int(round(np.sqrt(len(g))))
BG, INK, MUTED = "#FAFAF7", "#2b2b2b", "#6b6b6b"
cols = ["#3b5b92", "#7f98c2", "#F1F0EA", "#e0a46c", "#c8641e", "#8a3f10"]          # -2 .. 3
cmap = ListedColormap(cols[1:]); norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
pred = ["F1 = O_E1(-1)", "F2 = O_E2(-1)", "F3 = O(-H)", "F4 = O(E3-H)", "F5 = O", "F6 = O(H)"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, axs = plt.subplots(2, 3, figsize=(13.5, 9.6), facecolor=BG)
for i, ax in enumerate(axs.ravel()):
    ax.set_facecolor(BG); ax.set_aspect("equal")
    D = np.array(R["degrees"][i]).reshape(n, n)
    ax.imshow(D, origin="lower", extent=[0, TWO_PI, 0, TWO_PI], cmap=cmap, norm=norm, interpolation="nearest")
    a = tr[i]["u"].imag % TWO_PI
    ax.scatter(a[::3, 0], a[::3, 1], s=0.15, color=INK, alpha=0.6)
    xs = np.linspace(0, TWO_PI, 400)
    for r in RAYS:
        for k in range(-3, 4):
            c = THETA0 + TWO_PI * k
            if r[1] != 0:
                ax.plot(xs, (c - r[0] * xs) / r[1], color=MUTED, lw=0.8, ls=(0, (4, 3)))
            else:
                ax.axvline(c / r[0], color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.plot([0, TWO_PI], [TWO_PI, 0], color=INK, lw=0.6, alpha=0.35)
    ax.set_xlim(0, TWO_PI); ax.set_ylim(0, TWO_PI); ax.set_xticks([0, np.pi, TWO_PI]); ax.set_xticklabels(["0", "π", "2π"]); ax.set_yticks([0, np.pi, TWO_PI]); ax.set_yticklabels(["0", "π", "2π"])
    for sp in ax.spines.values(): sp.set_color("#b9b9b3")
    obs = R["observed"][i]
    ax.set_title(f"thimble {i + 1}  (candidate {pred[i]})", fontsize=11.5, weight="bold", color=INK)
for v, lab in ((-1, "degree −1"), (0, "degree 0"), (1, "degree +1"), (2, "degree +2"), (3, "degree +3")):
    axs[0, 0].scatter([], [], marker="s", s=90, color=cmap(norm(v)), label=lab)
axs[0, 0].plot([], [], color=MUTED, lw=0.8, ls=(0, (4, 3)), label="lines ⟨ρ, θ⟩ = 0.3 (Zhou's circles at arg s0)")
axs[0, 0].scatter([], [], s=6, color=INK, label="Arg of the vanishing cycle (thimble boundary)")
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=9.3, bbox_to_anchor=(0.5, -0.02))
fig.savefig(os.path.join(HERE, "fig_study98.png"), dpi=180, facecolor=BG, bbox_inches="tight"); print("written")
