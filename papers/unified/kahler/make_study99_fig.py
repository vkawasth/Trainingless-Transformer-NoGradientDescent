#!/usr/bin/env python3
"""Fig. fig:study99: Arg-degree of the three P2 thimbles (registered run of Study 99) with the three lines <v_k, theta> = 0.3, and
the sheaf patterns they match. Data: engine/study99_p2sign/results99.json, transport99.pkl."""
import json, os, sys, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
HERE = os.path.dirname(os.path.abspath(__file__)); S = os.path.join(HERE, "..", "engine", "study99_p2sign"); sys.path.insert(0, S)
from geom99 import V, PHI, TWO_PI
R = json.load(open(os.path.join(S, "results99.json"))); tr = pickle.load(open(os.path.join(S, "transport99.pkl"), "rb"))
g = np.array(R["grid"]); n = int(round(np.sqrt(len(g))))
BG, INK, MUTED = "#FAFAF7", "#2b2b2b", "#6b6b6b"
cmap = ListedColormap(["#7f98c2", "#F1F0EA", "#e0a46c", "#c8641e", "#8a3f10"]); norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
labels = ["position 1: matches O(-1)", "position 2 (real critical point): matches O", "position 3: matches O(1)"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, axs = plt.subplots(1, 3, figsize=(14, 5.4), facecolor=BG)
for i, ax in enumerate(axs):
    ax.set_facecolor(BG); ax.set_aspect("equal")
    ax.imshow(np.array(R["degrees"][i]).reshape(n, n), origin="lower", extent=[0, TWO_PI, 0, TWO_PI], cmap=cmap, norm=norm, interpolation="nearest")
    a = tr[i]["u"].imag % TWO_PI; ax.scatter(a[::3, 0], a[::3, 1], s=0.15, color=INK, alpha=0.6)
    xs = np.linspace(0, TWO_PI, 400)
    for r in np.array(V, float):
        for k in range(-3, 4):
            c = PHI + TWO_PI * k
            if r[1] != 0: ax.plot(xs, (c - r[0] * xs) / r[1], color=MUTED, lw=0.8, ls=(0, (4, 3)))
            else: ax.axvline(c / r[0], color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.set_xlim(0, TWO_PI); ax.set_ylim(0, TWO_PI); ax.set_xticks([0, np.pi, TWO_PI]); ax.set_xticklabels(["0", "π", "2π"]); ax.set_yticks([0, np.pi, TWO_PI]); ax.set_yticklabels(["0", "π", "2π"])
    for sp in ax.spines.values(): sp.set_color("#b9b9b3")
    ax.set_title(f"thimble {i + 1}", fontsize=12, weight="bold", color=INK); ax.text(np.pi, -0.95, labels[i], ha="center", fontsize=9.5, color=MUTED)
for v, lab in ((0, "degree 0"), (1, "degree 1"), (3, "degree 3")):
    axs[0].scatter([], [], marker="s", s=90, color=cmap(norm(v)), label=lab)
axs[0].plot([], [], color=MUTED, lw=0.8, ls=(0, (4, 3)), label="lines ⟨v, θ⟩ = 0.3")
axs[0].scatter([], [], s=6, color=INK, label="Arg of the vanishing cycle")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.07))
fig.savefig(os.path.join(HERE, "fig_study99.png"), dpi=180, facecolor=BG, bbox_inches="tight"); print("written")
