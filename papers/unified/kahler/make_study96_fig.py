#!/usr/bin/env python3
"""Fig. fig:study96: the three countries of Study 96 (registered run, seed 960096). Left: the emergent country at c = 0.6 on the
real tripoints (geometry us-atlas 3.0.1 states-albers-10m.json, as in fig:study95). Right: closure and the error of each view
against compliance c. Numbers from results96.json and posthoc96_output.txt; proposition numbers from the .aux."""
import json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ST = os.path.join(HERE, "..", "engine", "study95_tiling")
aux = open(os.path.join(HERE, "conditioned_states_kahler.aux")).read()
def num(l):
    m = re.search(r"\\newlabel\{" + re.escape(l) + r"\}\{\{([\d.]+)\}", aux); return m.group(1) if m else "?"
topo = json.load(open(os.path.join(ST, "states-albers-10m.json"))); truth = json.load(open(os.path.join(ST, "truth95.json")))
R = json.load(open(os.path.join(HERE, "..", "engine", "study96_fisher", "results96.json")))
PH = open(os.path.join(HERE, "..", "engine", "study96_fisher", "posthoc96_output.txt")).read()
S = truth["states"]; nm = truth["names"]; contig = set(S)
arcs = []
for a in topo["arcs"]:
    if "transform" in topo:
        x = y = 0; pts = []
        for dx, dy in a:
            x += dx; y += dy; pts.append((x * topo["transform"]["scale"][0] + topo["transform"]["translate"][0], y * topo["transform"]["scale"][1] + topo["transform"]["translate"][1]))
    else:
        pts = [tuple(p) for p in a]
    arcs.append(pts)
def flat(x):
    return [x] if isinstance(x, int) else [i for y in x for i in flat(y)]
users = defaultdict(set); geo = [g for g in topo["objects"]["states"]["geometries"] if g["id"] in contig]
for g in geo:
    for i in flat(g["arcs"]):
        users[i if i >= 0 else ~i].add(g["id"])
cent = {}
for g in geo:
    pts = np.array([p for i in flat(g["arcs"]) for p in arcs[i if i >= 0 else ~i]]); cent[g["id"]] = pts.mean(0)
vert = defaultdict(set)
for i, us in users.items():
    for p in (arcs[i][0], arcs[i][-1]):
        vert[p] |= us
jpos = {}
for p, us in vert.items():
    if len(us) >= 3:
        jpos[tuple(sorted(us))] = p
Etrue = {tuple(sorted(e)) for e in truth["adjacency"]}
BG, INK, MUTED = "#FAFAF7", "#2b2b2b", "#6b6b6b"
OK, MISS, FALSE, CMC, TAM = "#3b5b92", "#b03a2e", "#8a8a84", "#1b7f79", "#c8641e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, axs = plt.subplots(1, 2, figsize=(16, 6.6), facecolor=BG, gridspec_kw=dict(wspace=0.10, width_ratios=[1.35, 1]))
ax = axs[0]; ax.set_facecolor(BG); ax.set_aspect("equal"); ax.axis("off"); ax.invert_yaxis()
def draw_base(ax, color_of_border):
    for i, us in users.items():
        p = np.array(arcs[i])
        if len(us) == 1:
            ax.plot(p[:, 0], p[:, 1], color="#c9c9c3", lw=0.6)
        elif len(us) == 2:
            c, lw, ls = color_of_border(tuple(sorted(us)))
            ax.plot(p[:, 0], p[:, 1], color=c, lw=lw, ls=ls, solid_capstyle="round")
# ---- panel A: the emergent country at c = 0.6
TP = [tuple(sorted(j)) for j in truth["tripoints"]]
blind = {TP[v] for v, x in enumerate(R["1.0"]["true_vol"]) if x > 1e-9}            # at c = 1 every open junction is never broadcast
r6 = R["0.6"]; open6 = {TP[v] for v, x in enumerate(r6["true_vol"]) if x > 1e-9}
far = set()
for line in PH.splitlines():
    if "angle" in line and ":" in line and "deg" in line and not line.startswith("all"):
        names = line.split(":")[0].split("-"); inv = {v: k for k, v in nm.items()}; far.add(tuple(sorted(inv[n] for n in names)))
draw_base(axs[0], lambda e: ("#b9c6d8", 1.0, "-"))
CL, PART, BL = "#3b5b92", "#c8641e", "#b03a2e"
for j, p in jpos.items():
    if len(j) >= 4:
        axs[0].scatter(*p, marker="*", s=170, color=INK, zorder=5); continue
    if j not in TP:
        continue
    if j in blind:
        axs[0].scatter(*p, s=55, marker="x", color=BL, lw=1.8, zorder=5)
    elif j in open6:
        axs[0].scatter(*p, s=34, marker="s", color=PART, zorder=5)
    else:
        axs[0].scatter(*p, s=30, color=CL, zorder=5)
        if j in far:
            axs[0].scatter(*p, s=110, facecolors="none", edgecolors=INK, lw=1.2, zorder=5)
n_cl = len(TP) - len(open6); n_bl = len(blind); n_pa = len(open6) - n_bl
axs[0].scatter([], [], s=30, color=CL, label=f"closed along the broadcast line ({n_cl})")
axs[0].scatter([], [], s=110, facecolors="none", edgecolors=INK, lw=1.2, label="closed more than 10 degrees from the ideal line")
axs[0].scatter([], [], s=34, marker="s", color=PART, label=f"broadcast, but a state did not comply: open ({n_pa})")
axs[0].scatter([], [], s=55, marker="x", color=BL, lw=1.8, label=f"never broadcast (country maker's blind spot): open ({n_bl})")
axs[0].scatter([], [], marker="*", s=150, color=INK, label="Four Corners quadripoint (excluded)")
axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=8.0, frameon=False)
axs[0].set_title("The emergent country at compliance c = 0.6", fontsize=13, weight="bold", color=INK)
# ---- panel B: closure and the two views against c
ax = axs[1]; ax.set_facecolor(BG)
cs = [0.0, 0.3, 0.6, 0.9, 1.0]; K = [str(c) for c in cs]
ser = [("closure, perfect-detection forecast", [R[k]["forecast"] for k in K], "#8a8a84", "--", "o"),
       ("closure, detection-conditioned forecast", [R[k]["cond_forecast"] for k in K], "#1b7f79", "--", "D"),
       ("closure observed (emergent country)", [R[k]["closure"] for k in K], CL, "-", "o"),
       ("error of the decision maker's view", [R[k]["dm_error"] for k in K], "#6a4c93", "-", "s"),
       ("error of the country maker's view", [R[k]["cm_error"] for k in K], "#a07a10", "-", "^")]
for lab, y, col, ls, mk in ser:
    ax.plot(cs, y, color=col, ls=ls, lw=2, marker=mk, ms=7, label=lab, markeredgecolor=BG, markeredgewidth=1.2)
for sp_ in ("top", "right"):
    ax.spines[sp_].set_visible(False)
for sp_ in ("left", "bottom"):
    ax.spines[sp_].set_color("#9a9a94")
ax.grid(color="#e4e4de", lw=0.7); ax.set_axisbelow(True)
ax.set_xticks(cs); ax.set_xlabel("compliance c (per state, per round)", color=INK); ax.set_ylabel("fraction of the 57 tripoints", color=INK)
ax.set_ylim(-0.03, 1.05); ax.tick_params(colors=INK)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.2, frameon=False)
ax.set_title("Closure and the error of each view", fontsize=13, weight="bold", color=INK)
fig.text(0.5, -0.13, f"Registered run (seed 960096). The decision maker's view is that every junction closes; the ideal country closes all 57. "
         f"All six predictions passed (Study 96, Prop. {num('prop:study96forced')}).", ha="center", fontsize=10, color=INK)
fig.savefig(os.path.join(HERE, "fig_study96.png"), dpi=200, facecolor=BG, bbox_inches="tight")
print("written fig_study96.png", n_cl, n_pa, n_bl, len(far & (set(TP) - open6)))
