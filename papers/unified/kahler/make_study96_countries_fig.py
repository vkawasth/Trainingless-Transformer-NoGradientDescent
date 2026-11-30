#!/usr/bin/env python3
"""Fig. (not yet in the paper) the three countries of Study 96, side by side (registered run, seed 960096). Left: the emergent country at c = 0.6 on the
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
import sys
CK = sys.argv[1] if len(sys.argv) > 1 else "0.6"
fig, A = plt.subplots(2, 2, figsize=(16, 11), facecolor=BG, gridspec_kw=dict(wspace=0.04, hspace=0.12))
axs = A.ravel()
for ax in axs:
    ax.set_facecolor(BG); ax.set_aspect("equal"); ax.axis("off"); ax.invert_yaxis()
def draw_base(ax, color_of_border):
    for i, us in users.items():
        p = np.array(arcs[i])
        if len(us) == 1:
            ax.plot(p[:, 0], p[:, 1], color="#c9c9c3", lw=0.6)
        elif len(us) == 2:
            c, lw, ls = color_of_border(tuple(sorted(us)))
            ax.plot(p[:, 0], p[:, 1], color=c, lw=lw, ls=ls, solid_capstyle="round")
TP = [tuple(sorted(j)) for j in truth["tripoints"]]
r = R[CK]; tv = r["true_vol"]; cmo = r["cm_open"]
emerg_open = {TP[v] for v, x in enumerate(tv) if x > 1e-9}
cm_open = {TP[v] for v, x in enumerate(cmo) if x}
CL, OP = "#3b5b92", "#c8641e"
def panel(ax, title, is_open, wrong=None, sub=""):
    draw_base(ax, lambda e: ("#b9c6d8", 1.0, "-"))
    for j, p in jpos.items():
        if len(j) >= 4:
            ax.scatter(*p, marker="*", s=150, color=INK, zorder=5); continue
        if j not in TP:
            continue
        if is_open(j):
            ax.scatter(*p, s=40, marker="s", color=OP, zorder=5)
        else:
            ax.scatter(*p, s=34, color=CL, zorder=5)
        if wrong is not None and wrong(j):
            ax.scatter(*p, s=150, facecolors="none", edgecolors=INK, lw=1.3, zorder=6)
    n_open = sum(is_open(j) for j in TP)
    ax.set_title(title, fontsize=13.5, weight="bold", color=INK)
    ax.text(0.5, -0.02, sub.format(c=57 - n_open, o=n_open), transform=ax.transAxes, ha="center", va="top", fontsize=9.5, color=MUTED)
panel(axs[0], "1. Ideal country (country maker's plan)", lambda j: False, sub="{c} closed along the best common line of the preferred planes")
panel(axs[1], "2. Decision maker's view (order 2)", lambda j: False, wrong=lambda j: j in emerg_open,
      sub="every border works, so every junction looks closed; {c} closed; ringed = wrong (" + str(len(emerg_open)) + ")")
panel(axs[2], "3. Country maker's view (order 3)", lambda j: j in cm_open, wrong=lambda j: (j in cm_open) != (j in emerg_open),
      sub="{c} judged closed, {o} judged open by the Fisher volume test; ringed = wrong (" + str(sum((j in cm_open) != (j in emerg_open) for j in TP)) + ")")
panel(axs[3], "4. Emergent country (held-out truth)", lambda j: j in emerg_open, sub="{c} closed, {o} open after two rounds")
axs[0].scatter([], [], s=34, color=CL, label="junction closed (the three planes share a line)")
axs[0].scatter([], [], s=40, marker="s", color=OP, label="junction open (the planes share no line)")
axs[0].scatter([], [], s=150, facecolors="none", edgecolors=INK, lw=1.3, label="view disagrees with the emergent country")
axs[0].scatter([], [], marker="*", s=130, color=INK, label="Four Corners quadripoint (excluded)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.suptitle(f"Study 96, registered run (seed 960096), compliance c = {CK}: the same 57 tripoints in four countries", fontsize=14, color=INK, y=0.95)
fig.savefig(os.path.join(HERE, f"fig_study96_countries_c{CK}.png"), dpi=170, facecolor=BG, bbox_inches="tight")
print("ok", len(emerg_open), len(cm_open))
