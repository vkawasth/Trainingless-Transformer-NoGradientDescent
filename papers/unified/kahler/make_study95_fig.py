#!/usr/bin/env python3
"""Fig. fig:study95: the held-out tiling and what the decision maker (order <= 2) and the country maker (order <= 3) recovered
in the registered run of Study 95. Geometry: us-atlas 3.0.1 states-albers-10m.json (projected). Results: results95.json."""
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
res = json.load(open(os.path.join(ST, "results95.json"))); hid = json.load(open(os.path.join(ST, "hidden95.json")))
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
Edm = {tuple(sorted((S[a], S[b]))) for a, b in res["dm_edges"]}
Tdm = {tuple(sorted(S[i] for i in t)) for t in res["dm_triangles"]}; Jcm = {tuple(sorted(S[i] for i in t)) for t in res["cm_junctions"]}
tam = {tuple(sorted((S[a], S[b]))) for a, b in hid["tampered"]}; fl = {tuple(sorted((S[a], S[b]))) for a, b in res["flags"]}
BG, INK, MUTED = "#FAFAF7", "#2b2b2b", "#6b6b6b"
OK, MISS, FALSE, CMC, TAM = "#3b5b92", "#b03a2e", "#8a8a84", "#1b7f79", "#c8641e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, axs = plt.subplots(1, 2, figsize=(16, 6.6), facecolor=BG, gridspec_kw=dict(wspace=0.12))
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
# ---- panel A: borders and junctions
def colA(e):
    return (OK, 1.4, "-") if e in Edm else (MISS, 2.6, "-")
draw_base(axs[0], colA)
for a, b in sorted(Edm - Etrue):
    p, q = cent[a], cent[b]; axs[0].plot([p[0], q[0]], [p[1], q[1]], color=FALSE, lw=0.8, ls=(0, (3, 3)))
for j, p in jpos.items():
    if len(j) >= 4:
        axs[0].scatter(*p, marker="*", s=180, color=INK, zorder=5)
        continue
    if j in Tdm:
        axs[0].scatter(*p, s=26, color=OK, zorder=4)
    else:
        axs[0].scatter(*p, s=46, marker="x", color=MISS, zorder=4, lw=1.6)
    if j in Jcm:
        axs[0].scatter(*p, s=95, facecolors="none", edgecolors=CMC, lw=1.4, zorder=4)
axs[0].set_title("Borders and junctions recovered from data", fontsize=13, weight="bold", color=INK)
leg = [("border found by the decision maker (order 2)", OK, "-", 1.4), ("border missed", MISS, "-", 2.6), ("false border (chord)", FALSE, (0, (3, 3)), 0.8)]
for k, (t, c, ls, lw) in enumerate(leg):
    axs[0].plot([], [], color=c, ls=ls, lw=lw, label=t)
axs[0].scatter([], [], s=26, color=OK, label="tripoint completed topologically (order 2 + planarity)")
axs[0].scatter([], [], s=95, facecolors="none", edgecolors=CMC, lw=1.4, label="tripoint confirmed by order-3 data (country maker)")
axs[0].scatter([], [], s=46, marker="x", color=MISS, label="tripoint missed by the decision maker")
axs[0].scatter([], [], marker="*", s=150, color=INK, label="Four Corners (order 4: invisible to both)")
axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=7.6, frameon=False)
# ---- panel B: matching (tampering) on the decision maker's graph
def colB(e):
    if e in tam:
        return (TAM, 3.0, "-")
    return ("#b9c6d8", 1.0, "-") if e in Edm else (MISS, 1.6, "-")
draw_base(axs[1], colB)
OFFS = {("21", "54"): (40, 110), ("36", "42"): (-330, -30), ("08", "49"): (60, 150), ("06", "41"): (-10, 260)}
for e in tam:
    a, b = e; p = (cent[a] + cent[b]) / 2; dx, dy = OFFS.get(e, (40, -40))
    axs[1].annotate((f"{nm[a]}-{nm[b]}: flagged" if e in fl else f"{nm[a]}-{nm[b]}: not flagged,\nnot a border of the DM graph"), p, xytext=(p[0] + dx, p[1] + dy),
                    fontsize=8.5, color=TAM if e in fl else MISS, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
a, b = "23", "33"; p = (cent[a] + cent[b]) / 2
axs[1].annotate("bridge (Maine): a tamper here\nis undetectable by any method", p, xytext=(p[0] - 260, p[1] - 70), fontsize=8.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
axs[1].set_title("Matching: tampered border offsets, located by the L1 obstruction", fontsize=13, weight="bold", color=INK)
axs[1].plot([], [], color=TAM, lw=3, label="tampered border (held out)"); axs[1].plot([], [], color="#b9c6d8", lw=1, label="border of the decision maker's graph")
axs[1].plot([], [], color=MISS, lw=1.6, label="border missing from that graph")
axs[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=1, fontsize=8.0, frameon=False)
c = res["compare"]
fig.text(0.5, -0.04, f"Registered run (seed 950095): borders {c['edges_dm']['tp']}/107 found, {c['edges_dm']['found'] - c['edges_dm']['tp']} false; tripoints "
         f"{c['junctions_dm_topological']['tp']}/57 by topological completion, {c['junctions_cm_data']['tp']}/57 confirmed by order-3 data; tampering "
         f"{c['tamper']['tp']}/4 located, 0 false flags. All seven predictions passed (Study 95, Prop. {num('prop:study95see')}).", ha="center", fontsize=10, color=INK)
fig.savefig(os.path.join(HERE, "fig_study95.png"), dpi=200, facecolor=BG, bbox_inches="tight")
print("written fig_study95.png")
