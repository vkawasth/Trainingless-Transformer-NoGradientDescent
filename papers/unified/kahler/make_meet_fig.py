#!/usr/bin/env python3
"""Fig. fig:meetops (2026-11-27): the four operations on a hierarchy and the coupled four-case benchmark (MT8).

Top row: wedge (up), contraction (down), meet (across), matching (global). Bottom row: the four cases of MT8, drawn from
their exact data in the basis b1 = (1,-1,0), b2 = (0,1,-1) of the tangent space of the three-state simplex.
Proposition numbers are read from the compiled paper (.aux).
"""
import os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, FancyBboxPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = os.path.dirname(os.path.abspath(__file__))
aux = open(os.path.join(HERE, "conditioned_states_kahler.aux")).read()
def num(l):
    m = re.search(r"\\newlabel\{" + re.escape(l) + r"\}\{\{([\d.]+)\}", aux)
    return m.group(1) if m else "?"
P_MEET, T_GLOB, P_OFF, P_ROUND, T_HIER = (num("prop:meetcap"), num("thm:meetglobal"), num("prop:offsetobs"),
                                          num("prop:contractround"), num("thm:hiercoh"))

BG, INK, MUTED, GRID = "#FAFAF7", "#2b2b2b", "#6b6b6b", "#d9d9d4"
UP, DOWN, MEET, MATCH, BAD = "#3b5b92", "#c8641e", "#6b7a2a", "#1b7f79", "#b03a2e"
C3 = ["#1b7f79", "#c8641e", "#3b5b92"]
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "text.color": INK, "font.size": 10})

fig = plt.figure(figsize=(16, 10.2), facecolor=BG)
A = fig.add_axes([0, 0, 1, 1]); A.set_xlim(0, 1); A.set_ylim(0, 1); A.axis("off")
A.text(0.5, 0.973, "Four operations on a hierarchy, and a coupled benchmark", ha="center", fontsize=17, weight="bold")
A.text(0.5, 0.94, "wedge builds (up), contraction allocates (down), meet tests one interface (across), matching decides all interfaces at once",
       ha="center", fontsize=11, color=MUTED)

def frame(x, y, w, h, title, color):
    A.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc="white", ec=GRID, lw=1))
    A.text(x + w / 2, y + h - 0.02, title, ha="center", va="top", fontsize=12.5, weight="bold", color=color)

def arr(ax, p, q, color, lw=1.6, ms=12, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0))

# ======================= top row: operations
W, H, Y = 0.235, 0.39, 0.52
xs = [0.012, 0.259, 0.506, 0.753]
frame(xs[0], Y, W, H, "Wedge: what is built (up)", UP)
ax = fig.add_axes([xs[0] + 0.03, Y + 0.08, W - 0.06, H - 0.16]); ax.set_aspect("equal"); ax.axis("off")
p = [np.array([2, 1]), np.array([1, 3]), np.array([-1, 2])]
for i, j, c in [(0, 1, "#dfe7f0"), (1, 2, "#efe4d8")]:
    ax.add_patch(Polygon([(0, 0), p[i], p[i] + p[j], p[j]], fc=c, ec=GRID, lw=0.8))
for k, v in enumerate(p):
    arr(ax, (0, 0), tuple(v), C3[k], lw=2)
    ax.text(*(1.12 * v), f"$a_{k+1}$", color=C3[k], fontsize=12, ha="center", va="center")
ax.set_xlim(-1.8, 3.8); ax.set_ylim(-0.4, 5.4)
A.text(xs[0] + W / 2, Y + 0.035, r"$A=\sum w_{ij}\,a_i\wedge a_j$: oriented areas add" + "\n" + r"here $A=15\,b_1\wedge b_2$ (unit weights)",
       ha="center", fontsize=9.5)

frame(xs[1], Y, W, H, "Contraction: what each must do (down)", DOWN)
cx = xs[1] + W / 2
A.text(cx, Y + 0.3, r"requirement $R$ at the centre", ha="center", fontsize=10,
       bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=DOWN))
for k, dx in enumerate([-0.07, 0, 0.07]):
    arr(A, (cx, Y + 0.285), (cx + dx, Y + 0.18), DOWN)
    A.text(cx + dx, Y + 0.165, r"$\hat a_%d$" % (k + 1), ha="center", fontsize=11, color=DOWN)
A.text(cx, Y + 0.12, r"$\hat a_i=\iota_{c_i^\flat}R/\sqrt{\kappa}$ (context from siblings)", ha="center", fontsize=9.5)
A.text(cx, Y + 0.085, r"then $L^{*}(LL^{*})^{+}$ down each edge", ha="center", fontsize=9.5)
A.text(cx, Y + 0.045, "Prop. %s, Thm. %s" % (P_ROUND, T_HIER), ha="center", fontsize=9, color=MUTED)

frame(xs[2], Y, W, H, "Meet: one interface (across)", MEET)
ax = fig.add_axes([xs[2] + 0.005, Y + 0.11, 0.13, 0.22], projection="3d"); ax.set_axis_off()
ax.add_collection3d(Poly3DCollection([[(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]], fc="#dfe7f0", ec=UP, alpha=0.6))
ax.add_collection3d(Poly3DCollection([[(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)]], fc="#efe4d8", ec=DOWN, alpha=0.6))
ax.plot([0, 0], [0, 1.25], [0, 0], color=MEET, lw=3)
ax.text(0, 1.32, 0, "$e_2$", color=MEET, fontsize=11)
ax.text(1.1, 0.9, 0, "$S_1$", color=UP, fontsize=11); ax.text(0, 0.5, 1.08, "$S_2$", color=DOWN, fontsize=11)
ax.view_init(22, 35); ax.set_xlim(0, 1.2); ax.set_ylim(0, 1.2); ax.set_zlim(0, 1.2)
A.text(xs[2] + 0.07, Y + 0.1, r"$S_1+S_2=\mathbb{R}^3$:" + "\n" + r"meet $=$ span$(e_2)$", ha="center", va="top", fontsize=9)
ax2 = fig.add_axes([xs[2] + 0.145, Y + 0.13, 0.08, 0.17]); ax2.set_aspect("equal"); ax2.axis("off")
for v, c in [((2, 1), UP), ((1, 2), DOWN)]:
    t = np.linspace(-1.2, 1.2, 2)
    ax2.plot(t * v[0], t * v[1], color=c, lw=2)
ax2.scatter(0, 0, s=30, color=INK, zorder=3); ax2.set_xlim(-2.6, 2.6); ax2.set_ylim(-2.6, 2.6)
A.text(xs[2] + 0.185, Y + 0.11, "two lines in $\\mathbb{R}^2$:\nmeet $=3$, a scalar,\nrepresenting $\\{0\\}$", ha="center", va="top", fontsize=9)
A.text(xs[2] + W / 2, Y + 0.035, "test by rank; the meet only represents (Prop. %s)" % P_MEET, ha="center", fontsize=9, color=MUTED)

frame(xs[3], Y, W, H, "Matching: all interfaces at once", MATCH)
tri = {1: (xs[3] + 0.06, Y + 0.13), 2: (xs[3] + W - 0.06, Y + 0.13), 3: (xs[3] + W / 2, Y + 0.3)}
for (i, j) in [(1, 2), (2, 3), (3, 1)]:
    A.plot([tri[i][0], tri[j][0]], [tri[i][1], tri[j][1]], color=MATCH, lw=1.6)
for k, xy in tri.items():
    A.text(*xy, f"$x_{k}$", ha="center", va="center", fontsize=11, bbox=dict(boxstyle="circle,pad=0.3", fc="white", ec=MATCH))
A.text(xs[3] + W / 2, Y + 0.185, r"$\delta x=b$", ha="center", fontsize=12, color=MATCH)
A.text(xs[3] + W / 2, Y + 0.09, "solvable iff $b\\perp\\ker\\delta^{*}$: the obstruction is\nthe cycle-space part of $b$ (a class in $H^1$);\n"
       "holonomy $H\\neq I$ instead kills assemblies", ha="center", va="top", fontsize=9)
A.text(xs[3] + W / 2, Y + 0.025, "Thm. %s, Prop. %s" % (T_GLOB, P_OFF), ha="center", fontsize=9, color=MUTED)

# ======================= bottom row: the four coupled cases
A.text(0.5, 0.485, "Coupled benchmark at a three-state centre: tile states are the branch effects; the wedge is computed on the assemblies",
       ha="center", fontsize=12, weight="bold")
Wb, Hb, Yb = 0.235, 0.43, 0.035
cases = [
    ("1. Collinear interfaces", [r"$a_2=2a_1$", r"$a_3=-a_2/2$", r"$a_1+a_3=0$"],
     "assemblies exist, all on one line:\n$A\\equiv0$; only $R=0$ is met", MATCH),
    ("2. Interface clash", [r"$a_1=a_2$", "", ""],
     "admissible lines span(2,1), span(1,2):\nmeet $=3\\neq0$ but $S_1\\cap S_2=\\{0\\}$;\nonly assembly $0$; only $R=0$", BAD),
    ("3. Offsets with cycle sum $\\neq0$", [r"$\beta_{12}=(1,0)$", r"$\beta_{23}=(0,1)$", r"$\beta_{31}=(0,0)$"],
     "each edge solvable alone;\ncycle sum $(1,1)\\neq0$: no assembly", BAD),
    ("4. Offsets with cycle sum $0$", [r"$\beta_{12}=p_1-p_2$", r"$\beta_{23}=p_2-p_3$", r"$\beta_{31}=p_3-p_1$"],
     "assemblies $a_i=x+p_i$;\n$A(x)=15+x\\wedge2(p_3-p_1)$:\nevery order-2 $R$ is met", MATCH),
]
for k, (title, labels, verdict, vcol) in enumerate(cases):
    x0 = xs[k]
    frame(x0, Yb, Wb, Hb, title, INK)
    # small triangle of tiles with edge labels
    T = {1: (x0 + 0.035, Yb + 0.3), 2: (x0 + 0.125, Yb + 0.3), 3: (x0 + 0.08, Yb + 0.375)}
    edges = [(1, 2), (2, 3), (3, 1)]
    for (i, j), lab in zip(edges, labels):
        if k == 1 and (i, j) != (1, 2):
            continue
        A.plot([T[i][0], T[j][0]], [T[i][1], T[j][1]], color=MUTED, lw=1.2)
        mx, my = (T[i][0] + T[j][0]) / 2, (T[i][1] + T[j][1]) / 2
        off = {(1, 2): (0, -0.018), (2, 3): (0.03, 0.022), (3, 1): (-0.03, 0.022)}[(i, j)]
        A.text(mx + off[0], my + off[1], lab, ha="center", va="center", fontsize=8.3)
    for i, xy in T.items():
        if k == 1 and i == 3:
            continue
        A.text(*xy, f"$a_{i}$", ha="center", va="center", fontsize=10, color=C3[i - 1],
               bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec=C3[i - 1]))
    # vector picture of an assembly (or the obstruction)
    ax = fig.add_axes([x0 + 0.14, Yb + 0.2, 0.09, 0.17]); ax.set_aspect("equal"); ax.axis("off")
    ax.axhline(0, color=GRID, lw=0.6); ax.axvline(0, color=GRID, lw=0.6)
    if k == 0:
        a1 = np.array([1, 0.5]); vs = [a1, 2 * a1, -a1]
        for i in (1, 2, 0):
            arr(ax, (0, 0), tuple(vs[i]), C3[i], lw=3.2 if i == 0 else 1.8, ms=9)
        ax.set_xlim(-1.6, 2.6); ax.set_ylim(-1.6, 2.6)
    elif k == 1:
        for v, c in [((2, 1), C3[0]), ((1, 2), C3[1])]:
            t = np.linspace(-1.1, 1.1, 2)
            ax.plot(t * v[0], t * v[1], color=c, lw=2)
        ax.scatter(0, 0, s=30, color=BAD, zorder=3)
        ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.6, 2.6)
    elif k == 2:
        # going around the cycle the offsets do not close: (1,0) + (0,1) + (0,0) = (1,1)
        pts = [np.array([0, 0]), np.array([1, 0]), np.array([1, 1]), np.array([1, 1])]
        arr(ax, (0, 0), (1, 0), C3[0], lw=1.8, ms=9); arr(ax, (1, 0), (1, 1), C3[1], lw=1.8, ms=9)
        ax.plot([1, 0], [1, 0], color=BAD, lw=1.4, ls="--")
        ax.text(0.35, 0.72, "gap\n(1,1)", color=BAD, fontsize=8.5, ha="center")
        ax.set_xlim(-0.4, 1.6); ax.set_ylim(-0.4, 1.6)
    else:
        for i, j, c in [(0, 1, "#dfe7f0"), (1, 2, "#efe4d8")]:
            ax.add_patch(Polygon([(0, 0), p[i], p[i] + p[j], p[j]], fc=c, ec=GRID, lw=0.6))
        for i, v in enumerate(p):
            arr(ax, (0, 0), tuple(v), C3[i], lw=1.8, ms=9)
        ax.set_xlim(-1.5, 3.4); ax.set_ylim(-0.4, 5.4)
    A.text(x0 + Wb / 2, Yb + 0.175, verdict, ha="center", va="top", fontsize=9.5, color=vcol)
    rows = {0: ("wedge on assemblies: 0", "every edge: compatible", "assembly: yes"),
            1: ("wedge on assemblies: 0", "edge: meet $\\neq0$, intersection $\\{0\\}$", "assembly: only 0"),
            2: ("wedge: undefined (no assembly)", "every edge: compatible alone", "assembly: none"),
            3: ("wedge on assemblies: $15+\\dots$", "every edge: compatible", "assembly: a plane of them")}[k]
    for r, line in enumerate(rows):
        A.text(x0 + 0.012, Yb + 0.075 - 0.02 * r, line, ha="left", fontsize=8.6, color=MUTED)

fig.savefig(os.path.join(HERE, "fig_meetops.png"), dpi=200, facecolor=BG)
print("written fig_meetops.png")
