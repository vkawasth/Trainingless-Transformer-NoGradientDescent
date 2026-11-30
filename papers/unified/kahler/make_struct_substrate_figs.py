#!/usr/bin/env python3
"""Exact redraws of Figs. fig:gsthird and fig:gssubstrate (2026-11-27), light background.

Geometry is drawn from the actual data: the three circles of the dP6 fan on T^2 = R^2/Z^2, the true
angles of the six arc-ends at p, the alternation of sectors f1/f2, the exit-path Hom counts, the
Theta = pi double points, and the full strong exceptional collection of thm:exitdp6.
Proposition numbers are read from the compiled paper (.aux).
"""
import os, re, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, FancyBboxPatch, Circle, Wedge
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = os.path.dirname(os.path.abspath(__file__))
aux = open(os.path.join(HERE, "conditioned_states_kahler.aux")).read()
def num(l):
    return re.search(r"\\newlabel\{" + re.escape(l) + r"\}\{\{([\d.]+)\}", aux).group(1)
P_HIDE, P_CONTR, P_NOISE, P_OBF = num("prop:wedgehide"), num("prop:contrasts"), num("prop:noisewedge"), num("prop:obfusc")
T_EXIT, P_CONOR, P_NOHIST, TAB_EV = num("thm:exitdp6"), num("prop:fltzconormal"), num("prop:nohistory"), num("tab:events")

BG, INK, MUTED, GRID = "#FAFAF7", "#2b2b2b", "#6b6b6b", "#d9d9d4"
TEAL, ORANGE, BLUE, OLIVE, PLUM = "#1b7f79", "#c8641e", "#3b5b92", "#6b7a2a", "#8a4f7d"
F1C, F2C = "#e6efe9", "#f3e9df"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "text.color": INK,
                     "axes.edgecolor": INK, "font.size": 10})

def arrow(ax, p, q, color=INK, lw=1.2, style="-|>", ls="-", ms=10, cs="arc3", z=3):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 linestyle=ls, connectionstyle=cs, zorder=z, shrinkA=0, shrinkB=0))

def box(ax, x, y, w, h, fc="white", ec=GRID, lw=1.0, r=0.012):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=1))

# =====================================================================================
# Figure B: fixed substrate, moving data
# =====================================================================================
def fig_substrate(path):
    fig = plt.figure(figsize=(16, 10.4), facecolor=BG)
    A = fig.add_axes([0, 0, 1, 1]); A.set_xlim(0, 1); A.set_ylim(0, 1); A.axis("off")
    A.text(0.5, 0.975, r"Fixed substrate, moving data: the wrapped/constructible picture for $\mathrm{dP}_6$",
           ha="center", va="center", fontsize=17, weight="bold")
    # tier frames
    tiers = [(0.865, 0.088, "Tier 3"), (0.556, 0.294, "Tier 2"), (0.125, 0.395, "Tier 1")]
    for y, h, name in tiers:
        box(A, 0.01, y, 0.98, h, fc="#f2f2ee", ec=GRID)
        A.text(0.018, y + h - 0.012, name, ha="left", va="top", fontsize=11, color=MUTED)

    # ---------------- Tier 3
    tri = np.array([[0.13, 0.877], [0.17, 0.877], [0.15, 0.935]])
    A.add_patch(Polygon(tri, closed=True, fc="white", ec=INK, lw=1.0))
    A.text(0.20, 0.925, "Probability fibre at a centre (invisible to the mirror)", fontsize=12.5, weight="bold", va="center")
    A.text(0.20, 0.892, r"order 1: $a_i$     order 2: $a_i\wedge a_j$     order 3: $a_i\wedge a_j\wedge a_k$     "
           , fontsize=11, va="center")
    A.text(0.20, 0.872, r"signed moments vanish for orientation-free noise (Prop. %s)" % P_NOISE, fontsize=9.5, va="center", color=MUTED)
    A.text(0.87, 0.91, "the mirror sees only margins\n" + r"(Prop. %s): no direct arrow down" % P_CONTR,
           fontsize=10, ha="center", va="center", color=MUTED)
    arrow(A, (0.74, 0.93), (0.74, 0.875), color=MUTED, ls="--")
    A.plot([0.732, 0.748], [0.895, 0.91], color="#b03a2e", lw=2); A.plot([0.732, 0.748], [0.91, 0.895], color="#b03a2e", lw=2)

    # ---------------- Tier 2: complex plane with six critical values and straight vanishing paths
    ax = fig.add_axes([0.035, 0.6, 0.27, 0.225]); ax.set_facecolor("white")
    vals = [(1.0, 1.55), (1.6, 0.85), (2.1, 0.25), (1.5, -0.45), (2.4, -1.0), (1.1, -1.5)]
    cols = [TEAL, ORANGE, BLUE, OLIVE, PLUM, "#9a7b1c"]
    base = (-2.3, 0.0)
    for k, (v, c) in enumerate(zip(vals, cols)):
        ax.plot([base[0], v[0]], [base[1], v[1]], color=GRID if False else "#9a9a94", lw=1.0, zorder=1)
        ax.scatter(*v, s=55, color=c, zorder=3, edgecolor="white", lw=0.8)
        ax.text(v[0] + 0.12, v[1], r"$W_m(z_%d)$" % (k + 1), fontsize=9.5, va="center")
        t = np.linspace(0, 1, 20); ax.plot(v[0] - 0.35 * t, v[1] - 0.18 * np.sin(3 * t), ls=":", color=c, lw=1)
    ax.scatter(*base, s=25, color=INK, zorder=3)
    ax.text(base[0], base[1] - 0.3, r"base point, $\mathrm{Re}\to-\infty$", fontsize=8.5, ha="left")
    ax.axhline(0, color=GRID, lw=0.7, zorder=0); ax.axvline(0, color=GRID, lw=0.7, zorder=0)
    ax.set_xlim(-2.6, 3.4); ax.set_ylim(-2.0, 2.0); ax.set_xticks([]); ax.set_yticks([])
    ax.text(-2.5, 1.75, r"$\mathbb{C}$", fontsize=12); ax.text(3.25, 0.08, "Re", fontsize=8, ha="right", color=MUTED)
    ax.text(0.05, 1.8, "Im", fontsize=8, color=MUTED)
    A.text(0.17, 0.565, "critical values with straight vanishing paths; dotted: motion as the margins vary",
           fontsize=9, ha="center", va="bottom", color=MUTED)
    A.text(0.56, 0.825, "Moving Lefschetz data (coefficients = margins)", fontsize=13, weight="bold", ha="center")

    # event icons
    ex = [0.37, 0.455, 0.545, 0.645]
    ey = 0.71
    # tie: two values aligned at equal real part
    A.scatter([ex[0], ex[0]], [ey + 0.035, ey - 0.035], s=60, color=[TEAL, ORANGE], zorder=3)
    A.plot([ex[0], ex[0]], [ey - 0.035, ey + 0.035], color=MUTED, lw=0.8, ls=":")
    # Stokes crossing: value crosses another's path
    A.plot([ex[1] - 0.045, ex[1] + 0.03], [ey - 0.04, ey + 0.035], color="#9a9a94", lw=1.0)
    A.scatter([ex[1] + 0.03], [ey + 0.035], s=45, color=BLUE, zorder=3)
    A.scatter([ex[1] - 0.005], [ey + 0.002], s=60, color=ORANGE, zorder=4)
    arrow(A, (ex[1] - 0.03, ey + 0.03), (ex[1] + 0.02, ey - 0.03), color=ORANGE, lw=1.1, ms=8)
    # caustic: two critical points coalesce
    A.scatter([ex[2] - 0.03, ex[2] - 0.03], [ey + 0.03, ey - 0.03], s=45, color=[OLIVE, PLUM], zorder=3)
    arrow(A, (ex[2] - 0.025, ey + 0.025), (ex[2] + 0.025, ey + 0.004), color=MUTED, lw=0.9, ms=7)
    arrow(A, (ex[2] - 0.025, ey - 0.025), (ex[2] + 0.025, ey - 0.004), color=MUTED, lw=0.9, ms=7)
    A.add_patch(Circle((ex[2] + 0.035, ey), 0.011, fc="white", ec=INK, lw=1.2, zorder=3))
    # support wall: hexagon -> pentagon
    hexv = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]
    s = 0.017
    A.add_patch(Polygon([(ex[3] - 0.03 + s * x, ey + s * y) for x, y in hexv], fc="white", ec=INK, lw=1))
    A.add_patch(Polygon([(ex[3] + 0.035 + s * x, ey + s * y) for x, y in hexv if (x, y) != (1, 1)], fc="white", ec=INK, lw=1))
    arrow(A, (ex[3] - 0.006, ey), (ex[3] + 0.012, ey), lw=0.9, ms=7)
    labs = [("tie", "trivial jump;\ncategory unchanged"),
            ("Stokes crossing", "basis mutates;\ncategory unchanged"),
            ("caustic", "presentation degenerates;\ncategory unchanged"),
            ("support wall", r"coefficient $\to 0$;" + "\n" + r"$\mathrm{dP}_6\to\mathrm{dP}_7$")]
    for x, (t, d) in zip(ex, labs):
        A.text(x, ey - 0.07, t, ha="center", fontsize=10.5, weight="bold")
        A.text(x, ey - 0.085, d, ha="center", va="top", fontsize=9, color=MUTED)
    A.text(0.51, 0.572, r"Lefschetz data move; the substrate below does not (Table %s)" % TAB_EV, fontsize=10.5, ha="center")
    # right: margins region vs complex loop
    A.plot([0.735, 0.735], [0.56, 0.83], color=GRID, lw=1)
    th = np.linspace(0, 2 * np.pi, 100)
    A.fill(0.80 + 0.035 * np.cos(th) * 1.2, 0.72 + 0.045 * np.sin(th), color="#dfe7f0", ec=BLUE, lw=1)
    A.text(0.80, 0.72, "real\npositive\nmargins", ha="center", va="center", fontsize=8.5)
    A.text(0.80, 0.635, "contractible: canonical\nidentification, no monodromy\n" + r"(Prop. %s)" % P_NOHIST,
           ha="center", va="top", fontsize=9)
    A.scatter([0.92], [0.72], marker="x", color=INK, s=30)
    A.plot(0.92 + 0.035 * np.cos(th[:90]), 0.72 + 0.045 * np.sin(th[:90]), color=ORANGE, lw=1.4)
    arrow(A, (0.92 + 0.035 * np.cos(th[88]), 0.72 + 0.045 * np.sin(th[88])),
          (0.92 + 0.035 * np.cos(th[95]), 0.72 + 0.045 * np.sin(th[95])), color=ORANGE, ms=9)
    A.text(0.92, 0.635, "complex coefficient loop:\n" + r"autoequivalence $\otimes\,\mathcal{O}(D_k)$" + "\n(Study 70)",
           ha="center", va="top", fontsize=9)

    # arrow tier 2 -> tier 1
    arrow(A, (0.5, 0.556), (0.5, 0.52))
    A.text(0.507, 0.538, r"$\mathcal{FS}(W_m)=\mathcal{W}((\mathbb{C}^*)^2,W_m^{-1}(-\infty))$; stop isotopic across margins (GKS)",
           fontsize=9.5, va="center", color=MUTED)

    # ---------------- Tier 1 left: torus square
    ax = fig.add_axes([0.03, 0.165, 0.2, 0.3]); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Polygon([(0, 0), (1, 0), (0, 1)], fc=F1C, ec="none"))
    ax.add_patch(Polygon([(1, 0), (1, 1), (0, 1)], fc=F2C, ec="none"))
    ax.plot([0, 0], [0, 1], color=TEAL, lw=2.4); ax.plot([1, 1], [0, 1], color=TEAL, lw=2.4)
    ax.plot([0, 1], [0, 0], color=ORANGE, lw=2.4); ax.plot([0, 1], [1, 1], color=ORANGE, lw=2.4)
    ax.plot([1, 0], [0, 1], color=BLUE, lw=2.4)
    for x, y in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        ax.scatter(x, y, s=45, color=INK, zorder=5)
        ax.text(x + (-0.07 if x == 0 else 0.07), y + (-0.07 if y == 0 else 0.07), "$p$", ha="center", va="center", fontsize=12)
    # identification marks
    for x in (0, 1):
        ax.annotate("", (x, 0.58), (x, 0.42), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.5))
    for y in (0, 1):
        ax.annotate("", (0.58, y), (0.42, y), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.5))
        ax.annotate("", (0.66, y), (0.50, y), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.5))
    ax.text(-0.1, 0.28, r"$a_1$", color=TEAL, fontsize=12, ha="center"); ax.text(1.1, 0.28, r"$a_1$", color=TEAL, fontsize=12, ha="center")
    ax.text(0.28, -0.09, r"$a_2$", color=ORANGE, fontsize=12, ha="center"); ax.text(0.28, 1.06, r"$a_2$", color=ORANGE, fontsize=12, ha="center")
    ax.text(0.55, 0.52, r"$a_3$", color=BLUE, fontsize=12)
    ax.text(0.27, 0.27, r"$f_1$", fontsize=15, ha="center", va="center")
    ax.text(0.73, 0.73, r"$f_2$", fontsize=15, ha="center", va="center")
    ax.text(0.5, 1.2, r"$T^2=M_{\mathbb{R}}/M$, $\Theta\equiv 0$", ha="center", fontsize=11)
    ax.text(0.5, -0.24, r"$C_1:x=0$ (teal), $C_2:y=0$ (orange)," + "\n" + r"$C_3:x+y=0$ (blue)", ha="center", va="top", fontsize=9)
    ax.set_xlim(-0.2, 1.2); ax.set_ylim(-0.5, 1.28)

    # inset: the star at p with true angles
    ax = fig.add_axes([0.215, 0.3, 0.125, 0.17]); ax.set_aspect("equal"); ax.axis("off")
    ends = [(0, ORANGE, "$a_2$"), (90, TEAL, "$a_1$"), (135, BLUE, "$a_3$"), (180, ORANGE, "$a_2$"), (270, TEAL, "$a_1$"), (315, BLUE, "$a_3$")]
    secs = [(0, 90, "$f_1$", F1C), (90, 135, "$f_2$", F2C), (135, 180, "$f_1$", F1C), (180, 270, "$f_2$", F2C),
            (270, 315, "$f_1$", F1C), (315, 360, "$f_2$", F2C)]
    for a0, a1, lab, c in secs:
        ax.add_patch(Wedge((0, 0), 1, a0, a1, fc=c, ec="none"))
        m = math.radians((a0 + a1) / 2)
        ax.text(0.68 * math.cos(m), 0.68 * math.sin(m), lab, ha="center", va="center", fontsize=9.5)
    for a, c, lab in ends:
        r = math.radians(a)
        ax.plot([0, math.cos(r)], [0, math.sin(r)], color=c, lw=2)
        ax.text(1.17 * math.cos(r), 1.17 * math.sin(r), lab, color=c, ha="center", va="center", fontsize=9)
    ax.add_patch(Circle((0, 0), 1, fc="none", ec=MUTED, lw=0.8))
    ax.scatter(0, 0, s=30, color=INK, zorder=5)
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.35, 1.35)
    A.text(0.2775, 0.298, "link of $p$: six ends, sectors\nalternate $f_1,f_2$; over $p$ every\ncovector is allowed",
           ha="center", va="top", fontsize=8.5)

    # inset: Theta = pi normalization
    ax = fig.add_axes([0.24, 0.17, 0.075, 0.075]); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Polygon([(0, 0), (1, 0), (1, 1), (0, 1)], fc="white", ec=MUTED, lw=0.8))
    ax.plot([0.5, 0.5], [0, 1], color=TEAL, lw=1.6); ax.plot([0, 1], [0.5, 0.5], color=ORANGE, lw=1.6)
    ax.plot([0.5, 0], [0, 0.5], color=BLUE, lw=1.6); ax.plot([1, 0.5], [0.5, 1], color=BLUE, lw=1.6)
    for x, y in [(0.5, 0.5), (0.5, 0), (0, 0.5)]:
        ax.scatter(x, y, s=22, color=INK, zorder=5)
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
    A.text(0.2775, 0.163, r"our stop at $-\infty$ ($\Theta\equiv\pi$): three double points," + "\nhalf-cone conditions; equivalent by isotopy (cited)",
           ha="center", va="top", fontsize=8.2, color=MUTED)
    A.text(0.17, 0.503, r"Fixed substrate $\mathrm{Sh}_{\Lambda_\Sigma}(T^2)$", fontsize=13, weight="bold", ha="center")
    A.text(0.17, 0.485, r"$\Lambda_\Sigma$ = conormals of 1 point, 3 arcs, 2 faces (Prop. %s)" % P_CONOR, fontsize=9.5, ha="center")

    # ---------------- Tier 1 middle: exit-path quiver
    A.text(0.515, 0.503, "Exit-path category (6 objects, directed)", fontsize=13, weight="bold", ha="center")
    P = (0.41, 0.33); Ap = [(0.505, 0.42), (0.505, 0.33), (0.505, 0.24)]; Fp = [(0.62, 0.38), (0.62, 0.28)]
    acol = [TEAL, ORANGE, BLUE]
    def node(xy, lab, c=INK):
        A.add_patch(Circle(xy, 0.016, fc="white", ec=c, lw=1.6, zorder=4, transform=A.transData))
        A.text(*xy, lab, ha="center", va="center", fontsize=11, zorder=5, color=c)
    for k, a in enumerate(Ap):
        for off in (-0.006, 0.006):
            arrow(A, (P[0] + 0.016, P[1] + off), (a[0] - 0.017, a[1] + off), color=acol[k], lw=1.1, ms=8)
        for f in Fp:
            arrow(A, (a[0] + 0.017, a[1]), (f[0] - 0.017, f[1]), color=MUTED, lw=1.0, ms=8)
    arrow(A, (P[0] + 0.01, P[1] - 0.015), (Fp[1][0] - 0.01, Fp[1][1] - 0.015), color=INK, ls="--", lw=1.0, ms=8, cs="arc3,rad=0.55")
    node(P, "$p$")
    for k, a in enumerate(Ap):
        node(a, "$a_%d$" % (k + 1), acol[k])
    for k, f in enumerate(Fp):
        node(f, "$f_%d$" % (k + 1))
    A.text(0.452, 0.405, "2", fontsize=10, color=MUTED); A.text(0.565, 0.415, "1", fontsize=10, color=MUTED)
    A.text(0.515, 0.18, r"Hom$(p,a_i)=2$ (ends), Hom$(a_i,f_j)=1$ (sides), Hom$(p,f_j)=3$ (corners);" + "\n"
           "each corner is reached from exactly two ends; $K_0\\cong\\mathbb{Z}^6$",
           ha="center", va="top", fontsize=9.5)
    A.text(0.56, 0.205, "dashed: 3 corners", fontsize=8.5, color=MUTED)

    # ---------------- Tier 1 right: fan and collection
    A.text(0.83, 0.503, r"Coherent side $D^b\mathrm{Coh}(\mathrm{dP}_6)$", fontsize=13, weight="bold", ha="center")
    ax = fig.add_axes([0.668, 0.25, 0.1, 0.22]); ax.set_aspect("equal"); ax.axis("off")
    hexv = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]
    ax.add_patch(Polygon(hexv, fc="#efefea", ec=MUTED, lw=0.8))
    pc = {(1, 0): TEAL, (-1, 0): TEAL, (0, 1): ORANGE, (0, -1): ORANGE, (1, 1): BLUE, (-1, -1): BLUE}
    for v in hexv:
        ax.plot([0, 1.25 * v[0]], [0, 1.25 * v[1]], color=pc[v], lw=2)
        ax.text(1.55 * v[0] + (0.15 if v == (1, 1) else 0), 1.5 * v[1], "(%d,%d)" % v, ha="center", va="center", fontsize=8)
    for i in range(-2, 3):
        for j in range(-2, 3):
            ax.scatter(i, j, s=3, color=GRID)
    ax.set_xlim(-2, 2.1); ax.set_ylim(-2, 2)
    A.text(0.718, 0.245, "fan rays in opposite pairs\n(colours = circles $C_1,C_2,C_3$)", ha="center", va="top", fontsize=8.5)
    # collection: blocks (f) -> (a) -> (p); arrows point along nonzero Hom
    xs = [0.815, 0.893, 0.963]
    L = {"f1": (xs[0], 0.40, r"$\mathcal{O}(-H)$"), "f2": (xs[0], 0.29, r"$\mathcal{O}(-2H+\sum E_i)$"),
         "a1": (xs[1], 0.42, r"$\mathcal{O}(-H+E_1)$"), "a2": (xs[1], 0.345, r"$\mathcal{O}(-H+E_2)$"),
         "a3": (xs[1], 0.27, r"$\mathcal{O}(-H+E_3)$"), "p": (xs[2], 0.345, r"$\mathcal{O}$")}
    TX = {}
    for k, (x, y, t) in L.items():
        TX[k] = A.text(x, y, t, ha="center", va="center", fontsize=9, zorder=5,
                       bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID))
    fig.canvas.draw()
    def link(u, v, color, lw, ms):
        A.add_patch(FancyArrowPatch(L[u][:2], L[v][:2], arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                    patchA=TX[u].get_bbox_patch(), patchB=TX[v].get_bbox_patch(), shrinkA=1, shrinkB=1, zorder=6))
    for k, lab in enumerate(["block 1", "block 2", "block 3"]):
        A.text(xs[k], 0.462, lab, ha="center", fontsize=8.5, color=MUTED)
    for f in ("f1", "f2"):
        for a in ("a1", "a2", "a3"):
            link(f, a, "#9a9a94", 0.9, 10)
    for a in ("a1", "a2", "a3"):
        link(a, "p", MUTED, 1.1, 11)
    A.text(0.854, 0.44, "1", fontsize=9, color=MUTED, ha="center")
    A.text(0.94, 0.392, "2", fontsize=9, color=MUTED, ha="center")
    A.text(0.893, 0.232, r"dim Hom: block 1$\to$2 is 1, 2$\to$3 is 2, 1$\to$3 is 3", ha="center", va="top", fontsize=8.5, color=MUTED)
    A.text(0.89, 0.205, r"full strong exceptional collection;" + "\n" + r"$\mathrm{Exit}^{\mathrm{op}}\cong$ collection, composition"
           "\nincluded (Thm. %s, 12 isomorphisms)" % T_EXIT, ha="center", va="top", fontsize=9.5)

    # arrows between substrate panels
    arrow(A, (0.335, 0.455), (0.39, 0.455), lw=1.3)
    A.text(0.3625, 0.462, "GPS", ha="center", fontsize=9)
    arrow(A, (0.635, 0.455), (0.67, 0.455), lw=1.3)
    A.text(0.6525, 0.462, "Thm. %s" % T_EXIT, ha="center", fontsize=9)

    # ---------------- causal strip
    steps = [r"fibre structure $h^{(1)},h^{(2)},h^{(3)}$", r"decision $d=\mathcal{D}(h^{(1)},h^{(2)},h^{(3)})$",
             r"margins $m'=\mathcal{U}(m,d)$", r"critical points $\partial W_{m'}(z_i)=0$", "event (tie, Stokes,\ncaustic, wall)"]
    xs = np.linspace(0.1, 0.9, 5)
    for k, (x, t) in enumerate(zip(xs, steps)):
        A.text(x, 0.048, t, ha="center", va="center", fontsize=10.5,
               bbox=dict(boxstyle="round,pad=0.45", fc="white", ec=INK, lw=0.9))
        if k < 4:
            arrow(A, (x + 0.09, 0.048), (xs[k + 1] - 0.09, 0.048), lw=1.2)
    A.text(0.5, 0.1, "the only route from the fibre to the mirror passes through a decision that changes margins",
           ha="center", fontsize=10, color=MUTED, style="italic")
    fig.savefig(path, dpi=200, facecolor=BG)
    plt.close(fig)

# =====================================================================================
# Figure A: the third-order mechanism
# =====================================================================================
def fig_third(path):
    fig = plt.figure(figsize=(16, 8.6), facecolor=BG)
    A = fig.add_axes([0, 0, 1, 1]); A.set_xlim(0, 1); A.set_ylim(0, 1); A.axis("off")
    A.text(0.5, 0.965, "Beyond pairwise dependence: how a third-order structure reaches the mirror",
           ha="center", fontsize=17, weight="bold")
    A.text(0.5, 0.925, "fibre structure  \u2192  decision  \u2192  margin update  \u2192  critical-point motion  \u2192  event; the substrate stays fixed",
           ha="center", fontsize=11.5, color=MUTED)
    heads = ["1. Four sources", "2. Orders in the tangent space", "3. What a low-order\nsummary sees",
             "4. Decision gate", "5. Critical values move", "6. Fixed substrate"]
    hx = [0.085, 0.27, 0.455, 0.6, 0.76, 0.925]
    for x, h in zip(hx, heads):
        A.text(x, 0.875, h, ha="center", va="top", fontsize=12, weight="bold")

    # panel 1: four stations -> centre with four states
    cols = [TEAL, ORANGE, BLUE, PLUM]
    names = ["station 1", "station 2", "station 3", "station 4"]
    cy = 0.5
    for k in range(4):
        y = 0.75 - 0.15 * k
        A.add_patch(Circle((0.035, y), 0.018, fc="white", ec=cols[k], lw=1.8))
        A.text(0.035, y, "S%d" % (k + 1), ha="center", va="center", fontsize=9)
        arrow(A, (0.055, y), (0.125, cy + 0.03 * (1.5 - k)), color=cols[k], lw=1.5)
        A.text(0.088, (y + cy) / 2 + 0.03, "$a_%d$" % (k + 1), color=cols[k], fontsize=11)
    box(A, 0.128, 0.38, 0.06, 0.24, fc="white", ec=INK)
    for k, s in enumerate(["dry", "normal", "above-\nnormal", "extreme"]):
        A.text(0.158, 0.585 - 0.06 * k, s, ha="center", va="center", fontsize=8.3)
    A.text(0.158, 0.36, "centre: 4 states", ha="center", va="top", fontsize=9)
    A.text(0.1, 0.25, "four branches deliver\ndirected effects $a_i$ to a\ncentre whose tangent space\n"
           r"$T$ has dimension $3$", ha="center", va="top", fontsize=9.5)

    # panel 2: 3D tangent space
    ax = fig.add_axes([0.195, 0.47, 0.15, 0.36], projection="3d"); ax.set_facecolor(BG)
    ax.xaxis.set_pane_color((1, 1, 1, 0)); ax.yaxis.set_pane_color((1, 1, 1, 0)); ax.zaxis.set_pane_color((1, 1, 1, 0))
    ax.set_axis_off()
    vs = [np.array([1, 0.15, 0.1]), np.array([0.25, 1, 0.1]), np.array([0.15, 0.2, 1])]
    for v, c, l in zip(vs, [TEAL, ORANGE, BLUE], ["$a_i$", "$a_j$", "$a_k$"]):
        ax.quiver(0, 0, 0, *v, color=c, lw=2, arrow_length_ratio=0.12)
        ax.text(*(1.12 * v), l, color=c, fontsize=11)
    u, v, w = vs
    faces = [[0 * u, u, u + v, v], [w, u + w, u + v + w, v + w], [0 * u, u, u + w, w], [v, u + v, u + v + w, v + w],
             [0 * u, v, v + w, w], [u, u + v, u + v + w, u + w]]
    ax.add_collection3d(Poly3DCollection(faces, facecolor="#cdd9ea", edgecolor=BLUE, alpha=0.25, lw=0.6))
    ax.set_xlim(0, 1.3); ax.set_ylim(0, 1.3); ax.set_zlim(0, 1.3); ax.view_init(18, -60)
    A.text(0.27, 0.46, "order 1: $a_i$, one direction\n"
           r"order 2: $a_i\wedge a_j$, an oriented area" "\n"
           r"order 3: $a_i\wedge a_j\wedge a_k$, an oriented" "\n" "volume (shaded parallelepiped)",
           ha="center", va="top", fontsize=9.5)
    A.text(0.27, 0.3, "structure = a reproducible signed\norientation beyond orientation-free\nnoise; one nonzero wedge is not\n"
           "evidence (Props. %s, %s)" % (P_NOISE, P_OBF), ha="center", va="top", fontsize=9, color=MUTED)

    # panel 3: low-order summary
    bars = [("order 1", 0.8, True), ("order 2", 0.6, True), ("order 3", 0.45, False)]
    for k, (lab, h, vis) in enumerate(bars):
        x = 0.415 + 0.03 * k
        A.add_patch(Polygon([(x, 0.45), (x + 0.02, 0.45), (x + 0.02, 0.45 + 0.3 * h), (x, 0.45 + 0.3 * h)],
                            fc=(BLUE if vis else "white"), ec=BLUE, lw=1.2, hatch=None if vis else "///"))
        A.text(x + 0.01, 0.43, lab, ha="center", va="top", fontsize=8.5, rotation=0)
    A.text(0.455, 0.36, "with four or more routes and\nnon-uniform weights, the order-3\npart can be invisible to orders 1-2\n"
           "(Prop. %s); hatched = not seen" % P_HIDE, ha="center", va="top", fontsize=9)

    # panel 4: decision gate
    box(A, 0.552, 0.5, 0.096, 0.2, fc="white", ec=INK)
    A.text(0.6, 0.66, r"$d=\mathcal{D}(h^{(1)},h^{(2)},h^{(3)})$", ha="center", fontsize=9)
    A.plot([0.565, 0.635], [0.6, 0.6], color=ORANGE, lw=1.5, ls="--")
    A.text(0.6, 0.607, r"threshold $\theta$", ha="center", fontsize=8.5, color=ORANGE)
    A.text(0.6, 0.545, r"$m'=\mathcal{U}(m,d)$", ha="center", fontsize=9.5)
    arrow(A, (0.505, 0.6), (0.55, 0.6), lw=1.3)
    arrow(A, (0.65, 0.6), (0.689, 0.6), lw=1.3)
    A.text(0.6, 0.47, "a decision-maker watching\norders up to 2 acts on a\nthreshold; only the decision\n"
           "changes the margins\n(Prop. %s)" % P_CONTR, ha="center", va="top", fontsize=9)

    # panel 5: critical values move, two collide (caustic)
    ax = fig.add_axes([0.69, 0.47, 0.14, 0.34]); ax.set_facecolor("white")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GRID)
    pts0 = [(0.2, 0.8), (0.5, 0.75), (0.75, 0.55), (0.3, 0.35), (0.62, 0.25), (0.45, 0.1)]
    cc = [TEAL, ORANGE, BLUE, OLIVE, PLUM, "#9a7b1c"]
    for k, (p, c) in enumerate(zip(pts0, cc)):
        if k in (3, 4):
            continue
        ax.scatter(*p, s=40, color=c, zorder=3)
    meet = (0.47, 0.3)
    for k in (3, 4):
        p = pts0[k]
        t = np.linspace(0, 1, 30)
        ax.plot(p[0] + (meet[0] - p[0]) * t, p[1] + (meet[1] - p[1]) * t + 0.04 * np.sin(np.pi * t), color=cc[k], ls=":")
        ax.scatter(*p, s=40, color=cc[k], zorder=3)
    ax.add_patch(Circle(meet, 0.04, fc="white", ec=INK, lw=1.3, zorder=4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.03, 0.93, r"critical values of $W_{m'}$", fontsize=8.5, color=MUTED)
    A.text(0.76, 0.45, "as the margins move, critical\npoints move; two coalescing\npoints form a caustic", ha="center", va="top", fontsize=9)

    # panel 6: fixed substrate (hexagon fan)
    ax = fig.add_axes([0.87, 0.53, 0.11, 0.25]); ax.set_aspect("equal"); ax.axis("off")
    hexv = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]
    ax.add_patch(Polygon(hexv, fc="#efefea", ec=MUTED, lw=0.8))
    pc = {(1, 0): TEAL, (-1, 0): TEAL, (0, 1): ORANGE, (0, -1): ORANGE, (1, 1): BLUE, (-1, -1): BLUE}
    for v in hexv:
        ax.plot([0, 1.25 * v[0]], [0, 1.25 * v[1]], color=pc[v], lw=2)
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
    A.text(0.925, 0.47, r"toric $\mathrm{dP}_6$ fan: the category" "\n" r"$D^b\mathrm{Coh}(\mathrm{dP}_6)$ stays fixed;" "\n"
           "the Lefschetz data on it\nevolve (Thm. %s)" % T_EXIT, ha="center", va="top", fontsize=9)

    A.plot([0.03, 0.97], [0.14, 0.14], color=GRID, lw=1)
    A.text(0.5, 0.09, "A higher-order structure becomes geometrically consequential only when a decision converts it into a change of margins.",
           ha="center", fontsize=12.5, weight="bold")
    A.text(0.5, 0.045, r"$a_i$: directed effect of branch $i$;   $\theta$: decision threshold;   $m$: margins;   "
           r"$W_m$: potential of the margins;   caustic: a collision of critical points",
           ha="center", fontsize=10, color=MUTED)
    fig.savefig(path, dpi=200, facecolor=BG)
    plt.close(fig)

if __name__ == "__main__":
    fig_third(os.path.join(HERE, "gs_thirdorder.png"))
    fig_substrate(os.path.join(HERE, "gs_substrate.png"))
    print("written gs_thirdorder.png, gs_substrate.png")
