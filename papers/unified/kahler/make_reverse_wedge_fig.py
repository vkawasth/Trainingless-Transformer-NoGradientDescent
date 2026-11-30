#!/usr/bin/env python3
"""Fig. fig:reversewedge (2026-11-27): information from edge to centre and from centre to edge.

Two panels on one three-layer hierarchy (roads -> cities -> country): the upward aggregation and the downward,
context-conditioned allocation, with the correctness test of each layer and the coherence loop. The inset shows
the exact three-state example of the paper (RW2). Proposition numbers are read from the compiled paper (.aux).
"""
import os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
aux = open(os.path.join(HERE, "conditioned_states_kahler.aux")).read()
def num(l):
    m = re.search(r"\\newlabel\{" + re.escape(l) + r"\}\{\{([\d.]+)\}", aux)
    return m.group(1) if m else "?"
P_SIL, P_BAY, P_ROUND, T_HIER, P_EXT = (num("prop:silence"), num("prop:bayesadj"), num("prop:contractround"),
                                        num("thm:hiercoh"), num("prop:exteffect"))

BG, INK, MUTED, GRID = "#FAFAF7", "#2b2b2b", "#6b6b6b", "#d9d9d4"
UP, DOWN, OK = "#3b5b92", "#c8641e", "#1b7f79"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "text.color": INK, "font.size": 10})

def arrow(ax, p, q, color=INK, lw=1.3, ls="-", ms=11, cs="arc3"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=cs, shrinkA=9, shrinkB=9, zorder=2))

def node(ax, xy, text, ec):
    ax.text(*xy, text, ha="center", va="center", fontsize=10, zorder=4,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=ec, lw=1.3))

fig = plt.figure(figsize=(16, 8.4), facecolor=BG)
A = fig.add_axes([0, 0, 1, 1]); A.set_xlim(0, 1); A.set_ylim(0, 1); A.axis("off")
A.text(0.5, 0.965, "Edge to centre and centre to edge on one hierarchy", ha="center", fontsize=17, weight="bold")

def tree(x0, color, up):
    country = (x0 + 0.19, 0.78)
    cities = [(x0 + 0.06, 0.55), (x0 + 0.19, 0.55), (x0 + 0.32, 0.55)]
    roads = [(cx + dx, 0.3) for cx, _ in cities for dx in (-0.035, 0.035)]
    for k, c in enumerate(cities):
        for r in roads[2 * k:2 * k + 2]:
            arrow(A, r, c, color) if up else arrow(A, c, r, color)
        arrow(A, c, country, color) if up else arrow(A, country, c, color)
    return country, cities, roads

# layer labels and correctness tests (between the panels)
layers = [(0.78, "Country (root)", "order-$k$ aggregate\ntest: $\\alpha_w(\\hat a)=R$ (exact)\nor $\\lambda R,\\ \\lambda\\geq 1$ (covering)"),
          (0.55, "Cities (centres)", "order-1 aggregate\ntest: target $t_v\\in F_v$\n(reachable from below)"),
          (0.3, "Roads (sources)", "free tangent changes\ntest: the pieces sum\nto the city target")]
for y, name, test in layers:
    A.text(0.5, y + 0.035, name, ha="center", fontsize=11.5, weight="bold")
    A.text(0.5, y + 0.005, test, ha="center", va="top", fontsize=9.3, color=MUTED)

# ---- left: upward
A.text(0.21, 0.885, "Upward: aggregation (edge \u2192 centre)", ha="center", fontsize=13, weight="bold", color=UP)
country, cities, roads = tree(0.02, UP, True)
node(A, country, r"$A^{(k)}=\sum w_I\,a_{i_1}\wedge\cdots\wedge a_{i_k}$", UP)
for k, c in enumerate(cities):
    node(A, c, r"$e_%d=\sum_r w_r\,u_rK_r$" % (k + 1), UP)
for k, r in enumerate(roads):
    node(A, r, r"$u_{%d}$" % (k + 1), UP)
A.text(0.21, 0.665, r"$a_i=e_iK_i$ (transport, Prop. %s)" % P_EXT, ha="center", va="center", fontsize=9.5, color=UP,
       zorder=5, bbox=dict(boxstyle="round,pad=0.2", fc=BG, ec="none"))
A.text(0.21, 0.2, "many-to-one: different road changes give the same $A$;\n"
       "zero aggregate is not collinearity (Prop. %s)" % P_SIL, ha="center", va="top", fontsize=9.5)

# ---- right: downward
A.text(0.76, 0.885, "Downward: allocation (centre \u2192 edge)", ha="center", fontsize=13, weight="bold", color=DOWN)
country, cities, roads = tree(0.57, DOWN, False)
node(A, country, r"requirement $R$;  $\hat a_i=\iota_{c_i^\flat}R/\sqrt{\kappa}$", DOWN)
for k, c in enumerate(cities):
    node(A, c, r"$t_%d=L_%d^{*}(L_%dL_%d^{*})^{+}\hat a_%d$" % ((k + 1,) * 5), DOWN)
for k, r in enumerate(roads):
    node(A, r, r"$\hat u_{%d}$" % (k + 1), DOWN)
A.text(0.76, 0.665, "context $c_i$ from the siblings; minimal-norm\nright inverse, not Bayes reversal (Prop. %s)" % P_BAY,
       ha="center", va="center", fontsize=9.2, color=DOWN, zorder=5, bbox=dict(boxstyle="round,pad=0.2", fc=BG, ec="none"))
A.text(0.76, 0.2, "order 1 below the root: linear, minimal-norm splits;\nthe only nonlinear step is at the root (Thm. %s)" % T_HIER,
       ha="center", va="top", fontsize=9.5)

# ---- coherence loop
arrow(A, (0.952, 0.27), (0.952, 0.79), OK, lw=1.6, ls="--")
A.text(0.972, 0.53, "coherence: rebuild and re-aggregate $= R$", ha="center", va="center", fontsize=9.5, color=OK, rotation=90)

# ---- inset: exact example
A.add_patch(FancyBboxPatch((0.035, 0.03), 0.93, 0.085, boxstyle="round,pad=0,rounding_size=0.01", fc="white", ec=GRID))
A.text(0.5, 0.093, "Exact three-state example (uniform centre, unit weights): $a=(b_1,\\ b_2,\\ b_1+b_2)$, $A=b_1\\wedge b_2$; "
       "contexts $b_1+2b_2,\\ b_2,\\ -b_1-b_2$", ha="center", fontsize=10)
A.text(0.5, 0.055, "allocations $\\hat a=(-9b_1,\\ -6b_1-3b_2,\\ 3b_1-3b_2)$ re-aggregate to $81A$, with $\\kappa=\\langle\\alpha_w(c),A\\rangle=81$; "
       "dividing by $\\sqrt{\\kappa}=9$ makes the round trip exact (Prop. %s)" % P_ROUND, ha="center", fontsize=10)

fig.savefig(os.path.join(HERE, "fig_reversewedge.png"), dpi=200, facecolor=BG)
print("written fig_reversewedge.png")
