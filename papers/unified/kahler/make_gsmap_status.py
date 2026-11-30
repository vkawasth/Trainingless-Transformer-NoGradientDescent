"""Exact status map of the information-state geometry -> gsmap_status.png (placed after the abstract, next to the AI overview).
Version 2 (2026-11-26): redrawn in the eight-column layout of the author's second Gemini picture ("From evidence to possibility,
geometry and decision"), with its statuses corrected. Every arrow carries the status of the result behind it (proved /
computer-assisted / conjectural / open) and its proposition number. The columns are views, not a pipeline: arrows between
neighbouring columns are drawn only where a result links them, and the long links run in labelled lanes above and below.
Structure: a FORK. Decisions: evidence -> credal set -> decision map. Geometry: evidence -> margins -> toric/Fisher -> mirror ->
thimbles -> braids. The mirror depends on the margins only, so disclosures inside a credal fibre never reach columns 3-6.
Proposition numbers are read from conditioned_states_kahler.aux. Mini-pictures are schematic except where marked exact
(the 2x3 table, the hexagon Newton polygon of the dP6 mirror and its six critical values at the stated margins)."""
import os, re, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle, Wedge, Rectangle
HERE = os.path.dirname(os.path.abspath(__file__))
aux = open(os.path.join(HERE, "conditioned_states_kahler.aux")).read()
def num(lbl): return re.search(r"\\newlabel\{" + re.escape(lbl) + r"\}\{\{(\d+)\}", aux).group(1)
N = {k: num(k) for k in ("prop:lift", "prop:liftgraph", "prop:fisher", "prop:withhold", "prop:galois23", "prop:selectorlink",
                         "prop:localbraid", "thm:determination", "prop:poison88", "prop:notree", "prop:pairsgeneric",
                         "prop:tiestokes", "prop:uniformcoal", "prop:fourreal", "prop:nohistory", "prop:contrasts", "prop:folds")}
plt.rcParams.update({"font.family": "Carlito", "mathtext.fontset": "custom", "mathtext.rm": "Carlito", "mathtext.it": "Carlito:italic",
                     "mathtext.bf": "Carlito:bold"})
BG, PANEL, INK, MUTE = "#0f1a2e", "#15223a", "#eef2f7", "#a9b4c6"
PROVEN, COMP, CONJ, OPEN = "#f4f6fa", "#f0b43c", "#4fd1d9", "#ff5d5d"
LAYC = {1: "#7fa6d9", 2: "#8fb0e8", 3: "#3cc6b8", 4: "#a98bf0", 5: "#e6b24a", 6: "#d9c27a", 7: "#e07a7a", 8: "#e9d46a"}
STY = {"proven": (PROVEN, "-"), "comp": (COMP, "-"), "conj": (CONJ, (0, (6, 3))), "open": (OPEN, (0, (1.5, 2.5)))}
W, H = 20.0, 9.6
fig = plt.figure(figsize=(W, H), dpi=150); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
fig.patch.set_facecolor(BG)
ax.text(W / 2, H - 0.42, "The geometry of information: from evidence to possibility, geometry and decision", color=INK, fontsize=22, ha="center", va="center")
ax.text(W / 2, H - 0.84, "Eight views of one information state. They form a fork, not a pipeline: decisions are made on the credal branch; "
        "the mirror, its thimbles and braids see the margins only.", color=MUTE, fontsize=12.5, ha="center", va="center")
# ---------------------------------------------------------------- columns
X0, CW, GAP, Y0, PH = 0.3, 2.22, 0.21, 2.45, 5.2          # panels span y in [Y0, Y0+PH]
def cx(k): return X0 + (k - 1) * (CW + GAP)
TITLES = {1: "EVIDENCE\n& MARGINS", 2: "CREDAL\nGEOMETRY", 3: "TORIC &\nFISHER", 4: "MIRROR\nSINGULARITIES",
          5: "THIMBLE\nGEOMETRY", 6: "BRAIDS &\nMONODROMY", 7: "CONTEXTS\n& GLUING", 8: "DECISIONS"}
CHIP = {1: ("proved", PROVEN), 2: ("proved", PROVEN), 3: ("proved", PROVEN), 4: ("proved + computed", COMP),
        5: ("proved + computed", COMP), 6: ("computer-assisted", COMP), 7: ("proved on rings", PROVEN), 8: ("proved", PROVEN)}
TEXT = {
 1: ["contingency tables $T$;", "disclosures, Markov", "moves; information", "state $I$ = what has", "been disclosed;",
     "marginalisation", "$M:T\\to m$"],
 2: ["$C_I$ = laws consistent", "with what is disclosed;", "fibres $M^{-1}(m)$, bands,", "witness tables;",
     "$I\\subseteq I'\\Rightarrow C_{I'}\\subseteq C_I$", "(disclosure only", "shrinks $C_I$)"],
 3: ["toric family on", "one fibre; selectors:", "max-entropy, toric,", f"leximin (Prop. {N['prop:selectorlink']});",
     "moment map: standard", f"Fisher geometry and", f"decisions (Prop. {N['prop:fisher']})"],
 4: [f"$W_\\lambda$ sees 3 contrasts (Prop. {N['prop:contrasts']});", "count of critical points", "= normalised volume", "(theorem); positions",
     "and values computed;", f"folds, ties, escapes only", f"(Prop. {N['prop:pairsgeneric']}); caustic $\\sigma^3$",
     f"(Prop. {N['prop:localbraid']}); uniform table:", f"(1,3,2) coalescence", f"(Prop. {N['prop:uniformcoal']})"],
 5: ["Lefschetz thimbles", "(Picard-Lefschetz);", "real positive thimble", "= Part I selector;", f"$\\geq 4$ of 6 real (Prop. {N['prop:fourreal']});",
     "$n_i$ jump at Stokes", "walls; ties trivial", f"(Prop. {N['prop:tiestokes']}); basis breaks", f"at caustics, class flat (Prop. {N['prop:nohistory']});",
     f"no tree basis (Prop. {N['prop:notree']})"],
 6: ["$\\rho:\\pi_1(B^\\circ)\\to B_n$;", "$B_n\\to S_n$ forgets the", "pure-braid part (proved);",
     f"image $S_6$ (Prop. {N['prop:galois23']});", "$H\\neq B_6$ on two lines:", "computer-assisted;", "replication",
     "inconclusive (Study 92);", "$2\\times3$ only"],
 7: ["rings of local tables;", "a lift around the ring", "fails by the contextual", f"fraction (Prop. {N['prop:lift']});",
     "one cut per", "independent cycle", f"(Prop. {N['prop:liftgraph']})"],
 8: ["decision map on $C_I$;", "identified at $I$ $\\Rightarrow$", "at every $I'\\supseteq I$;", "withholding widens,",
     f"cannot mislead (Prop. {N['prop:withhold']});", f"poisoning (Prop. {N['prop:poison88']});", "value of information",
     f"(Thm {N['thm:determination']})"],
}
for k in range(1, 9):
    x = cx(k); c = LAYC[k]
    ax.add_patch(FancyBboxPatch((x, Y0), CW, PH, boxstyle="round,pad=0.02,rounding_size=0.14", fc=PANEL, ec=c, lw=1.8))
    ax.text(x + CW / 2, Y0 + PH - 0.12, f"Layer {k}", color=c, fontsize=12, ha="center", va="top")
    ax.text(x + CW / 2, Y0 + PH - 0.42, TITLES[k], color=c, fontsize=13.2, weight="bold", ha="center", va="top", linespacing=1.05)
    lab, col = CHIP[k]
    ax.text(x + CW / 2, Y0 + PH - 1.12, lab, color=BG, fontsize=9.2, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.25", fc=col, ec="none"))
    ax.text(x + 0.13, Y0 + 2.3, "\n".join(TEXT[k]), color=INK, fontsize=10.0, va="top", linespacing=1.28)
# ---------------------------------------------------------------- mini pictures (inset axes in figure coordinates)
def inset(k, h=1.45, y=None):
    y = Y0 + 2.4 if y is None else y
    a = fig.add_axes([(cx(k) + 0.12) / W, y / H, (CW - 0.24) / W, h / H]); a.set_facecolor(PANEL); a.axis("off"); return a
# 1: a 2x3 table with its margins (exact shape)
a = inset(1); a.set_xlim(0, 4.6); a.set_ylim(0, 3.4)
for i in range(2):
    for j in range(3):
        a.add_patch(Rectangle((0.2 + j, 1.6 - i * 1.0 + 0.2), 0.92, 0.92, fc="#22365a", ec=LAYC[1], lw=1))
        a.text(0.66 + j, 2.26 - i, "$n_{%d%d}$" % (i + 1, j + 1), color=INK, fontsize=9, ha="center", va="center")
for i in range(2): a.add_patch(Rectangle((3.4, 1.8 - i), 0.92, 0.92, fc="#2c4a2e", ec=LAYC[1], lw=1)); a.text(3.86, 2.26 - i, "$f_%d$" % (i + 1), color=INK, fontsize=9, ha="center", va="center")
for j in range(3): a.add_patch(Rectangle((0.2 + j, 0.05), 0.92, 0.6, fc="#2c4a2e", ec=LAYC[1], lw=1)); a.text(0.66 + j, 0.35, "$g_%d$" % (j + 1), color=INK, fontsize=9, ha="center", va="center")
a.text(2.3, 3.2, "table and margins $m=(f,g)$", color=MUTE, fontsize=8.5, ha="center", va="center")
# 2: nested credal regions on the simplex
a = inset(2); a.set_xlim(-0.05, 1.05); a.set_ylim(-0.05, 0.95); a.set_aspect("equal")
T = np.array([[0, 0], [1, 0], [0.5, 0.866]])
a.add_patch(Polygon(T, fc="#1d2c49", ec=LAYC[2], lw=1.2))
a.add_patch(Polygon([[0.22, 0.12], [0.78, 0.12], [0.62, 0.52], [0.34, 0.5]], fc="#5b7fc4", ec=INK, lw=0.8, alpha=0.55))
a.add_patch(Polygon([[0.38, 0.2], [0.62, 0.2], [0.55, 0.38], [0.42, 0.37]], fc="#e9d46a", ec=INK, lw=0.8, alpha=0.8))
a.plot([0.16, 0.86], [0.3, 0.3], color=CONJ, lw=1.4); a.text(0.9, 0.3, "fibre", color=CONJ, fontsize=8, va="center")
a.text(0.5, 0.06, "$C_I$", color=INK, fontsize=9, ha="center"); a.text(0.5, 0.27, "$C_{I'}$", color=BG, fontsize=8.5, ha="center")
# 3: a fibre polygon with entropy level sets and the max-entropy point
a = inset(3); a.set_xlim(-1.25, 1.25); a.set_ylim(-1.2, 1.05); a.set_aspect("equal")
P = np.array([[np.cos(t), np.sin(t)] for t in np.linspace(0, 2 * np.pi, 7)[:-1] + 0.3]) * [1.1, 0.95]
a.add_patch(Polygon(P, fc="#163b3a", ec=LAYC[3], lw=1.2))
for r in (0.25, 0.5, 0.75): a.add_patch(Polygon(P * r + np.array([0.08, 0.05]) * (1 - r), fc="none", ec=LAYC[3], lw=0.7, alpha=0.7))
a.plot([0.08], [0.05], "o", color=INK, ms=4); a.text(0.0, -1.15, "fibre, entropy levels", color=MUTE, fontsize=8, ha="center")
# 4: Newton hexagon of the dP6 mirror (exact) and its six lattice exponents
a = inset(4); a.set_xlim(-1.6, 1.6); a.set_ylim(-1.45, 1.35); a.set_aspect("equal")
V = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]
a.add_patch(Polygon(V, fc="#2a2450", ec=LAYC[4], lw=1.4))
for (p, q) in V: a.plot(p, q, "o", color=INK, ms=3.5)
a.plot(0, 0, "o", color=LAYC[4], ms=3.5); a.text(0, -1.38, "Newton polygon: area 3, 6 points", color=MUTE, fontsize=8, ha="center")
# 5: critical values of the 2x3 mirror and their thimble images (schematic rays; values exact at a=1)
a = inset(5); a.set_xlim(-4.2, 7.2); a.set_ylim(-3.6, 2.6)
vals = [(6, 0), (-2, 0.9), (-2, 0.0), (-2, -0.9), (-3, 0.45), (-3, -0.45)]   # cluster spread vertically for display only
for (u, v) in vals: a.plot([u, u + 0.9], [v, v - 2.6 - 0.2 * v], color=LAYC[5], lw=1.0, alpha=0.8)
for idx, (u, v) in enumerate(vals): a.plot(u, v, "o", color=INK if idx else LAYC[5], ms=4.5 if idx else 6)
a.text(6.0, 0.9, "real positive", color=LAYC[5], fontsize=8, ha="center"); a.text(1.5, 2.1, "values 6, -2 (x3), -3 (x2)", color=MUTE, fontsize=8, ha="center")
# 6: three braid strands with a sigma1 sigma2 crossing
a = inset(6); a.set_xlim(0, 4); a.set_ylim(-0.3, 2.6)
t = np.linspace(0, 1, 60); s = 0.5 - 0.5 * np.cos(np.pi * t)
cols = ["#6fa8ff", LAYC[6], "#ff9a7a"]
a.plot(t, 0.4 + s, color=cols[0], lw=2); a.plot(t, 1.4 - s, color=cols[1], lw=2); a.plot(t, 0 * t + 2.2, color=cols[2], lw=2)
a.plot(1 + t, 1.4 + 0.8 * s, color=cols[0], lw=2); a.plot(1 + t, 2.2 - 0.8 * s, color=cols[2], lw=2); a.plot(1 + t, 0 * t + 0.4, color=cols[1], lw=2)
a.plot(2 + t, 2.2 + 0 * t, color=cols[0], lw=2); a.plot(2 + t, 1.4 + 0 * t, color=cols[2], lw=2); a.plot(2 + t, 0.4 + 0 * t, color=cols[1], lw=2)
a.text(3.1, 1.3, "$\\sigma_1\\sigma_2$", color=INK, fontsize=10, va="center"); a.text(1.5, -0.2, "strands = critical values", color=MUTE, fontsize=8, ha="center")
# 7: a ring of four contexts whose lift fails around the ring
a = inset(7); a.set_xlim(-1.5, 1.5); a.set_ylim(-1.5, 1.35); a.set_aspect("equal")
for ang in (90, 0, 270, 180):
    r = np.deg2rad(ang); a.add_patch(Circle((0.8 * np.cos(r), 0.8 * np.sin(r)), 0.45, fc="#4a2632", ec=LAYC[7], lw=1.1, alpha=0.9))
a.add_patch(Wedge((0, 0), 0.32, 100, 440, width=0.05, fc=INK)); a.text(0, 0, "gap", color=OPEN, fontsize=8.5, ha="center", va="center")
a.text(0, -1.42, "lift around a ring", color=MUTE, fontsize=8, ha="center")
# 8: credal interval, threshold, witness tables
a = inset(8); a.set_xlim(0, 4); a.set_ylim(-0.6, 2.2)
a.plot([0.2, 3.8], [0.6, 0.6], color=MUTE, lw=1); a.add_patch(Rectangle((0.9, 0.45), 1.7, 0.3, fc=LAYC[8], ec="none", alpha=0.8))
a.plot([2.2, 2.2], [0.2, 1.5], color=OPEN, lw=1.5, ls=(0, (3, 2))); a.text(2.2, 1.7, "threshold", color=INK, fontsize=8.5, ha="center")
for xw in (0.9, 2.6): a.plot(xw, 0.6, "s", color=INK, ms=5)
a.text(1.75, -0.15, "$q(C_I)$, witness tables", color=MUTE, fontsize=8, ha="center")
# ---------------------------------------------------------------- arrows
def arrow(p, q, kind, rad=0.0, lw=2.1):
    col, ls = STY[kind]
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=7,head_width=4", color=col, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1, mutation_scale=1.6))
def seg(xs, ys, kind, lw=2.1):
    col, ls = STY[kind]; ax.plot(xs, ys, color=col, lw=lw, linestyle=ls, solid_capstyle="round")
def lab(x, y, s, kind, fs=9.6, ha="center"):
    ax.text(x, y, s, color=STY[kind][0], fontsize=fs, ha=ha, va="center", linespacing=1.15,
            bbox=dict(boxstyle="round,pad=0.2", fc=BG, ec="none", alpha=0.95))
YM = Y0 + 3.12                                              # height of the neighbour arrows (inside the gaps)
def nb(k, kind):                                            # arrow from column k to column k+1 across the gap
    arrow((cx(k) + CW + 0.01, YM), (cx(k + 1) - 0.01, YM), kind)
nb(1, "proven"); nb(2, "proven"); nb(3, "proven"); nb(4, "proven"); nb(5, "comp")
for k in (6, 7):                                             # neighbours with no result linking them
    xg = cx(k) + CW + GAP / 2; ax.text(xg, YM, "×", color=MUTE, fontsize=15, ha="center", va="center")
# lane above the panels: credal set -> decisions
yT = Y0 + PH + 0.3
seg([cx(2) + CW / 2, cx(2) + CW / 2], [Y0 + PH, yT], "proven"); seg([cx(2) + CW / 2, cx(8) + CW / 2], [yT, yT], "proven")
arrow((cx(8) + CW / 2, yT), (cx(8) + CW / 2, Y0 + PH + 0.02), "proven")
lab((cx(2) + cx(8) + CW) / 2, yT, f"decision map on $C_I$: the decision branch (Prop. {N['prop:withhold']}, Thm {N['thm:determination']})", "proven", fs=10.5)
# lanes below the panels
lanes = [2.05, 1.6, 1.15, 0.7]
def drop(k, y, kind, frac=0.5, up=False):
    xx = cx(k) + CW * frac
    if up: arrow((xx, y), (xx, Y0 - 0.02), kind)
    else: seg([xx, xx], [Y0, y], kind)
    return xx
# lane 1: evidence -> margins -> layer 3 (the geometric branch sees the margins only)
x1 = drop(1, lanes[0], "proven", 0.35); x3 = drop(3, lanes[0], "proven", 0.5, up=True); seg([x1, x3], [lanes[0], lanes[0]], "proven")
lab((x1 + x3) / 2, lanes[0], "marginalise: margins $m$ only", "proven", fs=9.6)
# lane 2: evidence -> contexts
x1 = drop(1, lanes[1], "proven", 0.6); x7 = drop(7, lanes[1], "proven", 0.3, up=True); seg([x1, x7], [lanes[1], lanes[1]], "proven")
lab(cx(4) + CW / 2, lanes[1], "local tables  →  rings of contexts", "proven", fs=9.6)
# lane 3: contexts <-> thimbles, open
x5 = drop(5, lanes[2], "open", 0.45); x7 = drop(7, lanes[2], "open", 0.62); seg([x5, x7], [lanes[2], lanes[2]], "open")
lab((x5 + x7) / 2, lanes[2], "open: no construction relates gluing to thimbles", "open", fs=9.6)
# lane 4: thimbles -> decisions, conjectural
x5 = drop(5, lanes[3], "conj", 0.75); x8 = drop(8, lanes[3], "conj", 0.5, up=True); seg([x5, x8], [lanes[3], lanes[3]], "conj")
lab((x5 + x8) / 2, lanes[3], "thimbles read as hypotheses: conjectural (test designed)", "conj", fs=9.6)
# blindness note
ax.text(0.3, 0.2, "Disclosures inside a credal fibre leave $m$ unchanged, so layers 3-6 cannot see them (Prop. " + N['prop:poison88'] +
        "); × = no result links these neighbours.", color=MUTE, fontsize=10, va="center")
# legend
lx, ly = 13.2, 0.22
for i, (k, t) in enumerate((("proven", "proved"), ("comp", "computer-assisted"), ("conj", "conjectural"), ("open", "open bridge"))):
    col, ls = STY[k]; xx = lx + i * 1.72; ax.plot([xx, xx + 0.45], [ly, ly], color=col, lw=2.2, linestyle=ls)
    ax.text(xx + 0.55, ly, t, color=INK, fontsize=10.2, va="center")
fig.savefig(os.path.join(HERE, "gsmap_status.png"), facecolor=BG); print("written gsmap_status.png", N)
