"""Exact overview figure for sec:explaudit (light theme for white pages, 2026-11-26) -> explgrade.png (2026-11-26). Seven panels in the layout of an author-supplied Gemini
picture, redrawn exactly: every number is read from engine/verify_audit_output.txt (VF4, VF5, KC3) or recomputed here (the
identification up-set on 2x2 tables, the escape probability), and proposition numbers are read from the compiled paper (.aux).
Synthetic, stylised examples only."""
import os, re, ast, itertools, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from math import comb, exp
from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle, Polygon, FancyArrowPatch, Circle
HERE = os.path.dirname(os.path.abspath(__file__)); ENG = os.path.join(HERE, "..", "engine")
aux = open(os.path.join(HERE, "conditioned_states_kahler.aux")).read()
def num(l): return re.search(r"\\newlabel\{" + re.escape(l) + r"\}\{\{(\d+)\}", aux).group(1)
P = {k: num("prop:" + k) for k in ("explgalois", "truthglue", "explrefine", "explident", "explsep", "verifyuniform", "verifycost", "verifycut", "credalexpl")}
out = open(os.path.join(ENG, "verify_audit_output.txt")).read()
VF4 = ast.literal_eval(re.search(r"VF4: guaranteed detection by budget \([^)]*\): (\{.*\})", out).group(1))
VF5 = ast.literal_eval(re.search(r"VF5: guaranteed detection by budget \([^)]*\): (\{.*\})", out).group(1))
kc = re.search(r"KC3: band of RD under the public margins \[([-+.\d]+), ([-+.\d]+)\]; under the explanation \[([-+.\d]+), [-+.\d]+\]; records that must move to flip 'adopt': (\d+)", out)
band_lo, band_hi, claim_rd, nrec = float(kc.group(1)), float(kc.group(2)), float(kc.group(3)), int(kc.group(4))
# identification up-set on the lattice of disclosures {r1, c1, n11} for the claimed table (8,2,3,7), N = 20, threshold 0.2
N, TH = 20, 0.2; TAB = [(a, b, c, N - a - b - c) for a in range(N + 1) for b in range(N + 1 - a) for c in range(N + 1 - a - b)]
ST = {"r1": lambda t: t[0] + t[1], "c1": lambda t: t[0] + t[2], "n11": lambda t: t[0]}
def RD(t):
    r1 = t[0] + t[1]; return None if r1 in (0, N) else t[0] / r1 - t[2] / (N - r1)
claim = (8, 2, 3, 7); assert abs(RD(claim) - claim_rd) < 1e-12
def ident(I): return all(RD(t) is not None and RD(t) >= TH for t in TAB if all(ST[s](t) == ST[s](claim) for s in I))
LAT = [I for r in range(4) for I in itertools.combinations(("r1", "c1", "n11"), r)]; UP = {I for I in LAT if ident(I)}
K, m, k = 10, 2, 3; esc = comb(K - m, k) / comb(K, k)
plt.rcParams.update({"font.family": "Carlito", "mathtext.fontset": "custom", "mathtext.rm": "Carlito", "mathtext.it": "Carlito:italic", "mathtext.bf": "Carlito:bold"})
BG, PAN, INK, MUTE = "#ffffff", "#f7f9fc", "#1b2433", "#5a6577"
PROV, COMP, OPEN = "#1b2433", "#c98a00", "#d23c3c"
COL = ["#3b6db3", "#5b67c9", "#1f9e90", "#7b55c9", "#c97a1a", "#a8891f", "#c44c4c"]
W, H = 21.0, 10.6
fig = plt.figure(figsize=(W, H), dpi=150); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); fig.patch.set_facecolor(BG)
ax.text(W / 2, H - 0.42, "Grading explanations from a visible decision", color=INK, fontsize=24, ha="center", va="center")
ax.text(W / 2, H - 0.88, "Hidden evidence, visible decisions, contravariant explanation spaces, and verification against an informed fabricator",
        color=MUTE, fontsize=13, ha="center", va="center")
X0, CW, GAP, Y0, PH = 0.25, 2.82, 0.15, 1.05, 8.25
def cx(i): return X0 + i * (CW + GAP)
TT = ["HIDDEN EVIDENCE", "DECISION AS\nDISCLOSURE", "CONTRAVARIANT\nCHAIN", "JUSTIFICATION,\nCAUSE, NARRATIVE", "VERIFICATION\nGAME", "STRUCTURED\nAUDITS", "CREDAL\nEXAMPLE"]
CHIP = [("definitions", PROV), (f"proved (Props. {P['explgalois']}-{P['explident']})", PROV), (f"proved (Props. {P['explgalois']}, {P['credalexpl']})", PROV),
        (f"proved (Prop. {P['explsep']})", PROV), (f"proved (Props. {P['verifyuniform']}-{P['verifycut']})", PROV), ("computed (exact LP)", COMP), (f"computed (Prop. {P['credalexpl']})", COMP)]
for i in range(7):
    ax.add_patch(FancyBboxPatch((cx(i), Y0), CW, PH, boxstyle="round,pad=0.02,rounding_size=0.14", fc=PAN, ec=COL[i], lw=1.8))
    ax.text(cx(i) + CW / 2, Y0 + PH - 0.18, TT[i], color=COL[i], fontsize=13.5, weight="bold", ha="center", va="top", linespacing=1.05)
    ax.text(cx(i) + CW / 2, Y0 + PH - 1.0, CHIP[i][0], color=BG, fontsize=9.3, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.25", fc=CHIP[i][1], ec="none"))
def inset(i, y0, h):
    a = fig.add_axes([(cx(i) + 0.1) / W, (Y0 + y0) / H, (CW - 0.2) / W, h / H]); a.set_facecolor(PAN); a.axis("off"); return a
def txt(i, y, s, fs=10.5, c=INK, **kw): ax.text(cx(i) + CW / 2, Y0 + y, s, color=c, fontsize=fs, ha="center", va="center", **kw)
# ---- 1 hidden evidence
a = inset(0, 4.3, 2.4); a.set_xlim(0, 10); a.set_ylim(0, 8)
cols = ["#5b7fc4", "#4fa3a8", "#8b74c9", "#c9925a", "#7aa86a"]
for j in range(5):
    a.add_patch(Rectangle((0.6 + 0.6 * j, 1.0 + 0.45 * j), 4.4, 4.0, fc=cols[j], ec=INK, lw=0.6, alpha=0.55))
    a.text(0.6 + 0.6 * j + 4.55, 1.0 + 0.45 * j + 0.25, f"$X_{j + 1}$", color=cols[j], fontsize=10, va="center", weight="bold")
a.plot(4.6, 4.4, "o", color=INK, ms=7); a.text(5.0, 4.4, "$x$ (hidden)", color=INK, fontsize=10, va="center")
txt(0, 3.95, "$X=X_1\\times X_2\\times\\cdots\\times X_n$", 12)
txt(0, 3.55, "one facet per source or department", 9.5, MUTE)
ax.add_patch(FancyArrowPatch((cx(0) + CW / 2, Y0 + 3.25), (cx(0) + CW / 2, Y0 + 2.35), arrowstyle="-|>,head_length=7,head_width=4", color=PROV, lw=2))
ax.text(cx(0) + CW / 2 + 0.15, Y0 + 2.8, "$D$", color=INK, fontsize=13, va="center")
ax.add_patch(FancyBboxPatch((cx(0) + CW / 2 - 0.55, Y0 + 1.75), 1.1, 0.55, boxstyle="round,pad=0.02", fc="#e3eaf5", ec=COL[0], lw=1.4))
txt(0, 2.02, "$y$", 14); txt(0, 1.4, "visible decision", 10, MUTE); txt(0, 0.75, "$D:X\\to Y$", 13)
# ---- 2 decision as disclosure
a = inset(1, 4.65, 2.2); a.set_xlim(0, 10); a.set_ylim(0, 7); a.set_aspect("equal")
a.add_patch(Rectangle((0.3, 0.3), 9.4, 6.4, fc="#eef2f8", ec=INK, lw=0.8)); a.text(0.6, 6.1, "$X$", color=INK, fontsize=11)
a.add_patch(Ellipse((4.3, 3.4), 6.0, 4.2, fc="#5b67c9", ec="none", alpha=0.35)); a.text(2.0, 4.6, "$F_y=D^{-1}(y)$", color=INK, fontsize=11)
a.add_patch(Ellipse((6.6, 2.6), 3.4, 2.2, fc="none", ec=COMP, lw=1.6)); a.text(7.2, 1.2, "$A(E)$", color=COMP, fontsize=11)
txt(1, 4.35, "the decision reveals its fibre", 9.5, MUTE)
def venn(px, py, kind, title):
    b = fig.add_axes([(cx(1) + 0.1 + px * (CW - 0.2) / 2) / W, (Y0 + py) / H, ((CW - 0.2) / 2) / W, 1.55 / H]); b.set_xlim(0, 4); b.set_ylim(0, 3.3); b.axis("off"); b.set_aspect("equal")
    b.text(2, 3.0, title, color=INK, fontsize=10, ha="center", va="center")
    if kind == "possible":
        b.add_patch(Ellipse((1.6, 1.3), 2.2, 1.7, fc="#5b67c9", alpha=0.4, ec="none")); b.add_patch(Ellipse((2.6, 1.3), 1.8, 1.3, fc="none", ec=COMP, lw=1.4))
    if kind == "robust":
        b.add_patch(Ellipse((2.0, 1.3), 2.8, 2.0, fc="#5b67c9", alpha=0.4, ec="none")); b.add_patch(Ellipse((2.1, 1.3), 1.3, 0.9, fc="none", ec=COMP, lw=1.4))
    if kind == "contradicted":
        b.add_patch(Ellipse((1.7, 1.3), 2.4, 1.8, fc="#5b67c9", alpha=0.4, ec="none")); b.add_patch(Rectangle((0.3, 0.2), 1.3, 2.3, fc="none", ec=PROV, lw=1.0, ls="--"))
        b.text(0.95, 0.0, "$C$", color=PROV, fontsize=9, ha="center"); b.add_patch(Ellipse((3.0, 1.3), 1.5, 1.2, fc="none", ec=COMP, lw=1.4))
        b.plot([2.4, 3.6], [0.8, 1.8], color=OPEN, lw=1.5); b.plot([2.4, 3.6], [1.8, 0.8], color=OPEN, lw=1.5)
    if kind == "underdetermined":
        b.add_patch(Ellipse((1.2, 1.8), 1.4, 0.9, fc="none", ec=COMP, lw=1.4)); b.add_patch(Ellipse((2.9, 1.5), 1.4, 1.0, fc="none", ec="#1a95a6", lw=1.4))
        b.plot([0.3, 3.8], [0.4, 0.4], color=MUTE, lw=1); b.plot([0.5, 1.9], [0.55, 0.55], color=COMP, lw=3); b.plot([0.5, 1.9], [0.3, 0.3], color="#1a95a6", lw=3)
        b.text(2.0, -0.1, "same records", color=MUTE, fontsize=8, ha="center")
venn(0, 2.55, "possible", "possible"); venn(1, 2.55, "robust", "robust")
venn(0, 0.8, "contradicted", "contradicted"); venn(1, 0.8, "underdetermined", "underdetermined")
txt(1, 0.45, "$E(y\\mid C)=\\{e:\\ A(e)\\cap F_y\\cap A(C)\\neq\\varnothing\\}$", 10)
# ---- 3 contravariant chain: exact up-set
a = inset(2, 4.45, 2.6); a.set_xlim(-2.2, 2.2); a.set_ylim(-0.4, 3.6)
pos = {}
for r in range(4):
    lvl = [I for I in LAT if len(I) == r]
    for j, I in enumerate(lvl): pos[I] = ((j - (len(lvl) - 1) / 2) * 1.35, r * 1.0)
for I in LAT:
    for J in LAT:
        if len(J) == len(I) + 1 and set(I) <= set(J): a.plot(*zip(pos[I], pos[J]), color=MUTE, lw=0.8)
for I in LAT:
    c = "#c99a00" if I in UP else INK
    a.plot(*pos[I], "o", color=c, ms=9 if I in UP else 6)
    lab = "{" + ",".join({"r1": "$r_1$", "c1": "$c_1$", "n11": "$n_{11}$"}[s] for s in I) + "}" if I else "{}"
    a.text(pos[I][0], pos[I][1] + (0.25 if len(I) == 3 else -0.32), lab, color=c, fontsize=8.5, ha="center")
txt(2, 4.25, f"disclosures $I$; gold: adoption identified ({len(UP)} of {len(LAT)})", 9.3, "#c99a00")
txt(2, 3.95, "an up-set: identified at $I\\Rightarrow$ at every $I'\\supseteq I$", 9.3, MUTE)
b = inset(2, 1.55, 2.2); b.set_xlim(0, 10); b.set_ylim(0, 6)
for sc, al in ((1.0, 0.25), (0.6, 0.45), (0.3, 0.7)):
    b.add_patch(Polygon(np.array([[2.5, 5.5], [4.5, 3.0], [2.5, 0.5], [0.5, 3.0]]) - [2.5, 3.0] if False else (np.array([[0, 2.5], [2, 0], [0, -2.5], [-2, 0]]) * sc + [2.5, 3.0]), fc="#1f9e90", alpha=al, ec=INK, lw=0.6))
b.text(2.5, 0.0, "credal sets", color=MUTE, fontsize=9, ha="center")
for j, (n, x0) in enumerate(((5, 6.3), (3, 6.8), (1, 7.3))):
    for q in range(n): b.add_patch(Rectangle((x0 + 0.12 * q, 3.8 - j * 1.4 - 0.08 * q), 1.2, 0.8, fc="#e3eaf5", ec=INK, lw=0.6))
b.text(7.6, 0.0, "admissible explanations", color=MUTE, fontsize=9, ha="center")
txt(2, 1.25, "$I\\subseteq I'\\ \\Rightarrow\\ C_{I'}\\subseteq C_I$", 12)
txt(2, 0.75, "$\\Rightarrow\\ E(y\\mid I')\\subseteq E(y\\mid I)$", 12)
txt(2, 0.35, "each step reverses order", 9.3, MUTE)
# ---- 4 justification, cause, narrative
i = 3
for yy, lab, sub in ((6.55, "$D_s$", "stated rule"), (5.75, "$D^*$", "rule applied")):
    ax.add_patch(FancyBboxPatch((cx(i) + 0.35, Y0 + yy - 0.28), CW - 0.7, 0.56, boxstyle="round,pad=0.02", fc="#e3eaf5", ec=COL[i], lw=1.2))
    ax.text(cx(i) + 0.55, Y0 + yy, lab, color=INK, fontsize=13, va="center"); ax.text(cx(i) + 1.2, Y0 + yy, sub, color=MUTE, fontsize=10, va="center")
ty = Y0 + 4.6; ax.plot([cx(i) + 0.25, cx(i) + CW - 0.25], [ty, ty], color=MUTE, lw=1.4)
ax.plot([cx(i) + CW / 2] * 2, [ty - 0.25, ty + 0.25], color=OPEN, lw=2); ax.text(cx(i) + CW / 2, ty - 0.45, "decision", color=INK, fontsize=10, ha="center")
ax.text(cx(i) + 0.75, ty + 0.4, "record $P$\n(before)", color=INK, fontsize=9.5, ha="center", va="center")
ax.text(cx(i) + CW - 0.75, ty + 0.4, "produced\nafter", color=INK, fontsize=9.5, ha="center", va="center")
a = fig.add_axes([(cx(i) + 0.35) / W, (Y0 + 1.35) / H, (CW - 0.7) / W, 2.4 / H], projection="3d"); a.set_facecolor(PAN); a.set_axis_off()
for p_ in itertools.product((0, 1), repeat=3):
    for q_ in itertools.product((0, 1), repeat=3):
        if sum(abs(u - v) for u, v in zip(p_, q_)) == 1: a.plot(*zip(p_, q_), color=MUTE, lw=0.8)
    a.scatter(*p_, color="#c99a00", s=40, depthshade=False)
a.text(1.25, 0, 0, "justified", color=INK, fontsize=9); a.text(0, 1.25, 0, "causal", color=INK, fontsize=9); a.text(0, 0, 1.3, "retrospective", color=INK, fontsize=9)
a.view_init(elev=20, azim=-55)
txt(i, 1.05, "justified: robust under $D_s$\ncausal: robust under $D^*$\nretrospective: load-bearing claim not in $P$", 9.2, MUTE, linespacing=1.3)
txt(i, 0.35, "all 8 combinations occur", 10.5)
# ---- 5 verification game
i = 4
ax.text(cx(i) + 0.75, Y0 + 6.6, "verifier\naudit $A$", color=INK, fontsize=10.5, ha="center", va="center")
ax.text(cx(i) + CW - 0.75, Y0 + 6.6, "fabricator\nlie-set $S$", color=INK, fontsize=10.5, ha="center", va="center")
ax.text(cx(i) + CW / 2, Y0 + 6.6, "vs", color=MUTE, fontsize=11, ha="center", va="center")
lies, chk = {2, 6}, {1, 6, 8}
for j in range(K):
    x0 = cx(i) + 0.22 + j * 0.24; y0 = Y0 + 5.65
    ax.add_patch(Rectangle((x0, y0), 0.19, 0.19, fc=OPEN if j in lies else "#e3eaf5", ec=INK, lw=0.6))
    if j in chk: ax.add_patch(Circle((x0 + 0.095, y0 + 0.095), 0.16, fc="none", ec=COMP, lw=1.4))
txt(i, 5.35, f"$K={K}$ facets, $m={m}$ lies (red), $k={k}$ checked", 9.3, MUTE)
txt(i, 4.85, "detect $=\\mathbf{1}\\{A\\cap S\\neq\\varnothing\\}$", 12)
txt(i, 4.15, "$P_{\\rm escape}=C(K-m,k)\\,/\\,C(K,k)\\ \\leq\\ e^{-mk/K}$", 12.5)
txt(i, 3.6, f"here: {comb(K - m, k)}/{comb(K, k)} = {esc:.3f}  (bound {exp(-m * k / K):.3f})", 9.5, MUTE)
txt(i, 3.2, "uniform checking is minimax-optimal", 10)
a = inset(i, 0.85, 1.9); a.set_xlim(0, 10); a.set_ylim(0, 6)
a.add_patch(Rectangle((4.3, 0.6), 1.2, 4.8, fc="#e3eaf5", ec=INK, lw=0.8)); a.text(4.9, 5.6, "verifiable", color=MUTE, fontsize=8, ha="center")
a.text(1.0, 3.0, "truth", color=INK, fontsize=10, ha="center"); a.text(8.9, 3.0, "opposite\ndecision", color=INK, fontsize=9.5, ha="center", va="center")
a.annotate("", xy=(4.2, 3.0), xytext=(1.8, 3.0), arrowprops=dict(arrowstyle="-|>", color=PROV, lw=1.5))
a.annotate("", xy=(7.8, 2.2), xytext=(1.6, 2.4), arrowprops=dict(arrowstyle="-|>", color=OPEN, lw=1.5, ls=(0, (2, 2)), connectionstyle="arc3,rad=0.55"))
a.text(4.9, 0.0, "route avoiding it: zero detection", color=OPEN, fontsize=8.5, ha="center")
txt(i, 0.4, "collusion: Studies 93-94, 3 of 6 passed", 9.5, OPEN)
# ---- 6 structured audits (exact)
i = 5
a = fig.add_axes([(cx(i) + 0.55) / W, (Y0 + 4.5) / H, (CW - 0.8) / W, 2.3 / H]); a.set_facecolor(PAN)
bs = sorted(VF4); a.step(bs, [VF4[b] for b in bs], where="post", color=COMP, lw=2); a.plot(bs, [VF4[b] for b in bs], "o", color=COMP, ms=4)
a.set_xlim(0.5, 6.5); a.set_ylim(-0.05, 1.1); a.set_xticks(bs); a.set_yticks([0, 1])
a.set_title("procurement: the re-test cuts every route", color=INK, fontsize=10)
a2 = fig.add_axes([(cx(i) + 0.55) / W, (Y0 + 1.35) / H, (CW - 0.8) / W, 2.3 / H]); a2.set_facecolor(PAN)
bs5 = sorted(VF5); a2.step(bs5, [VF5[b] for b in bs5], where="post", color=COMP, lw=2); a2.plot(bs5, [VF5[b] for b in bs5], "o", color=COMP, ms=4)
a2.set_xlim(-0.5, 5.5); a2.set_ylim(-0.05, 1.1); a2.set_xticks(bs5); a2.set_yticks([0, 1 / 3, 1 / 2, 2 / 3, 1]); a2.set_yticklabels(["0", "1/3", "1/2", "2/3", "1"])
a2.set_title("access revocation: one lie per log", color=INK, fontsize=10)
for b_ in (a, a2):
    b_.tick_params(colors=MUTE, labelsize=8.5)
    for sp in b_.spines.values(): sp.set_color(MUTE)
    b_.set_xlabel("budget", color=MUTE, fontsize=9); b_.set_ylabel("guaranteed detection", color=MUTE, fontsize=8.5)
txt(i, 0.75, "the decision rule fixes the feasible lies;\nthe audit is a linear programme", 9.8, INK, linespacing=1.3)
# ---- 7 credal example (exact)
i = 6
tb = [[claim[0], claim[1]], [claim[2], claim[3]]]
for r in range(2):
    for c in range(2):
        x0 = cx(i) + 0.55 + c * 0.75; y0 = Y0 + 5.9 - r * 0.6
        ax.add_patch(Rectangle((x0, y0), 0.7, 0.55, fc="#f6e1e4" if (r, c) == (0, 0) else "#e3eaf5", ec=INK, lw=0.7))
        ax.text(x0 + 0.35, y0 + 0.27, f"$n_{{{r + 1}{c + 1}}}$", color=INK, fontsize=10.5, ha="center", va="center")
ax.text(cx(i) + 2.25, Y0 + 6.17, "$r_1=10$", color=INK, fontsize=10, va="center"); ax.text(cx(i) + 0.9, Y0 + 5.05, "$c_1=11$", color=INK, fontsize=10, va="center")
ax.text(cx(i) + 2.25, Y0 + 5.57, "$N=20$", color=INK, fontsize=10, va="center")
txt(i, 4.75, "claimed $n_{11}=8$; truth $n_{11}=5$; same margins", 9.3, MUTE)
a = fig.add_axes([(cx(i) + 0.25) / W, (Y0 + 2.1) / H, (CW - 0.5) / W, 2.2 / H]); a.set_facecolor(PAN); a.axis("off"); a.set_xlim(-1.05, 1.05); a.set_ylim(-1.2, 1.6)
a.plot([-1, 1], [0, 0], color=MUTE, lw=1)
for v in (-0.9, -0.5, 0, 0.5, 0.9): a.plot([v, v], [-0.06, 0.06], color=MUTE, lw=1); a.text(v, -0.3, f"{v:+.1f}" if v else "0", color=MUTE, fontsize=8, ha="center")
a.add_patch(Rectangle((band_lo, 0.18), band_hi - band_lo, 0.22, fc="#1a95a6", alpha=0.35, ec="none")); a.text(-0.45, 0.55, "public margins: $[-0.9,+0.9]$", color="#1a95a6", fontsize=9, ha="center")
a.plot([TH, TH], [-0.55, 1.2], color=OPEN, lw=1.4, ls=(0, (3, 2))); a.text(TH, 1.3, "threshold 0.2", color=OPEN, fontsize=8.5, ha="center")
a.plot(claim_rd, 0, "o", color=COMP, ms=9); a.text(claim_rd, 0.85, "claimed", color=COMP, fontsize=9, ha="center")
true_rd = 0.5 - 0.6; a.plot(true_rd, 0, "o", mfc="none", mec=INK, ms=8); a.text(true_rd - 0.05, 0.85, "truth", color=INK, fontsize=9, ha="center")
flip = (2 * (claim[0] - nrec) - 11) / 10
a.add_patch(FancyArrowPatch((claim_rd, -0.62), (flip, -0.62), arrowstyle="-|>,head_length=6,head_width=3.5", color=COMP, lw=1.6, mutation_scale=1.4))
a.text((flip + claim_rd) / 2, -1.05, f"{nrec} records flip it (to {flip:+.1f})", color=COMP, fontsize=8.5, ha="center")
a.text(0, -1.45, "risk difference", color=MUTE, fontsize=9, ha="center")
txt(i, 1.45, "content: band shrinks to a point\nrobustness: records to the threshold", 9.6, INK, linespacing=1.3)
txt(i, 0.55, "passes every margin check", 10.5, COMP)
# ---- legend and footnote
ly = 0.5
for j, (t, c, ls) in enumerate((("proved", PROV, "-"), ("computed", COMP, "-"), ("open", OPEN, (0, (1.5, 2.5))))):
    xx = 12.6 + j * 2.6; ax.plot([xx, xx + 0.55], [ly, ly], color=c, lw=2.4, ls=ls); ax.text(xx + 0.7, ly, t, color=INK, fontsize=11, va="center")
ax.text(0.3, 0.5, "Stylised synthetic examples; no real events. Numbers read from the checks VF4, VF5, KC3; up-set recomputed.", color=MUTE, fontsize=10, va="center")
fig.savefig(os.path.join(HERE, "explgrade.png"), facecolor=BG); print("written explgrade.png; up-set", sorted(UP), P)
