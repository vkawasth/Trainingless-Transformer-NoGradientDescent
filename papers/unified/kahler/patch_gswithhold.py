"""Patch the author-supplied Gemini 'withheld data' summary image -> graphical_summary_withhold.png (sec:mcg part 6).
Fixes: panel 4's plot area redrawn exactly from engine/example_lead/lead_data.py (the A, B and combined support regions; the
proceed cell h1 < theta1 and h2 < theta2, i.e. both thresholds; the two witness tables at the corners of the combined region; one
toric selection (the image had two); maximum entropy; truth); panel 2's withheld cards relabelled 3-4, 5-6, 7-8 (weeks 3-8, the
image showed 3, 5, 7); proposition references made exact and read from the .aux since 2026-11-26 (prop:withhold; Prop. 115 = prop:fisher; the image cited
'Prop. 95' and 'Prop. withhold'); panel 5 'lift always exists' -> 'honest data: a lift exists' (classical data can fail to lift,
Prop. 96)."""
import io, os, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "engine", "example_lead"))
import lead_data as D
import re as _re
_AUX = open(os.path.join(HERE, "conditioned_states_kahler.aux")).read()
def PN(lbl): return _re.search(r"\\newlabel\{" + _re.escape(lbl) + r"\}\{\{(\d+)\}", _AUX).group(1)
plt.rcParams.update({"font.family": "Carlito", "mathtext.fontset": "custom", "mathtext.rm": "Carlito", "mathtext.it": "Carlito:italic", "mathtext.bf": "Carlito:bold"})
SRC = "/mnt/user-data/attachments/6cdf1ee2-7dbd-5dd7-9fad-7a5f343db875/00189025-image.jpg"
A = Image.open(SRC).convert("RGB"); ARR = np.asarray(A).astype(float)
INK = "#1c1c1c"; NAVY = "#14213d"
def bgof(box):
    x0, y0, x1, y1 = box; b = np.concatenate([ARR[y0, x0:x1], ARR[y1 - 1, x0:x1], ARR[y0:y1, x0], ARR[y0:y1, x1 - 1]]); return tuple(np.median(b, 0) / 255)
def render(w, h, draw, bg, scale=3):
    fig = plt.figure(figsize=(w * scale / 100, h * scale / 100), dpi=100); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off")
    draw(ax); buf = io.BytesIO(); fig.savefig(buf, dpi=100, facecolor=bg); plt.close(fig); buf.seek(0)
    return Image.open(buf).convert("RGB").resize((w, h), Image.LANCZOS)
def patch(box, draw=lambda ax: None, bg=None):
    bg = bg or bgof(box); A.paste(render(box[2] - box[0], box[3] - box[1], draw, bg), (box[0], box[1]))
def text(box, s, size, ha="center", color=INK, bg=None, **kw):
    def dr(ax):
        w, h = box[2] - box[0], box[3] - box[1]; x = {"center": w / 2, "left": 2, "right": w - 2}[ha]
        ax.text(x, h / 2, s, fontsize=size * 3.35, ha=ha, va="center", color=color, **kw)
    patch(box, dr, bg)

# ---------------------------------------------------------------- panel 4: exact plot
BOX = (26, 340, 816, 503); X0, XW, YA, YH = 32, 752, 138, 132          # box coords: h1 in [0, 0.40] -> x; h2 in [0, 0.90] -> y
H1M, H2M = 0.40, 0.90
def P(h1, h2): return (X0 + h1 / H1M * XW, YA - h2 / H2M * YH)
PRO, BLK = (174 / 255, 216 / 255, 238 / 255), (247 / 255, 172 / 255, 166 / 255)
CA, CB, CC, LIVE = "#2563A8", "#C2410C", "#4b5563", "#C9A227"
COMB = sorted(set(D.A_DISC) | set(D.B_DISC))
def draw4(ax):
    xa, ya = P(0, 0); xt, yt = P(D.THETA1, D.THETA2); xr, ytop = X0 + XW, YA - YH - 1
    ax.add_patch(Rectangle((xa, ytop), xr - xa, ya - ytop, color=BLK, lw=0))
    ax.add_patch(Rectangle((xa, yt), xt - xa, ya - yt, color=PRO, lw=0))
    ax.plot([xt, xt], [ya, yt], color=NAVY, lw=2.4); ax.plot([xa, xt], [yt, yt], color=NAVY, lw=2.4)
    for dis, col, fill in ((D.A_DISC, CA, None), (D.B_DISC, CB, None), (COMB, CC, (0.55, 0.55, 0.57))):
        R = np.array([P(*r) for r in D.region(dis)])
        ax.add_patch(Polygon(R, closed=True, facecolor=fill if fill else "none", alpha=1, edgecolor=col, lw=7, joinstyle="round", zorder=3 if fill else 4))
    R = D.region(COMB); lo, hi = R[np.argmin(R[:, 0] + R[:, 1])], R[np.argmax(R[:, 0] + R[:, 1])]
    ax.plot(*P(*lo), "v", color=CA, ms=26, mec="white", mew=2.5, zorder=6); ax.plot(*P(*hi), "^", color=CB, ms=26, mec="white", mew=2.5, zorder=6)
    s = D.selectors(COMB); ax.plot(*P(*s["maxent"]), "o", color=INK, mfc="white", ms=24, mew=3, zorder=7)
    ax.plot(*P(*s["leximin"]), "D", color=LIVE, mec=INK, ms=20, mew=2.5, zorder=7); ax.plot(*P(*D.TRUE_H), "*", color="black", ms=34, zorder=8)
    ax.annotate("", xy=(xa, ytop - 3), xytext=(xa, ya + 1), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=4, mutation_scale=40))
    ax.plot([xa, BOX[2] - BOX[0]], [ya, ya], color=NAVY, lw=4.5, solid_capstyle="butt")
    f = 3.35
    ax.text(*P(0.17, 0.09), "proceed", fontsize=12 * f, color=INK, va="center")
    ax.text(xr - 40, ytop + 16, "block", fontsize=12 * f, color=INK, va="center", ha="right")
    ax.text(xt + 4, ya - 9, "$\\theta_1$", fontsize=10 * f, color=NAVY, va="center"); ax.text(xa + 4, yt - 8, "$\\theta_2$", fontsize=10 * f, color=NAVY, va="center")
    for h in (0.1, 0.2, 0.3): ax.plot([P(h, 0)[0]] * 2, [ya, ya + 4], color=NAVY, lw=3); ax.text(P(h, 0)[0], ya + 12, f"{h:.1f}", fontsize=8 * f, ha="center", va="center", color=INK)
    ax.text(P(0.355, 0)[0], ya + 15, "$h_1=P(\\mathrm{high}\\mid\\mathrm{burn})$", fontsize=10 * f, ha="center", va="center", color=INK)
    wx, wy = P(0.012, 0.80); ax.plot(wx + 4, wy, "v", color=CA, ms=20, mec="white", mew=2, zorder=6); ax.text(wx + 13, wy, "witness: proceed", fontsize=11.5 * f, va="center", color=INK)
    wx, wy = P(0.012, 0.66); ax.plot(wx + 4, wy, "^", color=CB, ms=20, mec="white", mew=2, zorder=6); ax.text(wx + 13, wy, "witness: block", fontsize=11.5 * f, va="center", color=INK)
    ax.text(12, YA - YH / 2, "$h_2=P(\\mathrm{elev.\\ or\\ high}\\mid\\mathrm{burn})$", fontsize=8 * f, rotation=90, ha="center", va="center", color=INK)
patch(BOX, draw4, bg=(1, 1, 1))
# legend markers in the original legend (x 815-975): keep text, redraw the one marker whose meaning changed? none; replace 'both' swatch colour
# ---------------------------------------------------------------- panel 4 caption and other references
text((212, 503, 808, 528), f"Withholding widens; it cannot make a wrong decision certain (Prop. {PN('prop:withhold')})", 12.6)
text((1004, 273, 1358, 298), f"Honest data always lift: the true table is one (Prop. {PN('prop:withhold')})", 9.6)
text((1030, 466, 1168, 491), "honest data: a lift exists", 9.0)
text((1026, 593, 1330, 613), f"region in one cell $\\rightarrow$ act (Prop. {PN('prop:withhold')})", 10.6, ha="left")
text((1026, 616, 1372, 638), f"withheld part irrelevant iff Fisher-visible (Prop. {PN('prop:fisher')})", 10.2, ha="left")
# ---------------------------------------------------------------- panel 2: withheld cards 3-4, 5-6, 7-8
for cx, lab in ((749, "3–4"), (782, "5–6"), (815, "7–8")):
    text((cx - 12, 188, cx + 12, 228), lab, 8.6, color="#a8a8a8")
A.save(os.path.join(HERE, "graphical_summary_withhold.png"))
