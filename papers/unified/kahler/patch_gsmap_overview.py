"""Patch the author-supplied Gemini overview 'The geometry of information' -> gsmap_overview.png (placed after the abstract).
Text fixes only (the art is schematic and kept): 'fixcd'/'fiued' -> 'fixed'; 'tc represent' -> 'to represent'; 'Connbency 3D' ->
'Contingency 3D'; 'golden selector wall(s)' -> 'selection wall(s)' (the walls where a selector changes its choice, prop:selectorlink);
'critical points moves' -> 'critical points move'; 'destinguished real positing Lagrangian thimbles' -> 'distinguished real positive
thimble'; 'critical points moving around disriminant loci' -> 'critical points moving around the discriminant'; 'discrimant peints' ->
'discriminant points'; 'decision cells intersected interset credal region' -> 'decision cells meet the credal region'; panel 4 gets the
note 'schematic: 2x3 has six critical points'. Old text is removed by inpainting (OpenCV Telea) on a mask of the text pixels inside
each box; new text is drawn on a transparent layer, so the art behind it is kept."""
import io, os, numpy as np, cv2, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "Carlito"})
IMG = cv2.cvtColor(cv2.imread(os.path.join(HERE, "gsmap_overview_src.jpg")), cv2.COLOR_BGR2RGB)
WHITE, GOLD, LAV = "#e8ecf2", "#e8b84a", "#b9a6f0"
def erase(box, thr=105):
    x0, y0, x1, y1 = box; sub = IMG[y0:y1, x0:x1]
    r, g, b = [sub[..., i].astype(int) for i in range(3)]
    white = (np.minimum(np.minimum(r, g), b) > thr + 45)                       # white/grey label ink
    gold = (r > 160) & (g > 110) & (b < 120) & (r - b > 70)                   # gold label ink
    mask = ((white | gold).astype(np.uint8)) * 255; mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    full = np.zeros(IMG.shape[:2], np.uint8); full[y0:y1, x0:x1] = mask
    IMG[:] = cv2.inpaint(IMG, full, 3, cv2.INPAINT_NS)
OVER = []; RECTS = []
def put(x, y, s, px, color=WHITE, rot=0, ha="center", back=False):
    OVER.append((x, y, s, px, color, rot, ha, back))
def render():
    H, W = IMG.shape[:2]; sc = 3
    fig = plt.figure(figsize=(W * sc / 100, H * sc / 100), dpi=100); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    from matplotlib.patches import FancyBboxPatch
    for x0, y0, x1, y1 in RECTS:
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=4", fc="#0e1a2c", ec="none", alpha=0.95))
    for x, y, s, px, color, rot, ha, back in OVER:     # px = cap-to-descender height in image pixels (~ original label size)
        ax.text(x, y, s, fontsize=px * sc * 72 / 100 * 1.2, ha=ha, va="center", color=color, rotation=rot, linespacing=1.05,
                bbox=dict(boxstyle="round,pad=0.3", fc="#0e1a2c", ec="none", alpha=0.92) if back else None)
    buf = io.BytesIO(); fig.savefig(buf, dpi=100, transparent=True); plt.close(fig); buf.seek(0)
    lay = Image.open(buf).convert("RGBA").resize((W, H), Image.LANCZOS)
    base = Image.fromarray(IMG).convert("RGBA"); return Image.alpha_composite(base, lay).convert("RGB")
# boxes (x0, y0, x1, y1) of the garbled labels in the 1376 x 768 source, and their replacements
erase((22, 170, 42, 210)); put(31, 190, "fixed", 12, rot=90)
erase((22, 287, 42, 325)); put(31, 306, "fixed", 12, rot=90)
erase((222, 358, 310, 374)); put(266, 366, "to represent", 12.5)
erase((24, 460, 46, 559)); put(35, 510, "Contingency 3D", 12, rot=90)
erase((545, 318, 630, 347), thr=95); put(588, 332, "selection\nwall", 12.5, color=GOLD, back=True)
erase((544, 629, 593, 670), thr=95); put(568, 649, "selection\nwalls", 12.5, color=GOLD)
erase((818, 226, 898, 256)); put(858, 241, "critical\npoints move", 12)
erase((797, 268, 880, 306), thr=95); erase((803, 306, 878, 346), thr=95); RECTS.append((801, 272, 880, 349)); put(841, 311, "distinguished\nreal positive\nthimble", 10.5, color=GOLD)
erase((938, 532, 1030, 575)); put(984, 553, "critical points\nmoving around\nthe discriminant", 12)
erase((1086, 135, 1142, 163), thr=50); put(1114, 149, "discriminant\npoints", 9)
erase((1174, 137, 1261, 192)); put(1217, 164, "decision cells\nmeet the\ncredal region", 12, back=True)
put(725, 124, "schematic: 2×3 has six critical points", 9, color=LAV)
render().save(os.path.join(HERE, "gsmap_overview.png")); print("written gsmap_overview.png")
