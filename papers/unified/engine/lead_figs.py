"""Figures for the withheld-data worked example (synthetic). Writes figLA_*.png to kahler/."""
import os, pickle, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from mpl_toolkits.mplot3d import Axes3D  # noqa
import lead_data as D
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kahler")
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
INK, MUT = "#1f2937", "#6b7280"; CA, CB, CC = "#2563A8", "#C2410C", "#374151"; LIVE, LAT = "#D4A017", "#8B7FD1"; BLK, PRO = "#F6D5CF", "#D8E7F5"
G = pickle.load(open("lead_geometry.pkl", "rb"))
COMB = sorted(set(D.A_DISC) | set(D.B_DISC)); REL = sorted(set(COMB) | {6, 7})
STATES = [("agent A's disclosures", D.A_DISC, CA), ("agent B's disclosures", D.B_DISC, CB), ("both (the decision maker)", COMB, CC)]
# ---------------------------------------------------------------- figure 1: support regions, decision cells, witnesses, selectors
fig, axs = plt.subplots(1, 4, figsize=(13.6, 3.9), sharex=True, sharey=True)
for ax, (title, dis, col) in zip(axs, STATES + [("after releasing weeks 7, 8", REL, "#065F46")]):
    ax.add_patch(Polygon([(0, 0), (D.THETA1, 0), (D.THETA1, D.THETA2), (0, D.THETA2)], closed=True, color=PRO, lw=0))
    ax.add_patch(Polygon([(D.THETA1, 0), (0.45, 0), (0.45, 1), (0, 1), (0, D.THETA2), (D.THETA1, D.THETA2)], closed=True, color=BLK, lw=0))
    ax.text(0.02, 0.03, "proceed", color=CA, fontsize=8); ax.text(0.33, 0.93, "block", color=CB, fontsize=8)
    R = D.region(dis); ax.add_patch(Polygon(R, closed=True, facecolor=col, alpha=0.22, edgecolor=col, lw=1.6))
    lo, hi = R[np.argmin(R[:, 0] + R[:, 1])], R[np.argmax(R[:, 0] + R[:, 1])]
    ax.plot(*lo, "v", color=CA, ms=8, mec="white", zorder=5); ax.plot(*hi, "^", color=CB, ms=8, mec="white", zorder=5)
    s = D.selectors(dis); ax.plot(*s["maxent"], "o", color=INK, mfc="white", ms=7, zorder=6); ax.plot(*s["leximin"], "D", color=LIVE, mec=INK, ms=6.5, zorder=6)
    ax.plot(*D.TRUE_H, "*", color="black", ms=12, zorder=7)
    ax.set_title(title, fontsize=9.5, color=col); ax.set_xlim(0, 0.45); ax.set_ylim(0, 1); ax.set_xlabel("$h_1=P(\\mathrm{high}\\mid\\mathrm{burn})$")
axs[0].set_ylabel("$h_2=P(\\mathrm{elevated\\ or\\ high}\\mid\\mathrm{burn})$")
h = [plt.Line2D([], [], marker="v", ls="", color=CA, label="witness for 'proceed'"), plt.Line2D([], [], marker="^", ls="", color=CB, label="witness for 'block'"),
     plt.Line2D([], [], marker="o", ls="", color=INK, mfc="white", label="maximum-entropy table"), plt.Line2D([], [], marker="D", ls="", color=LIVE, mec=INK, label="toric selection (live thimble, leximin limit)"),
     plt.Line2D([], [], marker="*", ls="", color="black", ms=10, label="truth (never seen whole)")]
fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02)); fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(OUT, "figLA_regions.png"), dpi=200); plt.close(fig)
# ---------------------------------------------------------------- figure 2: the ledger
steps = [[]]; cur = []
LED = [("B", 8), ("A", 0), ("B", 9), ("A", 1), ("B", 10), ("B", 11), ("release", 6), ("release", 7)]
for _, w in LED: cur = cur + [w]; steps.append(sorted(cur))
def st(sts, who): return [[w for w in s if (who == "A" and w in D.A_DISC) or (who == "B" and w in D.B_DISC) or who == "C"] for s in sts]
fig, (ax, bx) = plt.subplots(2, 1, figsize=(10.5, 6.2), gridspec_kw=dict(height_ratios=[3, 1.25]), sharex=True)
xs = np.arange(len(steps))
for who, col, lab in (("A", CA, "band from A's disclosures"), ("B", CB, "band from B's disclosures"), ("C", CC, "band from everything disclosed")):
    bands = np.array([D.band_h1(s) for s in st(steps, who)]); bands = np.vstack([bands, bands[-1:]]); xe = np.arange(len(bands))
    ax.fill_between(xe, bands[:, 0], bands[:, 1], step="post", color=col, alpha=0.16 if who != "C" else 0.28, lw=0, label=lab)
    ax.step(xe, bands[:, 0], where="post", color=col, lw=1); ax.step(xe, bands[:, 1], where="post", color=col, lw=1)
me = [D.selectors(s)["maxent"][0] for s in steps]; lx = [D.selectors(s)["leximin"][0] for s in steps]; me += me[-1:]; lx += lx[-1:]; xs2 = np.arange(len(me))
ax.step(xs2, me, where="post", color=INK, lw=1.6, ls="--", label="maximum-entropy estimate"); ax.step(xs2, lx, where="post", color=LIVE, lw=2.2, label="toric selection (live thimble)")
ax.axhline(D.THETA1, color=MUT, lw=1, ls=":"); ax.text(0.05, D.THETA1 - 0.018, "threshold $\\theta_1$", color=MUT, fontsize=8)
ax.axhline(D.TRUE_H[0], color="black", lw=0.8, ls=(0, (1, 2))); ax.text(0.05, D.TRUE_H[0] + 0.006, "truth (unknown to the decision maker)", fontsize=8)
ax.annotate("the two selections\nfall on opposite sides", (6.5, 0.249), (4.6, 0.06), fontsize=8.5, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
ax.annotate("demanded release of\nweeks 7, 8: band above $\\theta_1$,\nblock identified", (8.5, 0.27), (6.6, 0.41), fontsize=8.5, arrowprops=dict(arrowstyle="-|>", color="#065F46", lw=0.8))
ax.set_ylabel("$h_1=P(\\mathrm{high}\\mid\\mathrm{burn})$"); ax.set_ylim(0, 0.5); ax.set_xlim(0, len(steps)); ax.legend(loc="upper left", fontsize=7.8, frameon=False, ncol=2)
for i, (who, w) in enumerate(LED):
    c = CA if who == "A" else CB if who == "B" else "#065F46"; bx.add_patch(plt.Rectangle((i + 1, 0.15), 0.9, 0.7, color=c, alpha=0.85)); bx.text(i + 1.45, 0.5, f"{who}\nweek {w + 1}", ha="center", va="center", color="white", fontsize=7.5)
bx.text(0.45, 0.5, "public\naggregates", ha="center", va="center", fontsize=7.5, color=MUT); bx.set_ylim(0, 1); bx.set_yticks([]); bx.set_xlim(0, len(steps)); bx.set_xticks(xs + 0.5); bx.set_xticklabels(range(len(steps)))
bx.set_xlabel("ledger step (each disclosure is committed at once: the fibre is an intersection, so its order does not matter)"); bx.spines["left"].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "figLA_ledger.png"), dpi=200); plt.close(fig)
# ---------------------------------------------------------------- figure 3: thimbles of each state in the plane of values (asinh scale)
def sq(z): return np.arcsinh(z.real) + 1j * np.arcsinh(z.imag)
fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.0), sharey=True)
for ax, (title, key, col) in zip(axs, (("A's disclosures", "A", CA), ("B's disclosures", "B", CB), ("both", "combined", CC))):
    v = G[key]["v"]; pos = G[key]["pos"]; s0 = 2.0 * np.abs(v).max() ** 0.5 * np.exp(0.3j)     # base point on the asinh plane
    b = sq(np.array([s0]))[0] if False else complex(np.arcsinh(abs(v).max() * 1.2) * np.cos(0.3) * 0.0 + 3.0, 2.2)
    for k, z in enumerate(v):
        w = sq(z); live = k in pos
        ax.plot([b.real, w.real], [b.imag, w.imag], color=LIVE if live else LAT, lw=3 if live else 1.2, alpha=1 if live else 0.75, zorder=3 if live else 2)
        ax.plot(w.real, w.imag, "o", color=LIVE if live else LAT, ms=9 if live else 6, mec=INK if live else "white", zorder=4)
        rank = sorted(range(len(v)), key=lambda q: v[q].real).index(k)
        ax.annotate(f"{z.real:.2f}" if abs(z.real) < 10 else f"{z.real:.0f}", (w.real, w.imag), (0, -12 - 10 * (rank % 3)), textcoords="offset points", ha="center", fontsize=7, color=INK if live else MUT)
    ax.plot(b.real, b.imag, "s", color=INK, ms=6); ax.text(b.real + 0.12, b.imag + 0.05, "$s_0$", fontsize=9)
    ax.axhline(0, color=MUT, lw=0.6); ax.set_title(title, fontsize=10, color=col); ax.set_xlabel("asinh(Re value)"); ax.set_xlim(-7.5, 4.2); ax.set_ylim(-0.6, 2.7)
axs[0].set_ylabel("asinh(Im value)")
h = [plt.Line2D([], [], color=LIVE, lw=3, label="live thimble (the selected hypothesis)"), plt.Line2D([], [], color=LAT, lw=1.2, label="latent thimbles (alternatives, live only under complexification)")]
fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=8.5); fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(OUT, "figLA_thimbles.png"), dpi=200); plt.close(fig)
# ---------------------------------------------------------------- figure 4: the six thimbles of the decision maker's state, as funnels over the plane of values
v = G["combined"]["v"]; pos = G["combined"]["pos"]; base = np.array([3.0, 2.2])
fig = plt.figure(figsize=(9.5, 6.2)); ax = fig.add_subplot(111, projection="3d")
th = np.linspace(0, 2 * np.pi, 40)
for k, z in enumerate(v):
    w = np.array([np.arcsinh(z.real), np.arcsinh(z.imag)]); live = k in pos; col = LIVE if live else LAT
    t = np.linspace(0, 1, 30); P = w[None] + t[:, None] * (base - w)[None]; rad = 0.42 * np.sqrt(t) * (1.25 if live else 1.0)   # the vanishing cycle shrinks to the critical point
    X = P[:, 0][:, None] + 0 * th[None]; Y = P[:, 1][:, None] + rad[:, None] * np.cos(th)[None]; Z = 0.9 + rad[:, None] * np.sin(th)[None] * 1.6
    ax.plot_surface(X, Y, Z, color=col, alpha=0.55 if live else 0.25, linewidth=0, shade=True)
    ax.plot([w[0]], [w[1]], [0.9], "o", color=col, mec=INK, ms=7 if live else 5)
    ax.plot([w[0], w[0]], [w[1], w[1]], [0, 0.9], color=col, lw=0.8, alpha=0.6); ax.text(w[0], w[1], -0.05, f"{z.real:.2f}" if abs(z.real) < 10 else f"{z.real:.0f}", fontsize=7, color=INK)
ax.plot([base[0]], [base[1]], [0.9], "s", color=INK, ms=6); ax.text(base[0], base[1], 1.25, "$s_0$")
xx, yy = np.meshgrid(np.linspace(-7, 4, 2), np.linspace(-1, 3, 2)); ax.plot_surface(xx, yy, 0 * xx, color="#E5E7EB", alpha=0.35)
ax.set_xlabel("asinh(Re value)"); ax.set_ylabel("asinh(Im value)"); ax.set_zticks([]); ax.view_init(elev=32, azim=-74); ax.set_box_aspect((2.6, 1.2, 0.7))
ax.set_title("The decision maker's state: six thimbles over the plane of values\n(live: gold; latent: violet; cross-sections schematic, paths and values computed)", fontsize=9.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "figLA_thimbles3d.png"), dpi=200); plt.close(fig)
print("figures written")
