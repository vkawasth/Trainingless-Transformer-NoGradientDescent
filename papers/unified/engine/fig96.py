"""viz34 figure (2026-11-26, not registered): left, the 96 critical values of the 3x4 mirror at the Study 91 calibration point
(L = 20; synthetic margins); right, the tropical picture: the 52 cells of the subdivision induced by the margins, sized and shaded by
how many critical points each carries (1, 2, 3 or 5), joined when they share a facet (dual graph: 134 edges, 83 independent cycles)."""
import json, numpy as np, networkx as nx, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Carlito", "font.size": 11})
z = np.load("sols_L20.npz"); x = z["x"]; v = z["v"]; L = float(z["L"])
u = x[:, :3]; w = np.c_[x[:, 3:], np.zeros(len(x))]; P = u[:, :, None] + w[:, None, :]
realv = np.abs(v.imag) < 1e-8 * (1 + np.abs(v)); pos = np.all((np.abs(P.imag) < 1e-8 * np.abs(P)) & (P.real > 0), axis=(1, 2))
INK, MUTE, ACC, SEQ = "#1f2733", "#6b7686", "#c2410c", {1: "#c9d8ee", 2: "#8fb0de", 3: "#4f7fc4", 5: "#1f4e94"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.2), dpi=160)
for ax in (a1, a2):
    for s in ax.spines.values(): s.set_color("#c8ced6")
a1.scatter(v.real[~realv], v.imag[~realv], s=22, color="#4f7fc4", label=f"non-real values ({(~realv).sum()})", zorder=3, edgecolor="white", lw=0.6)
a1.scatter(v.real[realv & ~pos], v.imag[realv & ~pos], s=28, marker="s", color=INK, label=f"real values ({(realv & ~pos).sum()})", zorder=4, edgecolor="white", lw=0.6)
a1.scatter(v.real[pos], v.imag[pos], s=90, marker="*", color=ACC, label="real positive branch (Part I selector)", zorder=5, edgecolor="white", lw=0.6)
a1.axhline(0, color="#d5dae1", lw=0.8, zorder=1); a1.set_xscale("symlog", linthresh=1e-3); a1.set_yscale("symlog", linthresh=1e-3)
a1.set_xlabel("Re W (symlog)"); a1.set_ylabel("Im W (symlog)"); a1.grid(color="#eef0f3", lw=0.6)
a1.set_title(f"96 critical values, 3×4 mirror (L = {L:g})", color=INK, loc="left"); a1.legend(frameon=False, loc="upper left", fontsize=9.5)
d = json.load(open("subdiv34_calib.json")); vols = d["vols"]; G = nx.Graph(); G.add_nodes_from(range(len(vols))); G.add_edges_from(d["edges"])
pos2 = nx.kamada_kawai_layout(G)
nx.draw_networkx_edges(G, pos2, ax=a2, edge_color="#c8ced6", width=0.9)
for k in (1, 2, 3, 5):
    nodes = [n for n in G if vols[n] == k]
    nx.draw_networkx_nodes(G, pos2, nodelist=nodes, ax=a2, node_size=60 + 70 * k, node_color=SEQ[k], edgecolors="white", linewidths=1.0,
                           label=f"cell carries {k} critical point{'s' if k > 1 else ''} ({len(nodes)} cell{'s' if len(nodes) > 1 else ''})")
a2.set_title("Tropical picture: 52 cells, 96 points, 83 independent cycles", color=INK, loc="left")
a2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=9.5); a2.set_axis_off()
fig.text(0.5, 0.01, "Right: cells of the subdivision of the Newton polytope induced by the margins (heights f_i g_j); as L grows, each cell's critical points "
         "localise together. Two cells are joined when they share a facet. The graph has cycles: no tree.", ha="center", color=MUTE, fontsize=9.5)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig("fig96.png"); print("written fig96.png; real", int(realv.sum()), "positive", int(pos.sum()))
