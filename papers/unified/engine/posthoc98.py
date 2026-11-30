#!/usr/bin/env python3
"""Study 98, POST HOC (after the registered run, in which Q1 and Q2 FAILED): how close the failure was. For each thimble, the share of
deep-interior grid points of each big face carrying each degree value; the swapped-labeling comparison face by face; signs.
Reads results98.json; nothing is recomputed. Output posthoc98_output.txt."""
import json, numpy as np
from core98 import line_distance, big_face
R = json.load(open("results98.json")); g = np.array(R["grid"]); deep = line_distance(g) >= 0.5; faces = big_face(g); out = []
P = R["predicted"]
for i, d in enumerate(R["degrees"]):
    d = np.array(d); row = []
    for f in ("lower", "upper"):
        m = deep & (faces == f); vals, cnt = np.unique(d[m], return_counts=True)
        row.append(f"{f}: " + ", ".join(f"{v} ({c / m.sum():.3f})" for v, c in zip(vals, cnt)))
    pred_sw = (P[i][1], P[i][0])
    out.append(f"thimble {i + 1}: " + "; ".join(row) + f"; predicted chi under the swapped labeling (lower, upper) = {pred_sw}")
open("posthoc98_output.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
