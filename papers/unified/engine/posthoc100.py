#!/usr/bin/env python3
"""Study 100, POST HOC (after the single evaluation): how far each vanishing cycle's Arg image reaches from the stop lines, per rung
(max and 99th percentile of the distance, radians). The registered checks used a fixed 0.5 rad margin; this shows the margin's role."""
import os, json, pickle, numpy as np
from geom100 import *
P = json.load(open("prediction100.json")); tr75 = pickle.load(open(os.path.join("..", "study75_cat", "transport75.pkl"), "rb")); out = []
for k, R in enumerate(LADDER):
    rows = []
    for p in range(6):
        u = (tr75[p]["u"] if k == 0 else pickle.load(open(f"rung_{k}.pkl", "rb"))[p]["u"])
        d = stop_distance(u.imag % TWO_PI); rows.append(f"T{p + 1} max {d.max():.3f} p99 {np.percentile(d, 99):.3f}")
    out.append(f"R = {R:.0f}: " + "; ".join(rows)); print(out[-1])
open("posthoc100_output.txt", "w").write("\n".join(out) + "\n")
