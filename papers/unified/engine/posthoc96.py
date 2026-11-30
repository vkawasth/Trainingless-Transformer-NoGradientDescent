#!/usr/bin/env python3
"""Study 96, POST HOC (after the registered run): which closed junctions closed far from the ideal line, and why.
Re-runs the registered seed deterministically at c = 1 (same as run96.py) and lists line angles > 10 degrees."""
import json, numpy as np
from core96 import run_rounds, line_angle, nvol, plane_normal_w
t = json.load(open("../study95_tiling/truth95.json")); nm = t["names"]
C, h = run_rounds(960096, 1.0, 300000, 0.9, 0.10)
out = []
for v in sorted(C.broadcast):
    a = np.degrees(line_angle(C.broadcast[v], C.ideal_line(v)))
    if a > 10:
        out.append(f"{'-'.join(nm[s] for s in t['tripoints'][v])}: angle {a:.1f} deg, first broadcast round {C.first[v]}, "
                   f"round-0 true volume {h[0]['true_vol'][v]:.3f}, CM volume {h[0]['cm_vol'][v]:.3f}")
angs = [np.degrees(line_angle(C.broadcast[v], C.ideal_line(v))) for v in C.broadcast]
out.append(f"all {len(angs)} broadcast junctions: angles > 10 deg: {sum(a > 10 for a in angs)}; quartiles {np.round(np.percentile(angs, [25, 50, 75]), 2).tolist()}")
open("posthoc96_output.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
# conditioning of the ideal best-line problem: gap between the two smallest eigenvalues of sum n_i n_i'
gaps = {}
for v in C.broadcast:
    M = sum(np.outer(n, n) for n in (plane_normal_w(C.pref[(i, v)]) for i in C.J[v])); w = np.linalg.eigvalsh(M); gaps[v] = w[1] - w[0]
big = [v for v in C.broadcast if np.degrees(line_angle(C.broadcast[v], C.ideal_line(v))) > 10]
g = sorted(gaps.values())
msg = (f"eigen-gap of the ideal line problem: the two outliers {[round(gaps[v], 3) for v in big]}; ranks among 50 "
       f"{[g.index(gaps[v]) + 1 for v in big]} (1 = smallest); median gap {np.median(g):.3f}")
open("posthoc96_output.txt", "a").write(msg + "\n"); print(msg)
