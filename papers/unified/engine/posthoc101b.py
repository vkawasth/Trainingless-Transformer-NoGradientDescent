#!/usr/bin/env python3
"""Study 101b, POST HOC: where the folds are. For thimbles 1 and 2, bin the Jacobian signs of the thimble points lying over the deep
faces on the 80 x 80 grid of Study 100; a cell receiving both signs lies under a fold. Also: at which snapshot (how far along the
thimble, in log t / log R) the opposite-sign points occur."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "study100_ladder"))
from geom100 import stop_distance, big_face, TWO_PI
wrap = lambda x: (x + np.pi) % TWO_PI - np.pi; out = []
for p in (0, 1):
    z = np.load(f"thimbleB_{p}.npz"); U, L, off, marks = z["U"], z["L"], z["off"], z["marks"]
    plus = np.zeros((80, 80), int); minus = np.zeros((80, 80), int); minority_snap = []
    for i in range(len(off) - 2):
        u0, l0 = U[off[i]:off[i + 1]], L[off[i]:off[i + 1]]; u1, l1 = U[off[i + 1]:off[i + 2]], L[off[i + 1]:off[i + 2]]
        o0 = np.argsort(l0); u0, l0 = u0[o0], l0[o0]; o1 = np.argsort(l1); u1, l1 = u1[o1], l1[o1]
        pos = np.minimum(np.searchsorted(l1, l0), len(l1) - 1); match = np.abs(l1[pos] - l0) < 1e-15
        a0 = u0.imag; dt = wrap(u1[pos].imag - a0); ds = wrap(np.roll(a0, -1, 0) - a0); det = dt[:, 0] * ds[:, 1] - dt[:, 1] * ds[:, 0]
        pts = a0 % TWO_PI; deep = (stop_distance(pts) >= 0.5) & match & (det != 0)
        ij = np.floor(pts[deep] / TWO_PI * 80).astype(int) % 80; s = det[deep] > 0
        np.add.at(plus, (ij[s, 1], ij[s, 0]), 1); np.add.at(minus, (ij[~s, 1], ij[~s, 0]), 1)
        if (~s).any() and s.any(): minority_snap.append(i)
    both = int(np.sum((plus > 0) & (minus > 0))); anyc = int(np.sum((plus > 0) | (minus > 0)))
    seg = np.searchsorted(marks, np.array(minority_snap), side="right") if minority_snap else []
    msg = (f"thimble {p + 1}: deep grid cells under the thimble {anyc}, of which under a fold (both signs) {both}; snapshots containing both signs "
           f"{len(minority_snap)} of {len(off) - 1}, by segment (0 = critical point to R = 480, then rungs) {np.bincount(seg, minlength=5).tolist() if len(seg) else []}")
    print(msg); out.append(msg)
open("posthoc101b_output.txt", "w").write("\n".join(out) + "\n")
