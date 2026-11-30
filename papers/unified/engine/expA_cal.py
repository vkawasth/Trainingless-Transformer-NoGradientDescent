"""CALIBRATION (Study 93 Experiment A), seeds 9311-9318: shifted pair (same climatology, shift k = 3) vs control (other climatology).
Sequences compared on the overlapping weeks (region 2 week w = region 1 week w + k); normalised edit distance."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np, lib93 as X
k = 3; rows = []
for s in range(9311, 9319):
    c1 = X.climatology(s); c2 = X.climatology(s + 1000)
    F1, G1 = X.region(c1, k, s + 1); F2, G2 = X.region(c1, 0, s + 2); F3, G3 = X.region(c2, 0, s + 3)    # region 2 runs k weeks behind
    e1, e2, e3 = X.events(F1, G1), X.events(F2, G2), X.events(F3, G3)
    if None in (e1, e2, e3): print(s, "solve failed"); continue
    a = X.overlap_seq(e1, 0, 13 - k); b = [lab for t, lab in e2 if k <= t < 13]; c = [lab for t, lab in e3 if k <= t < 13]
    rows.append((X.edit(a, b), X.edit(a, c), len(a), len(b), len(c))); print(s, "shifted d = %.2f, control d = %.2f, lengths" % rows[-1][:2], rows[-1][2:], flush=True)
r = np.array(rows); print("shifted d: mean %.2f max %.2f | control d: mean %.2f min %.2f" % (r[:, 0].mean(), r[:, 0].max(), r[:, 1].mean(), r[:, 1].min()))
