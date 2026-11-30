"""CALIBRATION (Study 93 Experiment B): regular subdivision of the 3x4 exponent configuration induced by heights 0 on the old 2x3
cells (rows 0,1 x cols 0,1,2) and 1 on the new cells (row 2, column 3). Cell volumes must sum to 96."""
import math, numpy as np, itertools
from scipy.spatial import ConvexHull
import sys; sys.path.insert(0, "."); from cayley_cal import expo
m = expo(3, 4); keys = list(m); P = np.array([m[k] for k in keys], float)
def cells(hfun):
    L = np.c_[P, [hfun(k) for k in keys]]; H = ConvexHull(L, qhull_options="Qt")
    out = {}
    for eq, simp in zip(H.equations, H.simplices):
        if eq[-2] < -1e-9:                                                     # lower facet
            key = tuple(np.round(eq, 6)); out.setdefault(key, set()).update(simp.tolist())
    res = []
    for key, idx in out.items():
        idx = sorted(idx); Q = P[idx]; v = ConvexHull(Q).volume * math.factorial(6) if np.linalg.matrix_rank(Q - Q[0]) == 6 else 0
        res.append((round(v, 3), [keys[i] for i in idx]))
    return res
for name, hf in (("new row and column at height 1", lambda k: 0 if (k[0] < 2 and k[1] < 3) else 1),
                 ("new column only (3x3 old block)", lambda k: 0 if k[1] < 3 else 1),
                 ("new row only (2x4 old block)", lambda k: 0 if k[0] < 2 else 1)):
    C = cells(hf); tot = sum(v for v, _ in C)
    old = [(v, ks) for v, ks in C if all(k in ks for k in [(i, j) for i in range(2 if 'column' not in name or 'row' in name else 3) for j in range(3 if 'row only' not in name else 4)])]
    print(f"{name}: {len(C)} cells, total volume {tot:.1f}; volumes {sorted(v for v, _ in C)}")
    for v, ks in C: print("   ", v, "old points in cell:", sum(1 for k in ks if hf(k) == 0), "new:", sum(1 for k in ks if hf(k) == 1))
