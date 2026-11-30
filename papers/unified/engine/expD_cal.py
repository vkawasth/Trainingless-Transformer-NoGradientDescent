"""CALIBRATION (Study 93 Experiment D), seed 9321: a ring of three honest/masked sources on binary (S seeding, R rain, U runoff).
A masked source keeps its single marginals (no-signalling) but replaces its pair table by a mixture with the opposite-dependence
coupling at strength m. Records the contextual fraction (= lift defect, prop:lift) vs m, and the same with a fourth source closing a
second cycle through a new variable W (cycle rank 2, prop:liftgraph)."""
import os, sys, itertools, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "explore_rings"))
from scipy.optimize import linprog
rng = np.random.default_rng(9321)
def joint(n):                                                            # random positive joint law on n binary variables
    p = rng.dirichlet(np.ones(2 ** n)); return {v: p[i] for i, v in enumerate(itertools.product((0, 1), repeat=n))}
def pair(J, a, b):
    T = {(x, y): 0.0 for x in (0, 1) for y in (0, 1)}
    for v, p in J.items(): T[(v[a], v[b])] += p
    return T
def anti(T):                                                             # coupling with the same margins and opposite dependence
    pa, pb = T[(1, 0)] + T[(1, 1)], T[(0, 1)] + T[(1, 1)]; c = pa * pb - (T[(1, 1)] - pa * pb)
    c = min(max(c, max(0, pa + pb - 1)), min(pa, pb)); return {(1, 1): c, (1, 0): pa - c, (0, 1): pb - c, (0, 0): 1 - pa - pb + c}
def mix(T, U, m): return {k: (1 - m) * T[k] + m * U[k] for k in T}
def cf(nv, ctx):
    G = list(itertools.product((0, 1), repeat=nv)); A = []; b = []
    for (a, bb), T in ctx:
        for (x, y), p in T.items(): A.append([1.0 if (g[a] == x and g[bb] == y) else 0.0 for g in G]); b.append(p)
    return 1 + linprog(-np.ones(len(G)), A_ub=A, b_ub=b, bounds=(0, None), method="highs").fun
for m in (0.0, 0.25, 0.5, 0.75, 1.0):
    det3 = []; det4 = []
    for _ in range(100):
        J = joint(4)                                                      # S=0, R=1, U=2, W=3
        ring = [((0, 1), pair(J, 0, 1)), ((1, 2), pair(J, 1, 2)), ((2, 0), mix(pair(J, 2, 0), anti(pair(J, 2, 0)), m))]
        det3.append(cf(3, ring) > 1e-9)
        ring4 = ring + [((1, 3), pair(J, 1, 3)), ((3, 0), pair(J, 3, 0))]
        det4.append(cf(4, ring4) > 1e-9)
    print(f"mask strength {m:.2f}: masked source detected (CF > 0) in {np.mean(det3):.2f} of rings (rank 1), {np.mean(det4):.2f} with a fourth source (rank 2)")
# a second, honest report on the masked pair itself (an anchor): two contexts on the same pair -> cycle of length 2
def cf_dup(J, m):
    ctx = [((0, 1), pair(J, 0, 1)), ((1, 2), pair(J, 1, 2)), ((2, 0), mix(pair(J, 2, 0), anti(pair(J, 2, 0)), m))]
    G = list(itertools.product((0, 1), repeat=3)); A = []; b = []
    for (a, bb), T in ctx + [((2, 0), pair(J, 2, 0))]:
        for (x, y), p in T.items(): A.append([1.0 if (g[a] == x and g[bb] == y) else 0.0 for g in G]); b.append(p)
    return 1 + linprog(-np.ones(len(G)), A_ub=A, b_ub=b, bounds=(0, None), method="highs").fun
for m in (0.25, 0.5, 1.0):
    v = [cf_dup(joint(4), m) for _ in range(100)]; print(f"mask {m:.2f} with an honest second report on the masked pair: detected {np.mean([x > 1e-9 for x in v]):.2f}, mean CF {np.mean(v):.3f}")
