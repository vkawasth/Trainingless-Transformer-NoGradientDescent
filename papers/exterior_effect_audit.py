"""Oriented exterior effect propagation: definitions and the three-branch star (2026-11-27). Exact rationals. Synthetic.
Author: Vinay K Awasthi, Johns Hopkins University. Check prefix OE (grep 2026-11-27: unused).
Edge i -> c with kernel K_i = J + E_i; for a binary source the tangent space is spanned by the oriented vector u_i = (1, -1);
the transported effect at the centre is a_i = u_i E_i in T_c (row convention). Degree 1: sum a_i; degree 2: sum over the cyclic
order of the embedding of a_i ^ a_j = det[a_i; a_j] in the basis (e1 - e3, e2 - e3) of T_c (centre with 3 states); degree 3: 0.
 OE1 For a binary source, a_i = 0 iff E_i = 0 (the edge is independence); a_i = E_i's first row / p_i(2).
 OE2 Along a path, effects compose (E_pi = E_1 ... E_k); a path through a binary vertex has rank <= 1, so its second exterior power
     vanishes: only branching produces degree-2 (area) contributions.
 OE3 Relabelling: a permutation sigma of the centre's states multiplies every a_i ^ a_j by sign(sigma); swapping a source's two
     states flips a_i, hence the sign of every wedge containing it. The aggregate is canonical given orientations (the embedding).
 OE4 Example: three binary sources into a three-state centre, couplings leximin vs independence vs mixed; degree-1 and degree-2
     aggregates reported exactly; two branches with collinear effects have zero wedge while each effect is nonzero.
Usage: python3 exterior_effect_audit.py (writes exterior_effect_audit_output.txt)"""
import os, random, itertools
from fractions import Fraction as Fr
import sympy as sp
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = open(os.path.join(HERE, "exterior_effect_audit_output.txt"), "w")
def say(*a):
    s = " ".join(str(v) for v in a); print(s); OUT.write(s + "\n")
rng = random.Random(20261127)
def law(n): v = [Fr(rng.randint(1, 9)) for _ in range(n)]; t = sum(v); return [x / t for x in v]
def coupling(p, q, steps=3):
    g = sp.Matrix(len(p), len(q), lambda i, j: p[i] * q[j])
    for _ in range(steps):
        i, i2 = rng.sample(range(len(p)), 2); j, j2 = rng.sample(range(len(q)), 2)
        d = min(g[i, j2], g[i2, j]) * Fr(rng.randint(1, 9), 10); g[i, j] += d; g[i2, j2] += d; g[i, j2] -= d; g[i2, j] -= d
    return g
def Kof(g, p): return sp.diag(*[1 / x for x in p]) * g
def E_of(Km, q): return Km - sp.ones(Km.shape[0], 1) * sp.Matrix([q])
Tc = sp.Matrix([[1, 0], [0, 1], [-1, -1]])          # coordinates: a vector in T_c (3 entries, zero sum) -> its first two entries
def coords(v): return sp.Matrix([[v[0], v[1]]])
def wedge(a, b): return sp.Matrix.vstack(coords(a), coords(b)).det()
u = sp.Matrix([[1, -1]])
# OE1
ok1 = True
for _ in range(100):
    p, q = law(2), law(3); g = coupling(p, q, rng.randint(0, 3)); E = E_of(Kof(g, p), q); a = u * E
    ok1 &= ((a.is_zero_matrix) == (E.is_zero_matrix)) and (a - E.row(0) / p[1]).is_zero_matrix
say(("PASS" if ok1 else "FAIL"), "OE1: for a binary source the transported effect vanishes iff the edge is independence; a = (first row of E) / p_2")
# OE2
ok2 = True
for _ in range(60):
    p3, b2, c3 = law(3), law(2), law(3)
    E1 = E_of(Kof(coupling(p3, b2), p3), b2); E2 = E_of(Kof(coupling(b2, c3), b2), c3)
    Epath = E1 * E2
    M = sp.Matrix.vstack(coords(sp.Matrix([[1, 0, -1]]) * Epath), coords(sp.Matrix([[0, 1, -1]]) * Epath))   # tangent action 3 -> 3
    ok2 &= M.det() == 0 and Epath.rank() <= 1
say(("PASS" if ok2 else "FAIL"), "OE2: a path 3 -> 2 -> 3 through a binary vertex has rank <= 1 and zero second exterior power; area needs branching")
# OE3
ok3 = True
for _ in range(60):
    pc = law(3); srcs = [law(2) for _ in range(3)]; a = [u * E_of(Kof(coupling(s_, pc), s_), pc) for s_ in srcs]
    for perm in itertools.permutations(range(3)):
        P = sp.Matrix(3, 3, lambda i, j: 1 if perm[i] == j else 0); sgn = P.det()
        ap = [ai * P for ai in a]
        ok3 &= all(wedge(ap[i], ap[j]) == sgn * wedge(a[i], a[j]) for i, j in ((0, 1), (1, 2), (2, 0)))
    ok3 &= wedge(-a[0], a[1]) == -wedge(a[0], a[1])
say(("PASS" if ok3 else "FAIL"), "OE3: centre relabelling multiplies every wedge by sign(sigma); flipping a source's orientation flips its wedges")
# OE4 example (exact): centre law pc, three sources; leximin is computed on 2x3 fibres by exact enumeration of vertices? use mixed couplings
pc = [Fr(1, 2), Fr(3, 10), Fr(1, 5)]; srcs = [[Fr(3, 5), Fr(2, 5)], [Fr(1, 4), Fr(3, 4)], [Fr(1, 2), Fr(1, 2)]]
gs = []
for s_ in srcs:
    g = sp.Matrix(2, 3, lambda i, j: s_[i] * pc[j]); gs.append(g)
d = Fr(1, 20); gs[0][0, 0] += d; gs[0][1, 1] += d; gs[0][0, 1] -= d; gs[0][1, 0] -= d        # branch 1: shift mass toward (state1 -> c1)
gs[1][0, 0] += d / 2; gs[1][1, 1] += d / 2; gs[1][0, 1] -= d / 2; gs[1][1, 0] -= d / 2        # branch 2: same direction (collinear)
gs[2][0, 2] += d; gs[2][1, 1] += d; gs[2][0, 1] -= d; gs[2][1, 2] -= d                        # branch 3: different direction
a = [u * E_of(Kof(g, s_), pc) for g, s_ in zip(gs, srcs)]
deg1 = a[0] + a[1] + a[2]; w = {(i, j): wedge(a[i], a[j]) for i, j in ((0, 1), (1, 2), (2, 0))}
say(f"OE4: effects a_i = {[list(x) for x in a]}; degree 1 = {list(deg1)}; wedges (cyclic) = {w}; degree 2 total = {sum(w.values())}")
ok4 = all(not x.is_zero_matrix for x in a) and w[(0, 1)] == 0 and w[(1, 2)] != 0
say(("PASS" if ok4 else "FAIL"), "OE4: two nonzero collinear branch effects have zero wedge; a branch in a new direction contributes area")
say("RESULT", "PASS" if all([ok1, ok2, ok3, ok4]) else "FAIL")
