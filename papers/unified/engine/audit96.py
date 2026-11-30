#!/usr/bin/env python3
"""Study 96 theorem audit (before registration): exact checks FW1-FW5 (sympy rationals).

Setting: the tangent space T of a 4-state junction cell (dimension 3), Fisher metric g = diag(1/p) restricted to T.
FW1  closure, rank and the meet of meets: for three planes S_i in T with Fisher normals n_i,
     dim(S1 cap S2 cap S3) = 3 - rank(n1, n2, n3); closure iff n1^n2^n3 = 0; and S1 cap S2 cap S3 = l12 cap l13 with
     l_ij = S_i cap S_j, so closure iff the two border lines in S1 coincide (their antiwedge in S1 vanishes).
FW2  the dual (lines-first) model: l12^l13^l23 = -2 d1^d2^d3 (first stated as +2 in discussion; the sign was wrong) for bisector lines l_ij = d_i + d_j; planes spanned by border
     lines have rank 1 or 3 only (closure is all-or-nothing and flat).
FW3  convention: planes that all contain a broadcast line l close (rank <= 2); with per-tile compliance probability c
     the closure probability is c^3, and with a second broadcast (perfect detection) it is (1 - (1-c)^2)^3.
FW4  Fisher-minimal coherent allocation: min z'Gz s.t. Az = b is feasible iff b in im A; the minimizer is unique and
     equals G^{-1}A'(A G^{-1} A')^+ b.
FW5  the metric does not change closure: replacing the Fisher metric by another positive-definite metric changes the normals
     by an invertible map, so rank(n1, n2, n3) is unchanged; the normalized volume does change.
FW6  (added before registration) the detection-conditioned closure forecast mean_v[d0_v (1-(1-c)^2)^3 + d1_v c^3].
"""
import random
from itertools import product
import sympy as sp
random.seed(96)
log = []
def check(name, ok, msg):
    log.append(("PASS " if ok else "FAIL ") + name + ": " + msg); print(log[-1]); return ok

def rq(lo=-4, hi=4):
    return sp.Rational(random.randint(lo, hi), random.randint(1, 3))
def law():
    w = [sp.Integer(random.randint(1, 6)) for _ in range(4)]; s = sum(w); return [x / s for x in w]
B = sp.Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]])          # basis of T (columns: e_k - e_4)
def G_of(p):
    return B.T * sp.diag(*[1 / x for x in p]) * B                         # Fisher Gram in the basis
def normal(P, G):
    """Fisher normal of the plane spanned by the columns of P (3x2): n with n' G P = 0"""
    return (P.T * G).nullspace()[0]
def meet(P, Q):
    """intersection of the column spans of P and Q in Q^3"""
    M = P.row_join(-Q); ns = M.nullspace()
    vs = [P * v[:P.cols, :] for v in ns]
    return sp.Matrix.hstack(*vs) if vs else sp.zeros(3, 0)

# ---------------- FW1
ok = True; counts = {1: 0, 2: 0, 3: 0}
for trial in range(300):
    p = law(); G = G_of(p)
    kind = trial % 3
    line = sp.Matrix([rq(), rq(), rq()])
    planes = []
    for i in range(3):
        if kind == 0:                                     # generic: random planes
            P = sp.Matrix.hstack(sp.Matrix([rq(), rq(), rq()]), sp.Matrix([rq(), rq(), rq()]))
        elif kind == 1:                                   # all contain a common line
            P = sp.Matrix.hstack(line, sp.Matrix([rq(), rq(), rq()]))
        else:                                             # all equal
            P = planes[0] if planes else sp.Matrix.hstack(line, sp.Matrix([rq(), rq(), rq()]))
        planes.append(P)
    if any(P.rank() < 2 for P in planes) or line == sp.zeros(3, 1):
        continue
    N = sp.Matrix.hstack(*[normal(P, G) for P in planes]); r = N.rank()
    common = meet(meet(planes[0], planes[1]), planes[2]); dimc = common.rank() if common.cols else 0
    vol0 = N.det() == 0
    ok &= dimc == 3 - r and vol0 == (r <= 2)
    l12, l13 = meet(planes[0], planes[1]), meet(planes[0], planes[2])
    if r >= 2 and l12.cols == 1 and l13.cols == 1:      # distinct planes: border lines are lines
        same = sp.Matrix.hstack(l12, l13).rank() == 1
        ok &= same == (dimc >= 1)
    counts[r] += 1
check("FW1", ok and all(counts[k] > 0 for k in counts),
      f"300 exact cases in the Fisher tangent space of a 4-state cell (rank of the normals 3: {counts[3]}, 2: {counts[2]}, 1: {counts[1]}): "
      "dim(S1 cap S2 cap S3) = 3 - rank(n1,n2,n3); closure iff n1^n2^n3 = 0; and closure iff the two border lines l12, l13 in S1 coincide "
      "(the meet of meets: S1 cap S2 cap S3 = l12 cap l13)")

# ---------------- FW2
d = [sp.Matrix(sp.symbols(f"d{i}_0:3")) for i in range(3)]
lhs = sp.Matrix.hstack(d[0] + d[1], d[0] + d[2], d[1] + d[2]).det()
rhs = -2 * sp.Matrix.hstack(*d).det()
ok2 = sp.expand(lhs - rhs) == 0
ranks = set()
for _ in range(200):
    ls = [sp.Matrix([rq(), rq(), rq()]) for _ in range(3)]
    if random.random() < 0.3:
        ls[2] = ls[0] * rq(1, 3) + ls[1] * rq(1, 3)       # coplanar lines
    if any(sp.Matrix.hstack(ls[a], ls[b]).rank() < 2 for a, b in ((0, 1), (0, 2), (1, 2))):
        continue
    G = G_of(law())
    planes = [sp.Matrix.hstack(ls[0], ls[1]), sp.Matrix.hstack(ls[0], ls[2]), sp.Matrix.hstack(ls[1], ls[2])]
    ranks.add(sp.Matrix.hstack(*[normal(P, G) for P in planes]).rank())
check("FW2", ok2 and ranks == {1, 3},
      "symbolically (d1+d2)^(d1+d3)^(d2+d3) = -2 d1^d2^d3 (the coefficient matrix has determinant -2); when each tile's plane is spanned by its two border lines, the rank of the normals "
      f"is only ever {sorted(ranks)}: the lines-first model closes all-or-nothing and flat, never along a line")

# ---------------- FW3
ok3 = True
for _ in range(100):
    G = G_of(law()); line = sp.Matrix([rq(), rq(), rq()])
    if line == sp.zeros(3, 1):
        continue
    planes = [sp.Matrix.hstack(line, sp.Matrix([rq(), rq(), rq()])) for _ in range(3)]
    if any(P.rank() < 2 for P in planes):
        continue
    ok3 &= sp.Matrix.hstack(*[normal(P, G) for P in planes]).rank() <= 2
c = sp.Symbol("c")
one = sum((c if a else 1 - c) * (c if b2 else 1 - c) * (c if d2 else 1 - c) for a, b2, d2 in product((0, 1), repeat=3) if a and b2 and d2)
# two rounds: a tile contains the line after round 2 iff it complied in round 1 or round 2
q = 1 - (1 - c) ** 2
two = sum(sp.Mul(*[(q if s else 1 - q) for s in pat]) for pat in product((0, 1), repeat=3) if all(pat))
ok3 &= sp.expand(one - c ** 3) == 0 and sp.expand(two - (1 - (1 - c) ** 2) ** 3) == 0
check("FW3", ok3, "planes that all contain a broadcast line always close (100 exact cases); per-tile compliance c gives closure probability c^3 "
      "after one broadcast and (1-(1-c)^2)^3 after two (perfect detection), by exact enumeration: 0, 0.027, 0.216, 0.729, 1 and "
      "0, 0.1327, 0.5927, 0.9703, 1 at c = 0, 0.3, 0.6, 0.9, 1")

# ---------------- FW4
ok4 = True
for _ in range(40):
    n, m = random.randint(3, 6), random.randint(1, 4)
    A = sp.Matrix(m, n, lambda i, j: random.randint(-2, 2))
    if random.random() < 0.3 and m > 1:
        A = A.col_join(A[0, :] * 2)                       # redundant row
    Gd = sp.diag(*[sp.Rational(random.randint(1, 5), random.randint(1, 3)) for _ in range(n)])
    feasible = random.random() < 0.7
    if feasible:
        b = A * sp.Matrix([random.randint(-3, 3) for _ in range(n)])
    else:
        b = sp.Matrix([random.randint(-3, 3) for _ in range(A.rows)])
    cons = A.rank() == A.row_join(b).rank()
    z = Gd.inv() * A.T * (A * Gd.inv() * A.T).pinv() * b
    if cons:
        ok4 &= sp.simplify(A * z - b) == sp.zeros(A.rows, 1)
        # any other feasible point has larger G-norm: z + k with k in ker A
        for k in A.nullspace():
            ok4 &= sp.simplify(((z + k).T * Gd * (z + k))[0] - (z.T * Gd * z)[0]) > 0
            ok4 &= sp.simplify((k.T * Gd * z)[0]) == 0
    else:
        ok4 &= sp.simplify(A * z - b) != sp.zeros(A.rows, 1)
check("FW4", ok4, "40 exact problems (some with redundant rows, some infeasible): z* = G^{-1}A'(AG^{-1}A')^+ b solves Az = b exactly when b is in im A, "
      "is G-orthogonal to ker A, and every other feasible point z* + k (k in ker A) has strictly larger Fisher norm; when b is not in im A, Az* != b")

# ---------------- FW5
ok5 = True; vol_changed = False
for _ in range(60):
    p1, p2 = law(), law(); G1, G2 = G_of(p1), G_of(p2)
    planes = [sp.Matrix.hstack(sp.Matrix([rq(), rq(), rq()]), sp.Matrix([rq(), rq(), rq()])) for _ in range(3)]
    if random.random() < 0.5:
        line = sp.Matrix([1, 2, -1]); planes = [sp.Matrix.hstack(line, P[:, 1]) for P in planes]
    if any(P.rank() < 2 for P in planes):
        continue
    N1 = sp.Matrix.hstack(*[normal(P, G1) for P in planes]); N2 = sp.Matrix.hstack(*[normal(P, G2) for P in planes])
    ok5 &= N1.rank() == N2.rank()
    def nvol(N, G):
        cols = [N[:, k] / sp.sqrt((N[:, k].T * G * N[:, k])[0]) for k in range(3)]
        M = sp.Matrix.hstack(*cols); return sp.sqrt(sp.simplify((M.T * G * M).det()))
    if N1.rank() == 3 and sp.N(nvol(N1, G1) - nvol(N2, G2)) != 0:
        vol_changed = True
check("FW5", ok5 and vol_changed, "60 exact cases with two different positive-definite metrics: the rank of the normals (hence closure and its dimension) never changes; "
      "the normalized Fisher volume of open junctions does change: closure is metric-free, its size is Fisher")

# ---------------- FW6 (added before registration): the detection-conditioned closure forecast
# A junction first broadcast before round 1 closes iff each of its three tiles complied in round 1 or 2; first broadcast
# before round 2 iff each complied in round 2; never broadcast: never closes (its planes never move). Compliance is per
# tile and per round and shared across the junctions of a tile, so junctions are correlated, but by linearity the expected
# closure fraction is mean_v [ d0_v (1-(1-c)^2)^3 + d1_v c^3 ] with d0, d1 the CM's first-broadcast indicators. Exact
# enumeration over all compliance patterns on a small map with shared tiles (5 tiles, 3 junctions).
tiles, juncs = range(5), [(0, 1, 2), (1, 2, 3), (2, 3, 4)]
ok6 = True
for first in product((1, 2, None), repeat=3):
    E = 0
    for pat in product((0, 1), repeat=10):                           # tile k complies in round 1: pat[k], round 2: pat[5+k]
        w = sp.Mul(*[c if b else 1 - c for b in pat])
        closed = 0
        for v, j in enumerate(juncs):
            if first[v] == 1:
                closed += all(pat[k] or pat[5 + k] for k in j)
            elif first[v] == 2:
                closed += all(pat[5 + k] for k in j)
        E += w * sp.Rational(closed, 3)
    F = sum(((1 - (1 - c) ** 2) ** 3 if f == 1 else c ** 3 if f == 2 else 0) for f in first) / 3
    ok6 &= sp.expand(E - F) == 0
check("FW6", ok6, "exact enumeration of all 2^10 compliance patterns (5 tiles, 3 junctions sharing tiles, every first-broadcast record): "
      "the expected closure fraction is mean_v [ d0_v (1-(1-c)^2)^3 + d1_v c^3 ], so the country maker's detection record "
      "fixes the closure forecast; a junction it never broadcasts never closes")
open(__file__.replace(".py", "_output.txt"), "w").write("\n".join(log) + "\n")
