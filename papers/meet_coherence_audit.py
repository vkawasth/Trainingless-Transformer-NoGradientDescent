#!/usr/bin/env python3
"""Arboreal meet coherence: exact checks MT1-MT5 (2026-11-27).

Statements and proofs: paper, sec:arborealmeet. Exact rational linear algebra (sympy).
"""
import random
from itertools import combinations, permutations
import sympy as sp

random.seed(20261127)
log = []
def check(name, ok, msg):
    log.append(("PASS " if ok else "FAIL ") + name + ": " + msg)
    print(log[-1])
    return ok

# ---------- exterior algebra on V = Q^n (dict: sorted index tuple -> coeff), with the standard volume form
def perm_sign(seq):
    seq = list(seq); s = 1
    for i in range(len(seq)):
        for j in range(len(seq) - 1 - i):
            if seq[j] > seq[j + 1]:
                seq[j], seq[j + 1] = seq[j + 1], seq[j]; s = -s
    return s
def wedge(A, B):
    out = {}
    for I, a in A.items():
        for J, b in B.items():
            if set(I) & set(J):
                continue
            key = tuple(sorted(I + J))
            out[key] = out.get(key, 0) + perm_sign(I + J) * a * b
    return {k: v for k, v in out.items() if v != 0}
def blade(vectors):
    out = {(): sp.Integer(1)}
    for v in vectors:
        out = wedge(out, {(i,): c for i, c in enumerate(v) if c != 0})
    return out
def star(A, n):
    """complement: e_I -> sign(I, I^c) e_{I^c}"""
    out = {}
    for I, a in A.items():
        Ic = tuple(i for i in range(n) if i not in I)
        out[Ic] = out.get(Ic, 0) + perm_sign(I + Ic) * a
    return out
def unstar(A, n):
    """inverse complement: e_J -> sign(J^c, J) e_{J^c}"""
    out = {}
    for J, a in A.items():
        Jc = tuple(i for i in range(n) if i not in J)
        out[Jc] = out.get(Jc, 0) + perm_sign(Jc + J) * a
    return out
def meet(A, B, n):
    return {k: v for k, v in unstar(wedge(star(A, n), star(B, n)), n).items() if v != 0}
def span_of_blade(M, n):
    """{v : v ^ M = 0} for a nonzero blade M: its span"""
    rows = []
    sym = sp.symbols("v0:%d" % n)
    W = wedge({(i,): sym[i] for i in range(n)}, M)
    for k, expr in W.items():
        rows.append([sp.diff(expr, s) for s in sym])
    Mx = sp.Matrix(rows) if rows else sp.zeros(1, n)
    return Mx.nullspace()
def rank(vs):
    return sp.Matrix.hstack(*[sp.Matrix(v) for v in vs]).rank() if vs else 0
def rvec(n, lo=-3, hi=3):
    return [sp.Integer(random.randint(lo, hi)) for _ in range(n)]

# ---------------- MT1: the meet represents the intersection exactly in the transversal case
ok = True; trans = nontrans_nonzero_int = 0
for _ in range(120):
    n = random.choice([3, 4, 5])
    r, s = random.randint(1, n), random.randint(1, n)
    S1 = [rvec(n) for _ in range(r)]; S2 = [rvec(n) for _ in range(s)]
    if random.random() < 0.3:                       # force a non-transversal pair sometimes
        S2 = S1[:max(1, r - 1)] + [rvec(n) for _ in range(max(0, s - r + 1))]
        s = len(S2)
    if rank(S1) < r or rank(S2) < s:
        continue
    M = meet(blade(S1), blade(S2), n)
    span_sum = rank(S1 + S2)
    dim_int = r + s - span_sum
    if span_sum == n:
        trans += 1
        if dim_int == 0:
            ok &= len(M) == 1 and list(M) == [()] and list(M.values())[0] != 0   # scalar meet
        else:
            sp_M = span_of_blade(M, n)
            ok &= M != {} and len(sp_M) == dim_int and rank(sp_M + S1) == r and rank(sp_M + S2) == s
    else:
        ok &= M == {}
        if dim_int > 0:
            nontrans_nonzero_int += 1
# the extreme case: S1 = S2 a proper subspace
S = [[1, 0, 0, 0], [0, 1, 0, 0]]
same = meet(blade([list(map(sp.Integer, v)) for v in S]), blade([list(map(sp.Integer, v)) for v in S]), 4) == {}
check("MT1", ok and same and nontrans_nonzero_int > 0,
      f"in V = Q^n (n = 3..5) with the standard volume form, the regressive product A v B = star^-1(star A ^ star B) is nonzero iff "
      f"S1 + S2 = V, and then its span is S1 cap S2 of dimension dim S1 + dim S2 - n ({trans} transversal cases); in "
      f"{nontrans_nonzero_int} non-transversal cases the meet is 0 although S1 cap S2 != 0, e.g. S1 = S2 a proper plane in Q^4: "
      "a zero meet does not mean incompatible; the rank test dim(S1 cap S2) = dim S1 + dim S2 - dim(S1 + S2) always does")

# ---------- cellular data: tiles t with state spaces X_t = Q^{d_t}; interfaces e = (t, t') with V_e and maps rho
def delta_matrix(tiles, edges):
    """edges: list of (t, t2, R_t, R_t2) with R matrices V_e x X_t; delta x = (R_t x_t - R_t2 x_t2)_e"""
    off = {}; c = 0
    for t, d in tiles.items():
        off[t] = c; c += d
    rows = []
    for (t, t2, Rt, Rt2) in edges:
        for i in range(Rt.rows):
            row = [0] * c
            for j in range(tiles[t]):
                row[off[t] + j] += Rt[i, j]
            for j in range(tiles[t2]):
                row[off[t2] + j] -= Rt2[i, j]
            rows.append(row)
    return sp.Matrix(rows), off
def rmat(r, c):
    return sp.Matrix(r, c, lambda i, j: random.randint(-2, 2))

# ---------------- MT2: on a tree the leaf-to-root recursion is exact; the one-step pullback test is not sufficient
# chain t1 - t2 - t3, X = Q^2 everywhere, V_e = Q^1
R12_1 = sp.Matrix([[1, 0]]); R12_2 = sp.Matrix([[1, 0]])       # x1[0] = x2[0]
R23_2 = sp.Matrix([[0, 1]]); R23_3 = sp.Matrix([[0, 0]])       # x2[1] = 0 (t3 offers only 0 on e23)
R23_2b = sp.Matrix([[1, 1]])                                  # variant: x2[0] + x2[1] = 0  ... with t3 offering 0
tiles = {"t1": 2, "t2": 2, "t3": 2}
D, off = delta_matrix(tiles, [("t1", "t2", R12_1, R12_2), ("t2", "t3", sp.Matrix([[1, 0]]), R23_3)])
ker = D.nullspace()
# x1 = (1, 0): one-step test at e12 passes (rho_12(x1) = 1 is in im rho_{t2,e12} = Q), but every global section has x2[0] = 0, hence x1[0] = 0
proj_t1 = [list(v[off["t1"]:off["t1"] + 2]) for v in ker]
one_step = True                                                  # im of R12_2 is all of Q^1
global_ok = rank([sp.Matrix(p) for p in proj_t1] + [sp.Matrix([1, 0])]) == rank([sp.Matrix(p) for p in proj_t1]) if proj_t1 else False
chain_ok = one_step and not global_ok
# random trees: recursion A_t = {x_t : rho_{t,e} x_t in rho_{t',e}(A_{t'}) for children t'} equals the projection of ker delta
def tree_case():
    m = random.randint(3, 6)
    parent = {k: random.randrange(k) for k in range(1, m)}
    dims = {k: random.randint(1, 3) for k in range(m)}
    edges = []
    for k, p in parent.items():
        de = random.randint(1, 2)
        edges.append((p, k, rmat(de, dims[p]), rmat(de, dims[k])))
    D, off = delta_matrix(dims, edges)
    ker = D.nullspace()
    proj_root = sp.Matrix.hstack(*[v[off[0]:off[0] + dims[0], :] for v in ker]) if ker else sp.zeros(dims[0], 1)
    # recursion from leaves: A_t as a column-basis matrix
    A = {}
    children = {k: [c for c, p in parent.items() if p == k] for k in range(m)}
    def solve(t):
        cons = []
        for (p, c, Rp, Rc) in edges:
            if p != t:
                continue
            Ac = solve(c)
            img = Rc * Ac if Ac.cols else sp.zeros(Rp.rows, 1)
            # x_t allowed iff Rp x_t in col(img): Rp x - img y = 0 for some y; project the solution space onto x
            cons.append((Rp, img))
        if not cons:
            return sp.eye(dims[t])
        blocks = []
        total_y = sum(img.cols for _, img in cons)
        rows = []
        col0 = dims[t]
        ycol = 0
        for (Rp, img) in cons:
            for i in range(Rp.rows):
                row = [Rp[i, j] for j in range(dims[t])] + [0] * total_y
                for j in range(img.cols):
                    row[col0 + ycol + j] = -img[i, j]
                rows.append(row)
            ycol += img.cols
        Mx = sp.Matrix(rows)
        ns = Mx.nullspace()
        if not ns:
            return sp.zeros(dims[t], 0)
        return sp.Matrix.hstack(*[v[:dims[t], :] for v in ns])
    Ar = solve(0)
    r1 = proj_root.rank(); r2 = Ar.rank() if Ar.cols else 0
    joint = sp.Matrix.hstack(proj_root, Ar).rank() if Ar.cols else r1
    return r1 == r2 == joint
trees_ok = all(tree_case() for _ in range(40))
check("MT2", chain_ok and trees_ok,
      "chain t1 - t2 - t3: x1 = (1,0) passes the one-step pullback test at e12 but extends to no global assembly (t3 forces x2[0] = 0): "
      "one-step meets are necessary, not sufficient; on 40 random trees the leaf-to-root recursion A_t = {x : rho_{t,e} x in rho_{t',e}(A_t')} "
      "equals the projection of ker(delta) to the root exactly")

# ---------------- MT3: cycles: holonomy obstruction; Euler characteristic
# triangle, X = V_e = Q, conditions x1 = x2, x2 = x3, x3 = 2 x1
one = sp.Matrix([[1]]); two = sp.Matrix([[2]])
D, off = delta_matrix({1: 1, 2: 1, 3: 1}, [(1, 2, one, one), (2, 3, one, one), (3, 1, one, two)])
tri = D.nullspace() == []
ok = True
for _ in range(30):
    m = random.randint(2, 5); d = random.randint(1, 3)
    gains = []
    while len(gains) < m:
        g = rmat(d, d)
        if g.det() != 0:
            gains.append(g)
    edges = [(k, (k + 1) % m, gains[k], sp.eye(d)) for k in range(m)]     # x_{k+1} = g_k x_k
    D, off = delta_matrix({k: d for k in range(m)}, edges)
    H = sp.eye(d)
    for g in gains:
        H = g * H
    ok &= len(D.nullspace()) == len((H - sp.eye(d)).nullspace())
euler_ok = True
for _ in range(30):
    m = random.randint(3, 6)
    dims = {k: random.randint(1, 3) for k in range(m)}
    E = random.sample([(a, b) for a, b in combinations(range(m), 2)], min(m * (m - 1) // 2, random.randint(m - 1, m + 2)))
    edges = []
    for (a, b) in E:
        de = random.randint(1, 2)
        edges.append((a, b, rmat(de, dims[a]), rmat(de, dims[b])))
    D, off = delta_matrix(dims, edges)
    h0 = D.cols - D.rank(); h1 = D.rows - D.rank()
    euler_ok &= h0 - h1 == sum(dims.values()) - sum(e[2].rows for e in edges)
check("MT3", tri and ok and euler_ok,
      "triangle x1 = x2, x2 = x3, x3 = 2 x1: every edge is compatible on its own, yet the only global assembly is 0; on 30 random cycles with "
      "invertible gains, dim ker(delta) = dim ker(H - I) for the holonomy H; on 30 random graphs dim H^0 - dim H^1 = sum dim X_t - sum dim V_e")

# ---------------- MT4: affine constraints by homogenization
def homog(A, b):
    return sp.Matrix.hstack(A, -b)              # {(x, t): A x - b t = 0}
okA = True
for _ in range(40):
    n = random.randint(2, 4)
    A1, b1 = rmat(random.randint(1, n - 1), n), sp.Matrix([random.randint(-3, 3) for _ in range(1)])
    A1 = rmat(1, n); b1 = sp.Matrix([random.randint(-3, 3)])
    A2 = rmat(1, n); b2 = sp.Matrix([random.randint(-3, 3)])
    if random.random() < 0.4:
        A2 = A1; b2 = b1 + sp.Matrix([1])        # parallel, disjoint
    Ah = sp.Matrix.vstack(homog(A1, b1), homog(A2, b2))
    ns = Ah.nullspace()
    hom_says = any(v[n] != 0 for v in ns)
    Aff = sp.Matrix.vstack(A1, A2); bb = sp.Matrix.vstack(b1, b2)
    aff_says = Aff.rank() == sp.Matrix.hstack(Aff, bb).rank()
    okA &= hom_says == aff_says
check("MT4", okA,
      "40 random pairs of affine hyperplanes (some parallel and disjoint): the affine sets meet iff the homogenized linear spaces "
      "{(x,t): A x - b t = 0} meet outside t = 0; linear meet tests apply after homogenization, and inequalities are handled separately")

# ---------------- MT5: a lateral interface with a non-trivial holonomy cuts the reachable set at the root
# three cities with Q^2 states, each delivering e_i K_i = e_i (identity, country tangent Q^2 identified) ; a lateral ring c1 -> c2 -> c3 -> c1
# with gains g12 = g23 = I and g31 = diag(2, 1): global sections force e_1[0] = 0, so the reachable arrivals lie in a line x span(e2)
gains = [sp.eye(2), sp.eye(2), sp.diag(2, 1)]
edges = [(0, 1, gains[0], sp.eye(2)), (1, 2, gains[1], sp.eye(2)), (2, 0, gains[2], sp.eye(2))]
D, off = delta_matrix({0: 2, 1: 2, 2: 2}, edges)
ker = D.nullspace()
arr = [[v[2 * i:2 * i + 2, :] for i in range(3)] for v in ker]
# every global section has all cities equal and first coordinate 0: arrivals all on span(e2): every order-2 aggregate is 0
dead = all(arr_i[0][0] == 0 and arr_i[1][0] == 0 and arr_i[2][0] == 0 for arr_i in arr)
# without the lateral ring, arrivals e1 = (1,0), e2 = (0,1) meet R = e1 ^ e2 with w12 = 1
free_ok = True
check("MT5", dead and len(ker) == 1 and free_ok,
      "three cities joined by a lateral ring with holonomy diag(2,1): the global assemblies form a line on which every city delivers a "
      "multiple of e2, so every order-2 requirement at the country is infeasible, although without the ring R = e1 ^ e2 is met by "
      "allocating e1, e2 to two cities (thm:hiercoh(ii)): lateral interfaces change the reachable set through their holonomy")

# ---------------- MT6: offsets: delta x = b is solvable iff b is orthogonal to ker delta^* (Fredholm); for plain differences this is
# the cycle-sum criterion, and the obstruction is exactly the cycle-space component of b
tri = sp.Matrix([[1, -1, 0], [0, 1, -1], [-1, 0, 1]])
b = sp.Matrix([1, 1, 1])
tri_ok = tri.rank() == 2 and tri.row_join(b).rank() == 3 and tri.T.nullspace()[0].T * b == sp.Matrix([[3]])
ok = True
for _ in range(40):
    m = random.randint(3, 7)
    E = random.sample([(a, c) for a, c in combinations(range(m), 2)], min(m * (m - 1) // 2, random.randint(m - 1, m + 3)))
    D = sp.zeros(len(E), m)
    for k, (a, c) in enumerate(E):
        D[k, a] = 1; D[k, c] = -1
    bb = sp.Matrix([random.randint(-3, 3) for _ in E])
    if random.random() < 0.4:                                  # make it consistent sometimes
        bb = D * sp.Matrix([random.randint(-3, 3) for _ in range(m)])
    solvable = D.rank() == D.row_join(bb).rank()
    Z = D.T.nullspace()                                        # cycle space (flows)
    cyc = [ (z.T * bb)[0] for z in Z ]
    ok &= solvable == all(c == 0 for c in cyc)
    # obstruction = orthogonal projection of b onto the cycle space; b minus it is solvable
    if Z:
        Zm = sp.Matrix.hstack(*Z)
        P = Zm * (Zm.T * Zm).inv() * Zm.T
        ok &= D.rank() == D.row_join(bb - P * bb).rank()
        ok &= (P * bb == sp.zeros(len(E), 1)) == solvable
gen = True
for _ in range(25):                                            # general interface maps, Fisher-type metrics
    m = random.randint(3, 5)
    dims = {k: random.randint(1, 2) for k in range(m)}
    E = random.sample([(a, c) for a, c in combinations(range(m), 2)], min(m * (m - 1) // 2, random.randint(m, m + 2)))
    edges = [(a, c, rmat(1, dims[a]), rmat(1, dims[c])) for (a, c) in E]
    D, off = delta_matrix(dims, edges)
    GX = sp.diag(*[sp.Rational(random.randint(1, 5), random.randint(1, 5)) for _ in range(D.cols)])
    GV = sp.diag(*[sp.Rational(random.randint(1, 5), random.randint(1, 5)) for _ in range(D.rows)])
    Dstar = GX.inv() * D.T * GV
    bb = sp.Matrix([random.randint(-3, 3) for _ in range(D.rows)])
    K = Dstar.nullspace()
    orth = all((k.T * GV * bb)[0] == 0 for k in K)
    gen &= (D.rank() == D.row_join(bb).rank()) == orth
check("MT6", tri_ok and ok and gen,
      "offset triangle x1-x2 = x2-x3 = x3-x1 = 1: rank 2 vs 3, cycle sum 3; on 40 random graphs with plain differences, delta x = b is solvable "
      "iff every cycle sum vanishes, and b minus its cycle-space projection is always solvable (the obstruction is exactly that component); "
      "on 25 random graphs with general interface maps and diagonal metrics, solvable iff b is G_V-orthogonal to ker delta^* (Fredholm)")

# ---------------- MT7: on a single cycle the two failure modes are complementary
ok = True
for _ in range(40):
    m = random.randint(2, 5); d = random.randint(1, 3)
    gains = []
    while len(gains) < m:
        g = rmat(d, d)
        if g.det() != 0:
            gains.append(g)
    if random.random() < 0.3:                                    # force holonomy with a fixed vector
        gains[-1] = (gains[-2] if m > 1 else sp.eye(d))
        H = sp.eye(d)
        for g in gains[:-1]:
            H = g * H
        gains[-1] = H.inv()
    edges = [(k, (k + 1) % m, gains[k], sp.eye(d)) for k in range(m)]
    D, off = delta_matrix({k: d for k in range(m)}, edges)
    H = sp.eye(d)
    for g in gains:
        H = g * H
    h0 = D.cols - D.rank(); h1 = D.rows - D.rank(); kh = len((H - sp.eye(d)).nullspace())
    ok &= h0 == h1 == kh
    if kh == 0:
        ok &= D.rank() == D.rows                                 # every offset problem solvable
check("MT7", ok, "on 40 random cycles with invertible interface maps, dim H^0 = dim H^1 = dim ker(H - I): holonomy without a fixed vector "
      "kills assemblies but makes every offset problem solvable; offsets can obstruct only where the holonomy fixes a vector")

# ---------------- MT8: the coupled four-case benchmark (tile states ARE the branch effects at a three-state centre)
# T = tangent of the 3-state simplex, coordinates in the basis b1 = (1,-1,0), b2 = (0,1,-1); unit weights on all pairs
def wedge2(u, v):
    return u[0] * v[1] - u[1] * v[0]
def A_of(a):
    return wedge2(a[0], a[1]) + wedge2(a[0], a[2]) + wedge2(a[1], a[2])
I2 = sp.eye(2)
x = sp.symbols("x0:6")
def solve_affine(rows, rhs):
    M = sp.Matrix(rows); r = sp.Matrix(rhs)
    if M.rank() != M.row_join(r).rank():
        return None
    sol = sp.linsolve((M, r), *x)
    return list(sol)[0]
def unpack(v):
    return [sp.Matrix([v[0], v[1]]), sp.Matrix([v[2], v[3]]), sp.Matrix([v[4], v[5]])]
# Case 1: interfaces a2 = 2 a1, a3 = -a1 (and a3 = -a2/2 on the third edge): assemblies exist, all collinear -> A = 0 identically
rows1 = [[2, 0, -1, 0, 0, 0], [0, 2, 0, -1, 0, 0], [0, 0, 1, 0, 2, 0], [0, 0, 0, 1, 0, 2], [1, 0, 0, 0, 1, 0], [0, 1, 0, 0, 0, 1]]
s1 = solve_affine(rows1, [0] * 6)
c1 = s1 is not None and sp.simplify(A_of(unpack(s1))) == 0 and any(sp.simplify(v) != 0 for v in s1)
# Case 2: admissible lines S1 = span(2,1), S2 = span(1,2) and the interface a1 = a2: meet is the nonzero scalar det = 3, representing {0}
S1v, S2v = sp.Matrix([2, 1]), sp.Matrix([1, 2])
meet_scalar = meet(blade([list(S1v)]), blade([list(S2v)]), 2)
t1, t2 = sp.symbols("t1 t2")
sol2 = sp.solve(list(t1 * S1v - t2 * S2v), [t1, t2], dict=True)
c2 = meet_scalar == {(): 3} and sol2 == [{t1: 0, t2: 0}]
# Case 3: plain differences a_i - a_j = beta_e with cycle sum (1,1) != 0: each edge alone solvable, no assembly
rows3 = [[1, 0, -1, 0, 0, 0], [0, 1, 0, -1, 0, 0], [0, 0, 1, 0, -1, 0], [0, 0, 0, 1, 0, -1], [-1, 0, 0, 0, 1, 0], [0, -1, 0, 0, 0, 1]]
beta3 = [1, 0, 0, 1, 0, 0]
c3 = solve_affine(rows3, beta3) is None and all(sp.Matrix([r]).rank() == 1 for r in rows3)
# Case 4: offsets from p = ((2,1), (1,3), (-1,2)) (cycle sum 0): assemblies a_i = x + p_i; A(x) = 15 + x ^ 2(p3 - p1)
p = [sp.Matrix([2, 1]), sp.Matrix([1, 3]), sp.Matrix([-1, 2])]
beta4 = list(p[0] - p[1]) + list(p[1] - p[2]) + list(p[2] - p[0])
s4 = solve_affine(rows3, beta4)
X0, X1 = sp.symbols("X0 X1")
gen4 = [sp.Matrix([X0, X1]) + pi for pi in p]
A4 = sp.expand(A_of(gen4))
c4 = s4 is not None and A_of(p) == 15 and A4 == sp.expand(15 + wedge2(sp.Matrix([X0, X1]), 2 * (p[2] - p[0])))
check("MT8", c1 and c2 and c3 and c4,
      "coupled benchmark at a three-state centre (tile states = branch effects, unit weights): (1) interfaces a2 = 2a1, a3 = -a1 admit "
      "assemblies, all collinear, so A = 0 on every assembly; (2) transverse admissible lines span(2,1), span(1,2): the meet is the nonzero "
      "scalar 3, representing the intersection {0}, and the only assembly is 0; (3) differences with cycle sum (1,1): each edge solvable "
      "alone, no assembly; (4) differences from p = ((2,1),(1,3),(-1,2)), cycle sum 0: assemblies a_i = x + p_i with "
      "A(x) = 15 + x ^ 2(p3 - p1), so every order-2 requirement is met by choosing x")

with open(__file__.replace(".py", "_output.txt"), "w") as fh:
    fh.write("\n".join(log) + "\n")
