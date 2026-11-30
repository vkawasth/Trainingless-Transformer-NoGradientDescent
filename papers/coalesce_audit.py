"""Coalescence audit P5/P6 for the 2x3 mirror (exact; theorem audit, nothing registered). Added 2026-11-26.
W = sum_k a_k y^{m_k}, a_k = exp(-L f_i g_j) for the cell (i, j) = CELL[k] (mirror83), exponents V (mirror83 / alg23).
QC1 (exact). All six coefficients are equal iff the margins are uniform, f = (1/2, 1/2), g = (1/3, 1/3, 1/3), for every L > 0; more
    generally the coefficient vector is torus-equivalent to a constant one iff f_i g_j = c + h_ij with h orthogonal to the torus
    characters, and this forces uniform margins. (Checked by solving the linear conditions exactly.)
QC2 (exact). At a = (1, ..., 1) the critical values are 6 (x1), -2 (x3), -3 (x2), the six critical points are pairwise distinct and
    nondegenerate (Hessian != 0): a semisimple coalescence point of type (1, 3, 2), i.e. a point of the Maxwell stratum, not a caustic.
QC3 (exact). Cotti-Dubrovin-Guzzetti: at a semisimple coalescence point the Stokes matrix has S_ij = S_ji = 0 inside each cluster,
    so the corresponding exceptional collection is a block collection whose blocks follow the clusters in an admissible order; the values
    -3 < -2 < 6 are collinear, so the block sizes are (2, 3, 1) or (1, 3, 2). Checked: some
    collection in the braid-group orbit of our collection (check_euler49 CHI, mutations with signs) has Gram matrix with zero
    entries inside consecutive blocks of sizes (2, 3, 1) or (1, 3, 2); first such word and Gram printed.
QC4 (exact, P6). The two triangles of Study 92, {a0, a1, a2} and {a3, a4, a5}, are the cells of row 0 and row 1 of the table:
    their exponents are the two inscribed triangles of the hexagon (each sums to 0).
QC5 (exact, P3). For every positive coefficient vector each of the four sign orthants of (R*)^2 holds a real critical point (degree
    of grad W at infinity, computed from the hexagon), so at least 4 of the 6 critical points are real."""
import os, itertools, collections
import sympy as sp
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = open(os.path.join(HERE, "coalesce_audit_output.txt"), "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); OUT.write(s + "\n")
CELL = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
V = [(1, 1), (-1, 0), (0, -1), (-1, -1), (1, 0), (0, 1)]
ok = {}
# QC1: f_i g_j = c + <m_k, w>  (torus rescaling x -> e^{w1} x, y -> e^{w2} y shifts log a_k by <m_k, w>)
f1, g1, g2, c, w1, w2 = sp.symbols("f1 g1 g2 c w1 w2"); f = [f1, 1 - f1]; g = [g1, g2, 1 - g1 - g2]
eqs = [f[i] * g[j] - c - (V[k][0] * w1 + V[k][1] * w2) for k, (i, j) in enumerate(CELL)]
sol = sp.solve(eqs, [f1, g1, g2, c, w1, w2], dict=True)
say("QC1 solutions of f_i g_j = c + <m_k, w>:", sol)
ok["QC1"] = sol == [{f1: sp.Rational(1, 2), g1: sp.Rational(1, 3), g2: sp.Rational(1, 3), c: sp.Rational(1, 6), w1: 0, w2: 0}]
say(("PASS" if ok["QC1"] else "FAIL"), "QC1: coefficients torus-equivalent to constant  <=>  uniform margins (1/2,1/2 | 1/3,1/3,1/3)")
# QC2: critical points at a = 1
x, y = sp.symbols("x y"); W = sum(x ** m[0] * y ** m[1] for m in V)
E1 = sp.numer(sp.together(x * sp.diff(W, x))); E2 = sp.numer(sp.together(y * sp.diff(W, y)))
pts = [s for s in sp.solve([E1, E2], [x, y], dict=True) if s[x] != 0 and s[y] != 0]
H = sp.Matrix([[sp.diff(W, a, b) for b in (x, y)] for a in (x, y)]).det()
vals = [sp.nsimplify(sp.simplify(W.subs(s))) for s in pts]; hs = [sp.simplify(H.subs(s)) for s in pts]
distinct = len({(sp.nsimplify(s[x]), sp.nsimplify(s[y])) for s in pts}) == 6
say("QC2 critical points (x, y, value, Hessian):"); [say("   ", sp.nsimplify(s[x]), sp.nsimplify(s[y]), v, h) for s, v, h in zip(pts, vals, hs)]
mult = collections.Counter(vals); say("    value multiplicities:", dict(mult))
ok["QC2"] = len(pts) == 6 and distinct and all(h != 0 for h in hs) and sorted(mult.values()) == [1, 2, 3]
say(("PASS" if ok["QC2"] else "FAIL"), "QC2: uniform margins = semisimple coalescence point of type (1,3,2): values 6, -2 (x3), -3 (x2)")
# QC3: block collection in the braid orbit
src = open(os.path.join(HERE, "check_euler49.py")).read().split("# ---------------------------------------------------------------- lattice tools")[0]
src = src.replace('OUT = open(os.path.join(HERE, "check_euler49_output.txt"), "a")', "OUT = None")
gg = {"__file__": os.path.join(HERE, "check_euler49.py")}; exec(src, gg)
chi = sp.Matrix(gg["CHI"]); say("chi (our collection", gg["NAMES"], "):", chi.tolist())
def gram(B): return B * chi * B.T
def mutate(B, i):
    G = gram(B); B = B.copy(); ri, rj = B.row(i), B.row(i + 1)
    B[i, :] = rj - G[i, i + 1] * ri; B[i + 1, :] = ri; return B
def key(B): return tuple(abs(v) for v in gram(B))
def blocks_ok(G, sizes):
    s = 0
    for b in sizes:
        for p in range(s, s + b):
            for q in range(p + 1, s + b):
                if G[p, q] != 0: return False
        s += b
    return True
B0 = sp.eye(6); seen = {key(B0): (B0, [])}; frontier = [(B0, [])]; found = None
PATTERNS = [(2, 3, 1), (1, 3, 2)]   # the values -3 < -2 < 6 are collinear: an admissible order lists the clusters monotonically
for depth in range(12):
    for B, w in frontier:
        G = gram(B)
        for P in PATTERNS:
            if blocks_ok(G, P): found = (w, P, G); break
        if found: break
    if found: break
    nxt = []
    for B, w in frontier:
        for i in range(5):
            Bn = mutate(B, i); k = key(Bn)
            if k not in seen: seen[k] = (Bn, w + [i]); nxt.append((Bn, w + [i]))
    frontier = nxt; say(f"    depth {depth + 1}: {len(seen)} Gram matrices (up to signs)")
if found:
    w, P, G = found; say("QC3 first block collection: braid word (left mutations sigma_i, i = 0..4)", w, "block sizes", P); say("    Gram:", G.tolist())
ok["QC3"] = found is not None
say(("PASS" if ok["QC3"] else "FAIL"), "QC3: the braid orbit of our collection contains a block collection with blocks (2,3,1) or (1,3,2), the cluster order of CDG at the uniform point")
# QC4
row = {k: CELL[k][0] for k in range(6)}
tri = [[k for k in range(6) if row[k] == r] for r in (0, 1)]
sums = [tuple(sum(V[k][d] for k in t) for d in (0, 1)) for t in tri]
ok["QC4"] = tri == [[0, 1, 2], [3, 4, 5]] and sums == [(0, 0), (0, 0)]
say("QC4 row-0 cells", tri[0], "row-1 cells", tri[1], "exponent sums", sums)
say(("PASS" if ok["QC4"] else "FAIL"), "QC4: the Study 92 triangles {a0,a1,a2}, {a3,a4,a5} are the two rows of the table (two inscribed triangles of the hexagon)")

# QC5 (exact, P3): one real critical point at least in each sign orthant, for every positive coefficient vector.
# In the orthant (sx, sy) put x = sx e^s, y = sy e^t: W = sum_k eps_k a_k e^{<m_k,(s,t)>}, eps_k = sx^{m_k1} sy^{m_k2}. Far out in direction w the
# vertex m_k maximising <m_k, w> dominates and grad W ~ eps_k a_k e^{...} m_k; across an edge the gradient moves along the segment from
# eps_a m_a to eps_b m_b (positive combinations), never through 0 unless the two are antiparallel. So the degree of grad W on a large
# circle is the winding number of the cyclic sequence eps_k m_k (hexagon order), independent of the a_k > 0; nonzero degree => a zero.
cyc = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]
def wind(vs):
    tot = sp.Integer(0)
    for a, b in zip(vs, vs[1:] + vs[:1]):
        cr = a[0] * b[1] - a[1] * b[0]; dt = a[0] * b[0] + a[1] * b[1]
        if cr == 0 and dt < 0: return None
        tot += sp.atan2(cr, dt)
    return sp.nsimplify(tot / (2 * sp.pi))
degs = {}
for sx in (1, -1):
    for sy in (1, -1):
        vs = [(sx ** (m[0] % 2) * sy ** (m[1] % 2) * m[0], sx ** (m[0] % 2) * sy ** (m[1] % 2) * m[1]) for m in cyc]; degs[(sx, sy)] = wind(vs)
say("QC5 degree of grad W at infinity per orthant (sx, sy):", degs)
ok["QC5"] = all(d is not None and d != 0 for d in degs.values())
say(("PASS" if ok["QC5"] else "FAIL"), "QC5: every sign orthant holds a real critical point for all positive coefficients; so >= 4 of the 6 are real and the non-real ones form at most one conjugate pair (no non-conjugate merges on real margins)")
say("RESULT", "PASS" if all(ok.values()) else "FAIL", ok)
