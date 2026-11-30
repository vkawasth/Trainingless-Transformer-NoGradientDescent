#!/usr/bin/env python3
"""Reverse arboreal wedge: centre-to-node allocation and hierarchical coherence. Exact checks RW1-RW6 (2026-11-27).

Statements and proofs: paper, sec:reversewedge. Tangent vectors live in R^K with coordinates summing to 0;
the Fisher inner product at p is <u,v>_p = sum u_x v_x / p_x. Row-vector convention: u -> uK.
"""
from fractions import Fraction as Fr
from itertools import combinations
import random
import sympy as sp

random.seed(271127)
log = []
def check(name, ok, msg):
    log.append(("PASS " if ok else "FAIL ") + name + ": " + msg)
    print(log[-1])
    return ok

# ---------- exterior algebra on R^K (dict: sorted index tuple -> coeff)
def wedge(A, B):
    out = {}
    for I, a in A.items():
        for J, b in B.items():
            if set(I) & set(J):
                continue
            K = list(I + J)
            sign = 1
            for x in range(len(K)):
                for y in range(len(K) - 1 - x):
                    if K[y] > K[y + 1]:
                        K[y], K[y + 1] = K[y + 1], K[y]; sign = -sign
            key = tuple(K)
            out[key] = out.get(key, 0) + sign * a * b
    return {k: v for k, v in out.items() if v != 0}
def vec(v):
    return {(i,): c for i, c in enumerate(v) if c != 0}
def add(*As):
    out = {}
    for A in As:
        for k, v in A.items():
            out[k] = out.get(k, 0) + v
    return {k: v for k, v in out.items() if v != 0}
def scale(c, A):
    return {k: c * v for k, v in A.items() if c * v != 0}
def agg2(a, w):
    """A = sum_{i<j} w_ij a_i ^ a_j"""
    return add(*[scale(w[(i, j)], wedge(vec(a[i]), vec(a[j]))) for i, j in combinations(range(len(a)), 2)])
def ip(u, v, p):
    return sum(x * y / q for x, y, q in zip(u, v, p))
def ip2(A, B, p):
    """induced inner product on bivectors: <e_a^e_b, e_c^e_d> = g_ac g_bd - g_ad g_bc, g = diag(1/p)"""
    g = lambda a, b: (1 / p[a]) if a == b else 0
    return sum(x * y * (g(I[0], J[0]) * g(I[1], J[1]) - g(I[0], J[1]) * g(I[1], J[0]))
               for I, x in A.items() for J, y in B.items())
def interior(c, A, p):
    """iota_{c^flat}(A) for a bivector A: sum A_ab (<c,e_a> e_b - <c,e_b> e_a)"""
    K = len(p)
    out = [0] * K
    for (a, b), x in A.items():
        ca, cb = c[a] / p[a], c[b] / p[b]
        out[b] += x * ca
        out[a] -= x * cb
    return out
def contexts(a, w):
    s = len(a); K = len(a[0])
    cs = []
    for i in range(s):
        c = [0] * K
        for j in range(s):
            if j > i:
                c = [x + w[(i, j)] * y for x, y in zip(c, a[j])]
            elif j < i:
                c = [x - w[(j, i)] * y for x, y in zip(c, a[j])]
        cs.append(c)
    return cs
def proportional(B, A):
    keys = set(A) | set(B)
    if not A:
        return None
    k0 = next(iter(A))
    lam = Fr(B.get(k0, 0)) / A[k0]
    return lam if all(B.get(k, 0) == lam * A.get(k, 0) for k in keys) else None
def rtan(K):
    v = [Fr(random.randint(-4, 4)) for _ in range(K - 1)]
    return v + [-sum(v)]
def rprob(K):
    x = [Fr(random.randint(1, 6)) for _ in range(K)]
    s = sum(x)
    return [y / s for y in x]

# ---------------- RW1: aggregation is not injective; zero aggregate silence is not collinearity
b1, b2 = [Fr(1), Fr(-1), Fr(0)], [Fr(0), Fr(1), Fr(-1)]
w1 = {(0, 1): 1, (0, 2): 1, (1, 2): 1}
a3 = [2 * x + y for x, y in zip(b1, b2)]
silent = agg2([b1, b2, a3], w1) == {}
noncol = all(wedge(vec(u), vec(v)) != {} for u, v in combinations([b1, b2, a3], 2))
ok = True
for _ in range(20):  # rank < k gives zero: all in a line (k=2), all in a plane (k=3) in dim 3
    x = rtan(4); y = rtan(4)
    line = [(lambda m: [m * t for t in x])(random.randint(-3, 3)) for _ in range(4)]
    ws = {(i, j): Fr(random.randint(1, 5)) for i, j in combinations(range(4), 2)}
    ok &= agg2(line, ws) == {}
    plane = [(lambda m, n: [m * s + n * t for s, t in zip(x, y)])(random.randint(-3, 3), random.randint(-3, 3)) for _ in range(4)]
    vol = add(*[scale(Fr(random.randint(1, 5)), wedge(wedge(vec(plane[i]), vec(plane[j])), vec(plane[k])))
                for i, j, k in combinations(range(4), 3)])
    ok &= vol == {}
check("RW1", silent and noncol and ok,
      "a1 = b1, a2 = b2, a3 = 2b1 + b2 (no two collinear) give A^(2) = 0 with unit weights; every configuration of rank < k "
      "has zero k-th aggregate (20 random cases, k = 2, 3): the aggregate map is not injective, and silence is not collinearity")

# ---------------- RW2: the note's example, exactly; round trip 81 A
pu = [Fr(1, 3)] * 3
A = agg2([b1, b2, [x + y for x, y in zip(b1, b2)]], w1)
a = [b1, b2, [x + y for x, y in zip(b1, b2)]]
cs = contexts(a, w1)
ah = [interior(c, A, pu) for c in cs]
exp = [[-9 * x for x in b1], [-6 * x - 3 * y for x, y in zip(b1, b2)], [3 * x - 3 * y for x, y in zip(b1, b2)]]
gram = (ip(b1, b1, pu), ip(b2, b2, pu), ip(b1, b2, pu))
rt = agg2(ah, w1)
kappa = ip2(agg2(cs, w1), A, pu)
check("RW2", A == wedge(vec(b1), vec(b2)) and gram == (6, 6, -3) and ah == exp and proportional(rt, A) == 81 and kappa == 81
      and all(ip(h, c, pu) == 0 for h, c in zip(ah, cs)),
      "uniform three-state centre: Fisher Gram (6, 6, -3); A = b1^b2; contexts b1+2b2, b2, -b1-b2; allocations -9b1, -6b1-3b2, 3b1-3b2, "
      "each Fisher-orthogonal to its context; re-aggregation gives 81 A, and 81 = <alpha_w(c), A>")

# ---------------- RW3: round-trip identity for decomposable A; sign of kappa
ok = True; signs = {"+": 0, "0": 0, "-": 0}; neg_example = None
for trial in range(400):
    K = random.choice([3, 4])          # dim T = 2 or 3: every bivector is decomposable
    s = random.choice([3, 4])
    p = rprob(K)
    a = [rtan(K) for _ in range(s)]
    w = {(i, j): Fr(random.randint(-3, 5)) for i, j in combinations(range(s), 2)}
    A = agg2(a, w)
    if A == {}:
        continue
    ok &= wedge(A, A) == {}                                   # decomposable
    cs = contexts(a, w)
    ah = [interior(c, A, p) for c in cs]
    kap = ip2(agg2(cs, w), A, p)
    lam = proportional(agg2(ah, w), A) if agg2(ah, w) else 0
    ok &= lam == kap
    signs["+" if kap > 0 else "-" if kap < 0 else "0"] += 1
    if kap < 0 and neg_example is None and K == 3 and all(x > 0 for x in w.values()):
        neg_example = (p, a, w, kap)
check("RW3", ok and signs["-"] > 0,
      f"for dim T <= 3 every aggregate is decomposable and the contraction rule returns exactly <alpha_w(c), A> A (400 random exact cases); "
      f"kappa signs {signs}: kappa < 0 occurs (also with positive weights: {'yes' if neg_example else 'no'}), so no rescaling of the rule is coherent there")

# ---------------- RW4: dimension >= 4: the direction can fail
found = None
for trial in range(200):
    K = 5
    p = rprob(K)
    a = [rtan(K) for _ in range(4)]
    w = {(i, j): Fr(1) for i, j in combinations(range(4), 2)}
    A = agg2(a, w)
    if wedge(A, A) == {}:
        continue
    ah = [interior(c, A, p) for c in contexts(a, w)]
    R = agg2(ah, w)
    if proportional(R, A) is None:
        found = (p, a)
        break
check("RW4", found is not None,
      "five-state centre (dim T = 4), four branches, unit weights: an indecomposable aggregate (A^A != 0) whose round trip is not "
      f"proportional to A (found after {trial + 1} exact trials): direction coherence fails only above dimension 3")

# ---------------- RW5: Bayes reversal is the Fisher adjoint; naive back-transport is a contraction, not coherent
def rkernel(m, n):
    return [rprob(n) for _ in range(m)]
def vK(u, K):
    return [sum(u[y] * K[y][x] for y in range(len(u))) for x in range(len(K[0]))]
def bayes(K, pv, pc):
    return [[pv[y] * K[y][x] / pc[x] for y in range(len(pv))] for x in range(len(pc))]
ok = True
for _ in range(30):
    m, n, r = random.choice([2, 3, 4]), random.choice([2, 3, 4]), random.choice([2, 3])
    pv = rprob(m); K1 = rkernel(m, n); pc = vK(pv, K1)
    Ks = bayes(K1, pv, pc)
    ok &= all(sum(row) == 1 for row in Ks) and vK(pc, Ks) == pv
    u, w = rtan(m), rtan(n)
    ok &= ip(vK(u, K1), w, pc) == ip(u, vK(w, Ks), pv)
    K2 = rkernel(n, r); pr = vK(pc, K2)
    K12 = [vK(row, K2) for row in K1]
    lhs = bayes(K12, pv, pr)
    rhs = [vK(row, Ks) for row in bayes(K2, pc, pr)]
    ok &= lhs == rhs
    # Fisher-musical form: K* = sharp_v o K^T o flat_c, i.e. (wK*)_y = p_v(y) * sum_x K_yx w_x / p_c(x)
    ok &= vK(w, Ks) == [pv[y] * sum(K1[y][x] * w[x] / pc[x] for x in range(n)) for y in range(m)]
# contraction and incoherence of naive back-transport; minimal-norm right inverse is coherent
pv = [Fr(1, 4), Fr(1, 4), Fr(1, 2)]; K1 = [[Fr(1, 2), Fr(1, 2), 0], [Fr(1, 4), Fr(1, 2), Fr(1, 4)], [0, Fr(1, 3), Fr(2, 3)]]
pc = vK(pv, K1); Ks = bayes(K1, pv, pc)
B = sp.Matrix([[1, 0, -1], [0, 1, -1]]).T          # tangent basis columns e1-e3, e2-e3
def tmat(M, P_from, P_to):  # matrix of u -> uM on tangent coordinates
    cols = []
    for j in range(2):
        u = [B[i, j] for i in range(3)]
        img = vK(u, M)
        cols.append([img[0], img[1]])           # coordinates in the basis (last coordinate determined)
    return sp.Matrix(cols).T
Lm, Lsm = tmat(K1, pv, pc), tmat(Ks, pc, pv)
LLs = Lm * Lsm                                    # w -> w K* K on T_c
ev = [complex(e) for e in LLs.eigenvals(multiple=True)]
contract = all(abs(e.imag) < 1e-12 and -1e-12 <= e.real <= 1 + 1e-12 for e in ev)
w = [Fr(1), Fr(-1), Fr(0)]
naive = vK(vK(w, Ks), K1)
# minimal Fisher-norm u with uK = w, sum u = 0:  u = D_v C^T (C D_v C^T)^+ d
C = sp.Matrix([[K1[y][x] for y in range(3)] for x in range(3)] + [[1, 1, 1]])
d = sp.Matrix([*w, 0])
Dv = sp.diag(*pv)
umin = Dv * C.T * (C * Dv * C.T).pinv() * d
coherent = [sp.nsimplify(x) for x in list(umin.T * sp.Matrix(K1))] == [sp.Integer(x) for x in w]
check("RW5", ok and contract and naive != w and coherent,
      "on 30 random kernels: K* = D_c^{-1} K^T D_v is stochastic, p_c K* = p_v, <uK, w>_c = <u, wK*>_v, (K1K2)* = K2* K1*, and K* is K^T "
      f"conjugated by the Fisher musical maps; w -> wK*K has eigenvalues {[round(e.real, 4) for e in ev]} in [0,1] (a contraction): "
      f"naive back-transport of w = (1,-1,0) returns {[str(x) for x in naive]} != w, while the minimal-norm right inverse returns w exactly")

# ---------------- RW6: a three-layer hierarchy (roads -> cities -> country), coherent and incoherent allocations
def S(x):
    return sp.Rational(x.numerator, x.denominator) if isinstance(x, Fr) else sp.sympify(x)
def sK(K):
    return sp.Matrix([[S(x) for x in r] for r in K])
def sp_rprob(n):
    return [S(x) for x in rprob(n)]
def min_norm(Kmat, pv, target):
    """minimal Fisher-norm tangent u at pv with u Kmat = target"""
    m = Kmat.rows
    C = Kmat.T.col_join(sp.ones(1, m))
    d = sp.Matrix(list(target) + [0])
    Dv = sp.diag(*pv)
    u = Dv * C.T * (C * Dv * C.T).pinv() * d
    return u.T
def swedge2(vs, w, n):
    """bivector coefficients (a<b) of sum w_ij v_i ^ v_j"""
    out = {}
    for (i, j) in combinations(range(len(vs)), 2):
        for a_ in range(n):
            for b_ in range(a_ + 1, n):
                out[(a_, b_)] = out.get((a_, b_), 0) + w[(i, j)] * (vs[i][a_] * vs[j][b_] - vs[i][b_] * vs[j][a_])
    return {k: sp.simplify(v) for k, v in out.items()}
nC = 4   # country: 4 states (dim T = 3)
pcountry = None
cities = []
for i in range(3):
    pcity = sp_rprob(4)
    Kc = sK(rkernel(4, nC))
    roads = []
    for r in range(2):
        proad = sp_rprob(3)
        Kr = sK(rkernel(3, 4))
        roads.append((proad, Kr))
    cities.append((pcity, Kc, roads))
pcountry = (sp.Matrix([cities[0][0]]) * cities[0][1])    # not used for metric below: each city has its own law; use city 0's image
pcountry = [x for x in pcountry]
# current city effects at the country, and the requirement: the rule needs contexts from current effects
cur = [sp.Matrix([[S(x) for x in rtan(4)]]) * Kc_ for (_, Kc_, _) in cities]
cur = [list(v) for v in cur]
wC = {(0, 1): 1, (0, 2): 2, (1, 2): 1}
A = swedge2(cur, wC, nC)
Adict = {k: v for k, v in A.items() if v != 0}
cs = []
for i in range(3):
    c = [0] * nC
    for j in range(3):
        if j > i:
            c = [x + wC[(i, j)] * y for x, y in zip(c, cur[j])]
        elif j < i:
            c = [x - wC[(j, i)] * y for x, y in zip(c, cur[j])]
    cs.append(c)
ah = [interior(c, Adict, pcountry) for c in cs]
rt = swedge2(ah, wC, nC)
lam = None
for k, v in A.items():
    if v != 0:
        lam = sp.simplify(rt[k] / v); break
proportional_ok = all(sp.simplify(rt[k] - lam * A[k]) == 0 for k in A)
if lam > 0:
    ah = [[x / sp.sqrt(lam) for x in h] for h in ah]       # normalized rule: coherent at the root
    # downward: city tangent change (minimal norm), then road allocation (order 1, minimal norm through the road kernels)
    up_city = []
    up_naive = []
    for (pcity, Kc_, roads), target in zip(cities, ah):
        ucity = min_norm(Kc_, pcity, target)                 # city effect needed, in T_city
        # roads: find u_r (tangent at road sources) with sum_r u_r K_r = ucity, minimal total Fisher norm
        M = sp.Matrix.hstack(*[Kr.T for (_, Kr) in roads])   # 4 x 6
        Cc = M.col_join(sp.Matrix([[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]]))
        dd = sp.Matrix(list(ucity) + [0, 0])
        Dv = sp.diag(*(roads[0][0] + roads[1][0]))
        U = Dv * Cc.T * (Cc * Dv * Cc.T).pinv() * dd
        u1, u2 = U[:3, 0].T, U[3:, 0].T
        city_eff = u1 * roads[0][1] + u2 * roads[1][1]
        up_city.append(list(city_eff * Kc_))
        # naive: Bayes back-transport at each edge, equal split to roads
        Ks_c = sp.Matrix(bayes([[x for x in row] for row in Kc_.tolist()], pcity, list(sp.Matrix([pcity]) * Kc_)))
        un = sp.Matrix([target]) * Ks_c
        nv = sp.zeros(1, 4)
        for (proad, Kr) in roads:
            Ks_r = sp.Matrix(bayes(Kr.tolist(), proad, list(sp.Matrix([proad]) * Kr)))
            nv += (un / 2 * Ks_r) * Kr
        up_naive.append(list(nv * Kc_))
    rec = swedge2(up_city, wC, nC)
    coh = all(sp.simplify(rec[k] - A[k]) == 0 for k in A)
    recn = swedge2(up_naive, wC, nC)
    incoh = any(sp.simplify(recn[k] - A[k]) != 0 for k in A)
else:
    coh = incoh = False
# infeasible: three two-state cities with the same kernel have collinear images, so every allocation aggregates to 0
Kline = sK(rkernel(2, nC))
imgs = [list(sp.Matrix([[t, -t]]) * Kline) for t in (1, 2, -3)]
dead = all(v == 0 for v in swedge2(imgs, wC, nC).values())
check("RW6", proportional_ok and lam > 0 and coh and incoh and dead,
      f"three-layer hierarchy (2 roads per city -> 3 cities -> four-state country), random exact kernels: the normalized contraction rule "
      f"(kappa = {lam}) with minimal-norm right inverses at every edge rebuilds the country requirement exactly when aggregated back up; "
      "naive Bayes back-transport with an equal split does not; and cities whose images are collinear can meet no nonzero order-2 requirement")

with open(__file__.replace(".py", "_output.txt"), "w") as fh:
    fh.write("\n".join(log) + "\n")
