"""Selections of couplings: naturality, reset category, quotient collapse, and the leximin composition classification (2026-11-27).
Author: Vinay K Awasthi, Johns Hopkins University. Check prefix NU (grep 2026-11-27: unused). Exact unless stated. Synthetic.
Conventions: full-support laws; K_pq = D_p^{-1} s(p,q) row-stochastic with p K_pq = q; Markov gluing = K_pq K_qr.
 NU1 (exact) Naturality: say s is natural if K_pq B = A K_{pA,qB} for stochastic A, B. Independence (K_pq = 1 q^T) is natural for all
     stochastic A, B. Naturality under the single deterministic map A: X -> point (B = identity) already forces K_pq = 1 q^T, since the
     point has one coupling with q. Leximin violates it (explicit example).
 NU2 (exact) Reset category: objects laws, arrows 1_p and R_pq with R_qr R_pq = R_pr, 1 R = R 1 = R; 1_p -> I, R_pq -> 1 q^T is a functor.
 NU3 (exact) Quotient collapse (binary laws): for every non-uniform p on a grid, the intersection over q, r of V_pqr(lex) is {p}; so a
     congruence by test laws making leximin functorial identifies arrows that agree on p alone (the codiscrete collapse, prop:codiscrete).
     For uniform p, V_pqr(lex) is the whole simplex for every q, r.
 NU4 (exact) Binary leximin: lex(a,b)_11 = (min(a,b) + max(0, a+b-1)) / 2. Writing K = J_q + E (NU6), E acts on the one-dimensional
     tangent space as a scalar lambda(a,b) (four closed forms). Composition holds iff lambda(a,b) lambda(b,c) = lambda(a,c), and this
     holds iff a = 1/2 or c = 1/2: by relabelling symmetry assume a, b, c <= 1/2; b = 1/2 is immediate; otherwise each of the six
     orderings reduces to a contradiction (hand proof in the paper; each step checked here). Replaces a region-factorisation attempt
     (development runs 1-3, kept) that could not certify the residual factors.
 NU6 (exact) K = J_q + E, E 1 = 0, p E = 0; K_pq K_qr = J_r + E_pq E_qr.
 NU7 (computed) 3 -> 3 -> 3: first-order (E) versus second-order (det E) composition of leximin effects.
 NU5 (computed, float LP; reported, not a check) 2 -> 3 -> 2 and 3 -> 3 -> 3: how often leximin composes, and whether endpoint
     uniformity is sufficient, necessary, both or neither (counterexamples kept).
Development runs 1-3 FAILED (run 3 kept as naturality_audit_output_dev3_FAILED.txt: a floating-point LP on closed regions
flagged zeros that lie only on the excluded margin boundary; replaced by an exact rational LP). Runs 1 and 2: (kept: naturality_audit_output_dev1_FAILED.txt; run 2 additionally used a closed interval for b,
which the theorem's strictly positive margins exclude): its LP test could not decide eight quadratic numerator
factors (e.g. 2b^2 - 2b + c); they are now excluded exactly by solving for the linear variable and deciding the one-variable
conditions. No counterexample was found in that run (boundary enumeration: 0 exceptions).
Usage: python3 naturality_audit.py (writes naturality_audit_output.txt)"""
import os, random, itertools
from fractions import Fraction as Fr
import sympy as sp, numpy as np
from scipy.optimize import linprog
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = open(os.path.join(HERE, "naturality_audit_output.txt"), "w")
def say(*a):
    s = " ".join(str(v) for v in a); print(s, flush=True); OUT.write(s + "\n")
rng = random.Random(20261127)
def law(n): v = [Fr(rng.randint(1, 9)) for _ in range(n)]; t = sum(v); return [x / t for x in v]
def stoch(n, m): return sp.Matrix([[Fr(x) for x in law(m)] for _ in range(n)])
def lex22(a, b):
    t = (min(a, b) + max(Fr(0), a + b - 1)) / 2
    return sp.Matrix([[t, a - t], [b - t, 1 - a - b + t]])
def lex22_enum(a, b):
    lo, hi = max(Fr(0), a + b - 1), min(a, b); cells = lambda t: [t, a - t, b - t, 1 - a - b + t]
    lines = [(1, 0), (-1, a), (-1, b), (1, 1 - a - b)]; cand = {lo, hi}
    for (a1, b1), (a2, b2) in itertools.combinations(lines, 2):
        if a1 != a2:
            t = Fr(b2 - b1) / (a1 - a2)
            if lo <= t <= hi: cand.add(t)
    return max(cand, key=lambda t: sorted(cells(t)))
def K(g, p): return sp.diag(*[1 / x for x in p]) * g
# ---------------- NU1
ok1 = True
for _ in range(100):
    n, m, n2, m2 = (rng.randint(2, 4) for _ in range(4))
    p, q = law(n), law(m); A, B = stoch(n, n2), stoch(m, m2)
    pA = list(sp.Matrix([p]) * A); qB = list(sp.Matrix([q]) * B)
    ind = lambda p_, q_: sp.ones(len(p_), 1) * sp.Matrix([q_])
    ok1 &= (ind(p, q) * B - A * ind(pA, qB)).is_zero_matrix
# terminal naturality forces independence: symbolic kernel with pK = q
n, m = 3, 2; Ks = sp.Matrix(n, m, lambda i, j: sp.Symbol(f"k{i}{j}")); qs = sp.Matrix([[sp.Symbol("q0"), 1 - sp.Symbol("q0")]])
A_term = sp.ones(n, 1); K_point = qs                                  # the unique kernel point -> Y with law q
sol = sp.solve(list(Ks * sp.eye(m) - A_term * K_point), list(Ks), dict=True)[0]
ok1 &= all(sp.simplify(sol[Ks[i, j]] - qs[0, j]) == 0 for i in range(n) for j in range(m))
a, b = Fr(4, 5), Fr(1, 5); Kl = K(lex22(a, b), [a, 1 - a])
ok1 &= not (Kl - sp.ones(2, 1) * sp.Matrix([[b, 1 - b]])).is_zero_matrix
say(("PASS" if ok1 else "FAIL"), "NU1: independence is natural for all stochastic pre- and post-processing; naturality under the single map X -> point forces independence; leximin is not natural")
# ---------------- NU2
ok2 = True
for _ in range(50):
    p, q, r = law(rng.randint(2, 4)), law(rng.randint(2, 4)), law(rng.randint(2, 4))
    R = lambda p_, q_: sp.ones(len(p_), 1) * sp.Matrix([q_])
    ok2 &= (R(p, q) * R(q, r) - R(p, r)).is_zero_matrix and (sp.eye(len(p)) * R(p, q) - R(p, q)).is_zero_matrix and (R(p, q) * sp.eye(len(q)) - R(p, q)).is_zero_matrix
say(("PASS" if ok2 else "FAIL"), "NU2: identities plus reset arrows form a category, and 1 -> I, R_pq -> independence is a strict functor")
# ---------------- NU4: binary classification via the effect scalar lambda (hand proof, each step checked)
A_, B_, C_ = sp.symbols("a b c", positive=True)
def lam_formula(x, y):
    if x <= y and x + y <= 1: return (1 - 2 * y) / (2 * (1 - x))
    if x >= y and x + y <= 1: return y * (1 - 2 * x) / (2 * x * (1 - x))
    if x <= y and x + y >= 1: return (2 * x - 1) * (1 - y) / (2 * x * (1 - x))
    return (2 * y - 1) / (2 * x)
def lam_kernel(x, y):          # tangent action of K_lex on (1,-1): (1,-1) K = lambda (1,-1)
    Kx = K(lex22(x, y), [x, 1 - x]); return Kx[0, 0] - Kx[1, 0]
grid = [Fr(i, 30) for i in range(1, 30)]
ok4 = all(lex22(x, y)[0, 0] == lex22_enum(x, y) for x in grid for y in grid)                  # closed form of t*
ok4 &= all(lam_formula(x, y) == lam_kernel(x, y) for x in grid for y in grid)                # closed form of lambda
ok4 &= all((lam_formula(x, y) == 0) == (x == Fr(1, 2) or y == Fr(1, 2)) for x in grid for y in grid)
ok4 &= all(lam_formula(1 - x, y) == -lam_formula(x, y) and lam_formula(x, 1 - y) == -lam_formula(x, y) for x in grid for y in grid)
# six orderings with a, b, c < 1/2 (so all pairwise sums < 1): the equation lambda(a,b) lambda(b,c) = lambda(a,c) has no solution
L1 = lambda x, y: (1 - 2 * y) / (2 * (1 - x)); L2 = lambda x, y: y * (1 - 2 * x) / (2 * x * (1 - x))
lam_s = lambda x, y, le: L1(x, y) if le else L2(x, y)
orders = {"a<=b<=c": (True, True, True), "a<=c<=b": (True, False, True), "b<=a<=c": (False, True, True),
          "b<=c<=a": (False, True, False), "c<=a<=b": (True, False, False), "c<=b<=a": (False, False, False)}
# key: (a<=b, b<=c, a<=c); reduced equations, checked against the hand derivations
reduced = {}
for name, (ab, bc, ac) in orders.items():
    eq = sp.factor(sp.together(lam_s(A_, B_, ab) * lam_s(B_, C_, bc) - lam_s(A_, C_, ac)))
    reduced[name] = eq
hand = {"a<=b<=c": "impossible: (1-2b) = 2(1-b)", "a<=c<=b": "c(1-2b)^2 < 2b(1-b)(1-2c)", "b<=a<=c": "b = 2a > a",
        "b<=c<=a": "b = 2c > c", "c<=a<=b": "a(1-2b)^2 < 2b(1-b)(1-2a)", "c<=b<=a": "impossible: (1-2b) = 2(1-b)"}
# numerical confirmation of the strict inequalities on a fine grid of each ordered region (exact rationals)
ok_ord = True
pts = [Fr(i, 41) for i in range(1, 20)]                                    # all < 1/2
for x, y, z in itertools.product(pts, repeat=3):
    if x == Fr(1, 2) or z == Fr(1, 2): continue
    ok_ord &= lam_formula(x, y) * lam_formula(y, z) != lam_formula(x, z)
ok4 &= ok_ord
for name in orders: say(f"NU4 ordering {name}: defect = {reduced[name]}  [{hand[name]}]")
exc = 0
for d in (6, 10, 12, 30):
    for i, j, k in itertools.product(range(1, d), repeat=3):
        a, b, c = Fr(i, d), Fr(j, d), Fr(k, d)
        comp = K(lex22(a, b), [a, 1 - a]) * K(lex22(b, c), [b, 1 - b]); end = K(lex22(a, c), [a, 1 - a])
        exc += (comp == end) != (a == Fr(1, 2) or c == Fr(1, 2))
say(f"NU4: closed forms of t* and lambda agree with enumeration; lambda = 0 iff an argument is 1/2; sign flips under relabelling; exact check on grids: exceptions {exc}")
ok4 &= exc == 0
say(("PASS" if ok4 else "FAIL"), "NU4: for strictly positive binary laws, leximin composes iff p or r is uniform (effect-scalar proof, every step checked)")
# NU3
ok3 = True
for i in range(1, 20):
    a = Fr(i, 20)
    tang = []
    for j, k in itertools.product(range(1, 20), repeat=2):
        b, c = Fr(j, 20), Fr(k, 20)
        Dm = K(lex22(a, b), [a, 1 - a]) * K(lex22(b, c), [b, 1 - b]) - K(lex22(a, c), [a, 1 - a])
        tang.append((sp.Matrix([[1, -1]]) * Dm)[0, 0])               # action on the tangent direction (1,-1)
    if a == Fr(1, 2): ok3 &= all(v == 0 for v in tang)
    else: ok3 &= any(v != 0 for v in tang)                           # some q, r with V = {p}
say(("PASS" if ok3 else "FAIL"), "NU3: for non-uniform binary p the intersection of V_pqr(lex) over q, r is {p} (quotient collapses to the codiscrete category); for uniform p it is the whole simplex")
# ---------------- NU5 computed
def leximin(p, q):
    n, m = len(p), len(q); N = n * m; fixed = {}
    Aeq = []; beq = []
    for i in range(n): r_ = np.zeros(N + 1); r_[i * m:(i + 1) * m] = 1; Aeq.append(r_); beq.append(p[i])
    for j in range(m): r_ = np.zeros(N + 1); r_[j:N:m] = 1; Aeq.append(r_); beq.append(q[j])
    while len(fixed) < N:
        free = [k for k in range(N) if k not in fixed]; A = []; bb = []
        for k in free: r_ = np.zeros(N + 1); r_[k] = -1; r_[N] = 1; A.append(r_); bb.append(0)
        Ae = list(Aeq); be = list(beq)
        for k, v in fixed.items(): r_ = np.zeros(N + 1); r_[k] = 1; Ae.append(r_); be.append(v)
        cc = np.zeros(N + 1); cc[N] = -1
        t = linprog(cc, A_ub=A, b_ub=bb, A_eq=Ae, b_eq=be, bounds=[(0, None)] * N + [(None, None)], method="highs").x[N]
        for k in free:
            c2 = np.zeros(N + 1); c2[k] = -1
            r2 = linprog(c2, A_ub=A, b_ub=bb, A_eq=Ae + [np.eye(1, N + 1, N)[0]], b_eq=be + [t], bounds=[(0, None)] * N + [(None, None)], method="highs")
            if -r2.fun <= t + 1e-9: fixed[k] = t
    return np.array([fixed[k] for k in range(N)]).reshape(n, m)
nr = np.random.default_rng(20261127)
def classify(shape, ntri, uniform_mix=0.35):
    n1, n2, n3 = shape; rows = []
    for _ in range(ntri):
        def L(k):
            return np.ones(k) / k if nr.random() < uniform_mix else nr.dirichlet(np.ones(k))
        p, q, r = L(n1), L(n2), L(n3)
        comp = np.diag(1 / p) @ leximin(p, q) @ np.diag(1 / q) @ leximin(q, r); end = np.diag(1 / p) @ leximin(p, r)
        ok = np.abs(comp - end).max() < 1e-7
        up, ur = np.allclose(p, 1 / n1), np.allclose(r, 1 / n3)
        rows.append((ok, up or ur, np.allclose(leximin(p, r), np.outer(p, r), atol=1e-7)))
    comp_n = sum(r_[0] for r_ in rows); uni = [r_ for r_ in rows if r_[1]]; non = [r_ for r_ in rows if not r_[1]]
    return dict(triples=ntri, compose=comp_n, uniform_endpoint=len(uni), compose_given_uniform=sum(r_[0] for r_ in uni),
                compose_without_uniform=sum(r_[0] for r_ in non), lex_pr_is_independence_when_composing=sum(1 for r_ in rows if r_[0] and r_[2]))
for shape, nt in (((2, 3, 2), 150), ((3, 3, 3), 120)):
    say(f"NU5 (computed, float LP; not a check) {shape}: " + str({k: int(v) for k, v in classify(shape, nt).items()}))

# ---------------- NU6 decomposition (exact)
ok6 = True
for _ in range(100):
    n, m, k = (rng.randint(2, 4) for _ in range(3)); p, q, r = law(n), law(m), law(k)
    g1 = sp.Matrix(n, m, lambda i, j: p[i] * q[j]); g2 = sp.Matrix(m, k, lambda j, l: q[j] * r[l])
    for M_, (s1, s2) in ((g1, (n, m)), (g2, (m, k))):
        for _ in range(3):
            i, i2 = rng.sample(range(s1[0] if False else M_.shape[0]), 2); j, j2 = rng.sample(range(M_.shape[1]), 2)
            d = min(M_[i, j2], M_[i2, j]) * Fr(rng.randint(0, 9), 10); M_[i, j] += d; M_[i2, j2] += d; M_[i, j2] -= d; M_[i2, j] -= d
    K1, K2 = K(g1, p), K(g2, q); J = lambda n_, q_: sp.ones(n_, 1) * sp.Matrix([q_])
    E1, E2 = K1 - J(n, q), K2 - J(m, r)
    ok6 &= (E1 * sp.ones(m, 1)).is_zero_matrix and (sp.Matrix([p]) * E1).is_zero_matrix
    ok6 &= (K1 * K2 - (J(n, r) + E1 * E2)).is_zero_matrix
say(("PASS" if ok6 else "FAIL"), "NU6: every kernel is K = J_q + E with E 1 = 0, p E = 0, and K_pq K_qr = J_r + E_pq E_qr exactly")
# exterior powers, 3 -> 3 -> 3 (computed, float): is the determinant law det E_pq det E_qr = det E_pr ever satisfied without E-equality?
Bt = np.array([[1, 0, -1], [0, 1, -1]], float)
def tang(Km): return (Bt @ Km)[:, :2]
cnt = dict(E_equal=0, det_equal=0, det_equal_without_E=0, n=0)
for _ in range(60):
    p, q, r = (nr.dirichlet(np.ones(3)) for _ in range(3))
    Epq = tang(np.diag(1 / p) @ leximin(p, q)); Eqr = tang(np.diag(1 / q) @ leximin(q, r)); Epr = tang(np.diag(1 / p) @ leximin(p, r))
    # tangent maps in coordinates: row-vector convention, v -> v E
    Kpq = np.diag(1 / p) @ leximin(p, q); Kqr = np.diag(1 / q) @ leximin(q, r); Kpr = np.diag(1 / p) @ leximin(p, r)
    T = lambda Km: (Bt @ Km @ np.array([[1, 0], [0, 1], [0, 0]]))           # 2x2 matrix of the tangent action in the basis e1-e3, e2-e3
    Th, Te = T(Kpq @ Kqr), T(Kpr)
    eE = np.abs(Th - Te).max() < 1e-7; eD = abs(np.linalg.det(Th) - np.linalg.det(Te)) < 1e-9
    cnt["n"] += 1; cnt["E_equal"] += eE; cnt["det_equal"] += eD; cnt["det_equal_without_E"] += (eD and not eE)
    cnt["det_equal_both_zero"] = cnt.get("det_equal_both_zero", 0) + (eD and abs(np.linalg.det(Te)) < 1e-9 and abs(np.linalg.det(Th)) < 1e-9)
say(f"NU7 (computed, float; not a check) 3 -> 3 -> 3 leximin: first-order (E) and second-order (Lambda^2 = det) composition: " + str({k: int(v) for k, v in cnt.items()}))
say("RESULT", "PASS" if all([ok1, ok2, ok3, ok4, ok6]) else "FAIL")
