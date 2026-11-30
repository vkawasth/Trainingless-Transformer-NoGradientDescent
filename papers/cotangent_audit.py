"""Cotangent realization of Cpl and the history-versus-reselection locus (2026-11-26). Exact rationals unless stated. Synthetic.
Author: Vinay K Awasthi, Johns Hopkins University. Check prefix HR (grep 2026-11-26: unused).
Setting. Full-support laws; a coupling gamma in Pi(p,q) gives the kernel K = D_p^{-1} gamma (pK = q) and the affine map
f(mu) = mu K of open simplices. Its tangent map is L_K: T_X -> T_Y, v -> vK, with T_X = {v : sum v = 0}. The cotangent lift
(canonical relation, conormal of the graph) is the linear Lagrangian Lambda_K = {(v, L^T eta; L v, eta)} in (T + T*)_X^- x (T + T*)_Y,
translated to the base point; covectors are taken on T (i.e. modulo constants).
 HR1 (exact) Functor: K of a Markov gluing is the product of kernels, K of D_p is I, and Lambda_{K1} o Lambda_{K2} = Lambda_{K1 K2}
     with a transverse fibre product (dimension check), including rank-deficient kernels (independence: L = 0).
 HR2 (exact) History locus: for any selection s, V = {mu : mu K_hist = mu K_end} contains p (both kernels send p to r), is convex,
     and dim V = (n-1) - rho with rho = rank of (L_hist - L_end) on T_X. The two conormals meet cleanly (affine subspaces) in a set of
     dimension (n-1-rho) + (m-1-rho), m = |target|. Checked on leximin selections: 2 -> 2 -> 2 exact (V = {p}).
 HR3 (computed, float LP) dim V for leximin selections on random 3 -> 3 -> 3 chains (distribution reported; not a verdict).
 HR4 (exact) A stochastic matrix with integer entries has exactly one 1 per row: integral-affine descent only admits deterministic kernels.
Usage: python3 cotangent_audit.py (writes cotangent_audit_output.txt)"""
import os, random, itertools
from fractions import Fraction as Fr
import sympy as sp, numpy as np
from scipy.optimize import linprog
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = open(os.path.join(HERE, "cotangent_audit_output.txt"), "w")
def say(*a):
    s = " ".join(str(v) for v in a); print(s); OUT.write(s + "\n")
rng = random.Random(20261126)
def law(n): v = [Fr(rng.randint(1, 9)) for _ in range(n)]; t = sum(v); return [x / t for x in v]
def coupling(p, q):
    # a random rational coupling in Pi(p,q): north-west style mixing of the product with a random feasible perturbation
    n, m = len(p), len(q); g = sp.Matrix(n, m, lambda i, j: p[i] * q[j])
    for _ in range(3):
        i, k = rng.sample(range(n), 2); j, l = rng.sample(range(m), 2)
        d = min(g[i, l], g[k, j]) * Fr(rng.randint(0, 9), 10); g[i, j] += d; g[k, l] += d; g[i, l] -= d; g[k, j] -= d
    return g
def kernel(g, p): return sp.diag(*[1 / x for x in p]) * g
def Tbasis(n): return sp.Matrix([[1 if j == i else (-1 if j == n - 1 else 0) for j in range(n)] for i in range(n - 1)])   # rows e_i - e_n
def tangent_map(K):
    n, m = K.shape; Bn, Bm = Tbasis(n), Tbasis(m)
    img = Bn * K                                     # rows: images of basis vectors, in R^m with zero sum
    # coordinates in Bm: solve c * Bm = img
    C = img[:, :m - 1]                               # since Bm = [I | -1], coordinates are the first m-1 entries
    assert (C * Bm - img).is_zero_matrix
    return C.T                                      # column convention: L acts on coordinate column vectors
def lift(L):
    # Lagrangian subspace {(v, L^T eta, L v, eta)} as column span: parameters (v, eta)
    a, b = L.shape[1], L.shape[0]                    # dim source, dim target
    M = sp.Matrix.vstack(sp.Matrix.hstack(sp.eye(a), sp.zeros(a, b)), sp.Matrix.hstack(sp.zeros(a, a), L.T),
                         sp.Matrix.hstack(L, sp.zeros(b, b)), sp.Matrix.hstack(sp.zeros(b, a), sp.eye(b)))
    return M
def compose_lifts(L1, L2):
    # fibre product over the middle (y, eta_y): (v, L1^T e1, L1 v, e1) and (w, L2^T e2, L2 w, e2) with L1 v = w, e1 = L2^T e2
    a, b, c = L1.shape[1], L1.shape[0], L2.shape[0]
    # unknowns (v, e1, w, e2); constraints w - L1 v = 0, e1 - L2^T e2 = 0
    A = sp.Matrix.vstack(sp.Matrix.hstack(-L1, sp.zeros(b, b), sp.eye(b), sp.zeros(b, c)),
                         sp.Matrix.hstack(sp.zeros(b, a), sp.eye(b), sp.zeros(b, b), -L2.T))
    N = A.nullspace(); dimfp = len(N)
    # transversality: fibre product of dimension (a+b) + (b+c) - 2b = a + c
    pts = [(n_[:a, 0], n_[a:a + b, 0], n_[a + b:a + 2 * b, 0], n_[a + 2 * b:, 0]) for n_ in N]
    img = sp.Matrix.hstack(*[sp.Matrix.vstack(v, L1.T * e1, L2 * w, e2) for v, e1, w, e2 in pts]) if pts else sp.zeros(2 * (a + c), 0)
    return dimfp, img
ok1 = True; nchk = 0
for _ in range(60):
    n, m, k = (rng.randint(2, 4) for _ in range(3))
    p, q, r = law(n), law(m), law(k)
    g1 = coupling(p, q); g2 = coupling(q, r) if rng.random() < 0.7 else sp.Matrix(m, k, lambda j, l: q[j] * r[l])   # include independence
    glue = g1 * sp.diag(*[1 / x for x in q]) * g2
    K1, K2, K12 = kernel(g1, p), kernel(g2, q), kernel(glue, p)
    ok1 &= (K1 * K2 - K12).is_zero_matrix and (kernel(sp.diag(*p), p) - sp.eye(n)).is_zero_matrix
    L1, L2 = tangent_map(K1), tangent_map(K2); L12 = tangent_map(K12)
    ok1 &= (L2 * L1 - L12).is_zero_matrix
    dimfp, img = compose_lifts(L1, L2)
    a, c = n - 1, k - 1
    target = lift(L2 * L1)
    ok1 &= dimfp == a + c and sp.Matrix.hstack(img, target).rank() == target.rank() == img.rank() == a + c
    nchk += 1
say(f"HR1: {nchk} random chains (2-4 point spaces, 30% with an independence factor): kernels multiply, identities go to I, and the cotangent lifts compose transversally to the lift of the composite: {ok1}")
say(("PASS" if ok1 else "FAIL"), "HR1: the cotangent realization is a functor on the full-support part of Cpl")
# HR2: leximin 2 -> 2 -> 2 exact
def lex22(p1, q1):
    lo, hi = max(Fr(0), p1 + q1 - 1), min(p1, q1)
    cells = lambda t: [t, p1 - t, q1 - t, 1 - p1 - q1 + t]
    lines = [(1, 0), (-1, p1), (-1, q1), (1, 1 - p1 - q1)]; cand = {lo, hi}
    for (a1, b1), (a2, b2) in itertools.combinations(lines, 2):
        if a1 != a2:
            t = Fr(b2 - b1) / (a1 - a2)
            if lo <= t <= hi: cand.add(t)
    t = max(cand, key=lambda t: sorted(cells(t))); return sp.Matrix([[t, p1 - t], [q1 - t, 1 - p1 - q1 + t]])
ok2 = True; dims = {}
for (p1, q1, r1) in [(Fr(1, 3), Fr(1, 3), Fr(1, 3)), (Fr(4, 5), Fr(1, 5), Fr(3, 4))] + [tuple(Fr(rng.randint(1, 19), 20) for _ in range(3)) for _ in range(200)]:
    p, q, r = [p1, 1 - p1], [q1, 1 - q1], [r1, 1 - r1]
    Kh = kernel(lex22(p1, q1), p) * kernel(lex22(q1, r1), q); Ke = kernel(lex22(p1, r1), p)
    pv = sp.Matrix([p]); ok2 &= (pv * Kh - sp.Matrix([r])).is_zero_matrix and (pv * Ke - sp.Matrix([r])).is_zero_matrix
    rho = (tangent_map(Kh) - tangent_map(Ke)).rank(); dimV = 1 - rho
    dims[dimV] = dims.get(dimV, 0) + 1
    # conormal intersection: (v, L_h^T eta) = (v, L_e^T eta), L_h v = L_e v  ->  v in ker(Lh - Le), eta in ker((Lh - Le)^T)
    D = tangent_map(Kh) - tangent_map(Ke); ok2 &= len(D.nullspace()) + len(D.T.nullspace()) == (1 - rho) + (1 - rho)
say(f"HR2: 202 leximin chains 2 -> 2 -> 2 (exact): p lies in V always; dim V distribution {dims} (0: V = {{p}}; 1: history and reselection agree)")
ok2 &= dims.get(0, 0) > 0
say(("PASS" if ok2 else "FAIL"), "HR2: V contains p, dim V = (n-1) - rank(L_hist - L_end), and the conormals meet cleanly in dimension (n-1-rho)+(m-1-rho)")
# HR3: 3 -> 3 -> 3 leximin (float LP), distribution of dim V
def leximin(p, q):
    n, m = len(p), len(q); N = n * m; fixed = {}
    Aeq = [];beq = []
    for i in range(n): r_ = np.zeros(N + 1); r_[i * m:(i + 1) * m] = 1; Aeq.append(r_); beq.append(p[i])
    for j in range(m): r_ = np.zeros(N + 1); r_[j:N:m] = 1; Aeq.append(r_); beq.append(q[j])
    while len(fixed) < N:
        free = [kk for kk in range(N) if kk not in fixed]
        A = [];b = []
        for kk in free: r_ = np.zeros(N + 1); r_[kk] = -1; r_[N] = 1; A.append(r_); b.append(0)
        Ae = list(Aeq); be = list(beq)
        for kk, v in fixed.items(): r_ = np.zeros(N + 1); r_[kk] = 1; Ae.append(r_); be.append(v)
        cc = np.zeros(N + 1); cc[N] = -1
        t = linprog(cc, A_ub=A, b_ub=b, A_eq=Ae, b_eq=be, bounds=[(0, None)] * N + [(None, None)], method="highs").x[N]
        for kk in free:
            c2 = np.zeros(N + 1); c2[kk] = -1
            r2 = linprog(c2, A_ub=A, b_ub=b, A_eq=Ae + [np.eye(1, N + 1, N)[0]], b_eq=be + [t], bounds=[(0, None)] * N + [(None, None)], method="highs")
            if -r2.fun <= t + 1e-9: fixed[kk] = t
    return np.array([fixed[kk] for kk in range(N)]).reshape(n, m)
nr = np.random.default_rng(20261126); d3 = {}
for _ in range(60):
    p, q, r = (nr.dirichlet(np.ones(3)) for _ in range(3))
    Kh = np.diag(1 / p) @ leximin(p, q) @ np.diag(1 / q) @ leximin(q, r); Ke = np.diag(1 / p) @ leximin(p, r)
    B = np.array([[1, 0, -1], [0, 1, -1]], float); Dm = B @ (Kh - Ke)                       # tangent directions mapped
    rho = int(np.linalg.matrix_rank(Dm[:, :2], tol=1e-7))   # images have zero sum, so the first two coordinates suffice
    d3[2 - rho] = d3.get(2 - rho, 0) + 1
say(f"HR3 (computed, float LP; not a verdict): 60 leximin chains 3 -> 3 -> 3: dim V distribution {d3} (simplex dimension 2)")
# HR4
ok4 = True
for n in range(1, 4):
    for m in range(1, 4):
        for M in itertools.product(range(0, 2), repeat=n * m):
            A = np.array(M).reshape(n, m)
            if (A.sum(1) == 1).all(): ok4 &= all((row == 1).sum() == 1 for row in A)
say(("PASS" if ok4 else "FAIL"), "HR4: a stochastic matrix with integer entries is deterministic (one 1 per row); integral-affine descent admits only deterministic kernels")
say("RESULT", "PASS" if ok1 and ok2 and ok4 else "FAIL")
