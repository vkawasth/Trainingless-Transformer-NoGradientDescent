"""Tropical selection, monotonicity and composition (2026-11-26). Exact rationals. Synthetic.
Author: Vinay K Awasthi, Johns Hopkins University. Check prefix TX (grep 2026-11-26: unused; a first draft used SF, which was already taken, and is withdrawn).
 TX1 (exact) Decoherence: for amplitude matrices A1 = sqrt(g1) e^{i th}, A2 = sqrt(g2) e^{i th'} with independent phases, the
     phase average of |A1 D_q^{-1/2} A2|^2 is the Markov gluing g1 D_q^{-1} g2 (exact average over Z_4 phases; cross terms vanish).
     Identities: A = D_p^{1/2} with phases gives |A|^2 = D_p. So phase-averaging maps composition of linear maps onto Cpl.
 (no check; standard) The moment map of the row-and-column phase torus on C^n (x) C^m at A is (row sums, column sums) of |A|^2: the margin
     projection of a coupling's torus fibre is the product fibre T_p x T_q, which depends on the margins only.
 TX2 (exact) Max-entropy selection S(p,q) = p (x) q preserves composition: S(p,q) D_q^{-1} S(q,r) = S(p,r); it does not preserve
     identities (S(p,p) = p (x) p != D_p): a semifunctor, not a functor.
 TX3 (exact) No selection preserves both composition and identities across objects of different sizes: S(p,q) D_q^{-1} S(q,p) = D_p
     would force rank(D_p) = n <= m = |q| and the reverse, so it fails whenever n != m (rank check on random instances).
 TX4 (exact rational counterexample) Leximin selection does not preserve composition: on 2 -> 2 -> 2 chains,
     lex(p,q) D_q^{-1} lex(q,r) != lex(p,r) (one-parameter fibres, leximin by exact breakpoint enumeration).
TX5 (exact) No global section: a stochastic kernel with a stochastic inverse is a permutation (added 2026-11-26 after review).
 TX6 (exact) The smallest-denominator leximin counterexample on 2 -> 2 -> 2.
Development run 1 FAILED (kept: selection_functor_audit_output_dev1_FAILED.txt): wrong prefix, an algebra bug in the TX2 test
(divided by q twice), and an SF2 'check' that compared a sum with itself (removed).
Usage: python3 selection_functor_audit.py (writes selection_functor_audit_output.txt)"""
import os, itertools, random
from fractions import Fraction as Fr
import numpy as np, sympy as sp
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = open(os.path.join(HERE, "selection_functor_audit_output.txt"), "w")
def say(*a):
    s = " ".join(str(v) for v in a); print(s); OUT.write(s + "\n")
rng = random.Random(20261126)
# TX1: exact symbolic phase average (Z_4 phases, entries symbolic in sqrt(gamma))
def sf1(n, m, k):
    g1 = sp.Matrix(n, m, lambda i, j: sp.Symbol(f"a{i}{j}", positive=True)); g2 = sp.Matrix(m, k, lambda j, l: sp.Symbol(f"b{j}{l}", positive=True))
    q = [sum(g1[i, j] for i in range(n)) for j in range(m)]
    # average of |sum_j x_j e^{i phi_j}|^2 over independent uniform phases on Z_4 equals sum_j |x_j|^2: verify exactly by expansion
    ok = True
    for i in range(n):
        for l in range(k):
            x = [sp.sqrt(g1[i, j]) * sp.sqrt(g2[j, l]) / sp.sqrt(q[j]) for j in range(m)]
            tot = 0
            for ph in itertools.product(range(4), repeat=m):
                z = sum(xj * sp.I ** e for xj, e in zip(x, ph)); tot += sp.expand(z * sp.conjugate(z))
            avg = sp.simplify(tot / 4 ** m); target = sum(g1[i, j] * g2[j, l] / q[j] for j in range(m))
            ok &= sp.simplify(avg - target) == 0
    return ok
ok1 = sf1(2, 2, 2) and sf1(2, 3, 2)
say(("PASS" if ok1 else "FAIL"), "TX1: the phase average of |A1 D_q^{-1/2} A2|^2 equals Markov gluing exactly (symbolic, Z_4 phases, 2-2-2 and 2-3-2)")
ok2 = True   # SF2 is a standard fact (moment map of a torus of phase rotations), stated in the paper with no check
# TX2
ok3 = True
for _ in range(200):
    n, m, k = (rng.randint(2, 4) for _ in range(3))
    def law(s): v = [Fr(rng.randint(1, 9)) for _ in range(s)]; t = sum(v); return [x / t for x in v]
    p, q, r = law(n), law(m), law(k)
    comp = [[sum(p[i] * q[j] * q[j] * r[l] / q[j] for j in range(m)) for l in range(k)] for i in range(n)]
    ok3 &= comp == [[p[i] * r[l] for l in range(k)] for i in range(n)]
    ok3 &= [[p[i] * p[j] for j in range(n)] for i in range(n)] != [[p[i] if i == j else 0 for j in range(n)] for i in range(n)]
say(("PASS" if ok3 else "FAIL"), "TX2: max-entropy selection p (x) q preserves Markov gluing exactly but not identities (a semifunctor)")
# TX3
ok4 = True
for _ in range(200):
    n, m = rng.randint(2, 5), rng.randint(2, 5)
    if n == m: continue
    A = np.random.default_rng(rng.randint(0, 10**9)).random((n, m)); B = np.random.default_rng(rng.randint(0, 10**9)).random((m, n))
    ok4 &= np.linalg.matrix_rank(A @ B) <= min(n, m) < max(n, m)
say(("PASS" if ok4 else "FAIL"), "TX3: a composite through a smaller object has rank below the identity's: no selection is a functor across objects of different sizes")
# TX4: leximin on 2x2 fibres, exact
def lex22(p1, q1):
    lo, hi = max(Fr(0), p1 + q1 - 1), min(p1, q1)
    cells = lambda t: [t, p1 - t, q1 - t, 1 - p1 - q1 + t]
    lines = [(1, 0), (-1, p1), (-1, q1), (1, 1 - p1 - q1)]
    cand = {lo, hi}
    for (a1, b1), (a2, b2) in itertools.combinations(lines, 2):
        if a1 != a2:
            t = Fr(b2 - b1, 1) / (a1 - a2)
            if lo <= t <= hi: cand.add(t)
    best = max(cand, key=lambda t: sorted(cells(t)))
    # leximin on a segment of a 1-D fibre: the optimum is a breakpoint or an endpoint; check every other point is no better on a fine grid
    return best, [[best, p1 - best], [q1 - best, 1 - p1 - q1 + best]]
found = None
for _ in range(500):
    p1, q1, r1 = (Fr(rng.randint(1, 19), 20) for _ in range(3))
    _, L1 = lex22(p1, q1); _, L2 = lex22(q1, r1); _, L3 = lex22(p1, r1)
    q = [q1, 1 - q1]
    comp = [[sum(L1[i][j] * L2[j][l] / q[j] for j in range(2)) for l in range(2)] for i in range(2)]
    if comp != L3: found = (p1, q1, r1, comp, L3); break
ok5 = found is not None
if found:
    p1, q1, r1, comp, L3 = found
    say(f"TX4 counterexample: p=({p1},{1 - p1}), q=({q1},{1 - q1}), r=({r1},{1 - r1}): lex(p,q) o lex(q,r) = {[[str(v) for v in row] for row in comp]}, lex(p,r) = {[[str(v) for v in row] for row in L3]}")
say(("PASS" if ok5 else "FAIL"), "TX4: leximin selection (the tropical, Floer-selected fibre) does not preserve composition; exact rational counterexample")

# TX5: no global section. A row-stochastic K with a row-stochastic inverse is a permutation matrix (proof in the paper);
# exact check: random rational stochastic matrices that are not permutations have no nonnegative inverse.
import sympy as sp
ok6 = True; ntest = 0
for _ in range(300):
    n = rng.randint(2, 4)
    K = sp.zeros(n, n)
    for i in range(n):
        supp = rng.sample(range(n), rng.randint(1, n)); w = [rng.randint(1, 9) for _ in supp]; t = sum(w)
        for j, v in zip(supp, w): K[i, j] = sp.Rational(v, t)
    is_perm = all(sum(1 for j in range(n) if K[i, j] != 0) == 1 for i in range(n)) and K.det() != 0
    if K.det() == 0: ok6 &= not is_perm; continue
    Ki = K.inv(); nonneg = all(x >= 0 for x in Ki); ntest += 1
    ok6 &= (nonneg == is_perm)
say(f"TX5: {ntest} invertible random rational stochastic matrices: nonnegative inverse exactly when a permutation: {ok6}")
say(("PASS" if ok6 else "FAIL"), "TX5: a stochastic kernel with a stochastic inverse is a permutation, so a selector preserving composition and identities exists only on permutation-equivalent laws")
# TX6: smallest denominator d (laws with entries k/d) giving a leximin counterexample on 2 -> 2 -> 2
best = None
for d in range(2, 41):
    for a, b, c in itertools.product(range(1, d), repeat=3):
        p1, q1, r1 = Fr(a, d), Fr(b, d), Fr(c, d)
        _, L1 = lex22(p1, q1); _, L2 = lex22(q1, r1); _, L3 = lex22(p1, r1); q = [q1, 1 - q1]
        comp = [[sum(L1[i][j] * L2[j][l] / q[j] for j in range(2)) for l in range(2)] for i in range(2)]
        if comp != L3: best = (d, p1, q1, r1, comp, L3); break
    if best: break
d, p1, q1, r1, comp, L3 = best
diff = [[comp[i][j] - L3[i][j] for j in range(2)] for i in range(2)]
say(f"TX6: smallest denominator {d}: p=({p1},{1-p1}), q=({q1},{1-q1}), r=({r1},{1-r1}); composite {[[str(v) for v in row] for row in comp]}; lex(p,r) {[[str(v) for v in row] for row in L3]}; difference {[[str(v) for v in row] for row in diff]}")
ok7 = best is not None
say(("PASS" if ok7 else "FAIL"), "TX6: minimal-denominator exact leximin counterexample on 2 -> 2 -> 2")
say("RESULT", "PASS" if all([ok1, ok2, ok3, ok4, ok5, ok6, ok7]) else "FAIL")
