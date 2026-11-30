"""Theorem audit: is there a functor from couplings (Cpl) to the thimble category? (2026-11-26). Synthetic, exact rationals.
Author: Vinay K Awasthi, Johns Hopkins University. Check prefix FN (grep 2026-11-26: unused).
 FN1 (exact) Two different 2x3 couplings with the same margins give the same mirror coefficients a_ij = exp(-L f_i g_j) and the same
     contrasts u (prop:contrasts): every mirror invariant is constant on a Hom-set Pi(f, g).
 FN2 (exact) Markov gluing gamma1 D_q^{-1} gamma2 of gamma1 in Pi(p, q) and gamma2 in Pi(q, r) lies in Pi(p, r): composition preserves
     endpoints, so an assignment that is constant on Hom-sets is automatically compatible with composition (it factors through the
     codiscrete category on objects), and carries no information about the couplings composed.
Usage: python3 functor_audit.py (writes functor_audit_output.txt)"""
import os, random
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = open(os.path.join(HERE, "functor_audit_output.txt"), "w")
def say(*a):
    s = " ".join(str(v) for v in a); print(s); OUT.write(s + "\n")
rng = random.Random(20261126)
def rand_table(r, c, N=60):
    while True:
        cuts = sorted(rng.sample(range(1, N), r * c - 1)); parts = [b - a for a, b in zip([0] + cuts, cuts + [N])]
        if all(parts): return [[Fr(parts[i * c + j], N) for j in range(c)] for i in range(r)]
def margins(t): return [sum(row) for row in t], [sum(t[i][j] for i in range(len(t))) for j in range(len(t[0]))]
def same_margin_partner(t):
    # move mass around a 2x2 cycle (i,j),(i,k),(l,j),(l,k): margins unchanged
    t2 = [row[:] for row in t]; d = min(t[0][0], t[1][1]) / 2
    t2[0][0] -= d; t2[1][1] -= d; t2[0][1] += d; t2[1][0] += d; return t2
ok1 = True
for _ in range(200):
    t = rand_table(2, 3); t2 = same_margin_partner(t)
    f, g = margins(t); f2, g2 = margins(t2)
    a = [f[i] * g[j] for i in range(2) for j in range(3)]; a2 = [f2[i] * g2[j] for i in range(2) for j in range(3)]   # exponents of a_ij / (-L)
    u = (f[1] - f[0], g[1] - g[0], g[2] - g[1]); u2 = (f2[1] - f2[0], g2[1] - g2[0], g2[2] - g2[1])
    ok1 &= (t != t2) and a == a2 and u == u2
say(("PASS" if ok1 else "FAIL"), "FN1: 200 pairs of distinct 2x3 couplings with equal margins have identical mirror coefficients and contrasts")
ok2 = True
for _ in range(200):
    n1, n2, n3 = rng.randint(2, 4), rng.randint(2, 4), rng.randint(2, 4)
    g1 = rand_table(n1, n2); q = margins(g1)[1]
    # a coupling in Pi(q, r): scale a random table's rows to q
    h = rand_table(n2, n3); rows = margins(h)[0]; g2 = [[h[j][k] * q[j] / rows[j] for k in range(n3)] for j in range(n2)]
    comp = [[sum(g1[i][j] * g2[j][k] / q[j] for j in range(n2)) for k in range(n3)] for i in range(n1)]
    ok2 &= margins(comp)[0] == margins(g1)[0] and margins(comp)[1] == margins(g2)[1]
say(("PASS" if ok2 else "FAIL"), "FN2: 200 Markov gluings (2-4 point spaces): the composite lies in Pi(p, r); composition preserves endpoints")
say("RESULT", "PASS" if ok1 and ok2 else "FAIL")
