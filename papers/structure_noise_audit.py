#!/usr/bin/env python3
"""Structure versus randomness: exact checks PV1-PV5 (2026-11-27).

The statements are proved in the paper (sec:structnoise); this script checks the
identities exactly (rational arithmetic) on finite noise laws.
Exterior algebra: dict {sorted index tuple: coefficient}.
"""
from fractions import Fraction as Fr
from itertools import product, permutations
import random

random.seed(20261127)

def vec(*xs):
    return [Fr(x) for x in xs]

def ext1(v):
    return {(i,): c for i, c in enumerate(v) if c != 0}

def wedge(A, B):
    out = {}
    for I, a in A.items():
        for J, b in B.items():
            if set(I) & set(J):
                continue
            K = I + J
            # sign of sorting permutation
            perm = sorted(range(len(K)), key=lambda t: K[t])
            sign, seen = 1, [False] * len(K)
            for s in range(len(K)):
                if not seen[s]:
                    j, L = s, 0
                    while not seen[j]:
                        seen[j] = True; j = perm[j]; L += 1
                    if L % 2 == 0:
                        sign = -sign
            key = tuple(sorted(K))
            out[key] = out.get(key, 0) + sign * a * b
    return {k: v for k, v in out.items() if v != 0}

def add(*As):
    out = {}
    for A in As:
        for k, v in A.items():
            out[k] = out.get(k, 0) + v
    return {k: v for k, v in out.items() if v != 0}

def scale(c, A):
    return {k: c * v for k, v in A.items() if c * v != 0}

def W(*vs):
    out = {(): Fr(1)}
    for v in vs:
        out = wedge(out, ext1(v))
    return out

def E(law, f):
    """law: list of (prob, outcome); f(outcome) -> exterior element."""
    return add(*[scale(p, f(o)) for p, o in law])

def alt2(C):
    """Alt of a 2-tensor C[a][b]: sum_{a<b} (C_ab - C_ba) e_a^e_b."""
    n = len(C)
    return {(a, b): C[a][b] - C[b][a] for a in range(n) for b in range(a + 1, n) if C[a][b] != C[b][a]}

def crosscov(law, i, j):
    n = len(law[0][1][0])
    return [[sum(p * o[i][a] * o[j][b] for p, o in law) for b in range(n)] for a in range(n)]

def rand_vec(n, lo=-3, hi=3):
    return [Fr(random.randint(lo, hi)) for _ in range(n)]

def rand_law(k, n, m=4):
    """k branch noises in R^n, m atoms, then centred (mean zero)."""
    atoms = [[rand_vec(n) for _ in range(k)] for _ in range(m)]
    ps = [Fr(random.randint(1, 5)) for _ in range(m)]
    s = sum(ps); ps = [p / s for p in ps]
    mean = [[sum(ps[t] * atoms[t][i][a] for t in range(m)) for a in range(n)] for i in range(k)]
    atoms = [[[atoms[t][i][a] - mean[i][a] for a in range(n)] for i in range(k)] for t in range(m)]
    return list(zip(ps, atoms))

def global_flip(law):
    return [(p / 2, o) for p, o in law] + [(p / 2, [[-x for x in v] for v in o]) for p, o in law]

def branch_flip(law):
    k = len(law[0][1])
    out = []
    for p, o in law:
        for s in product([1, -1], repeat=k):
            out.append((p / 2 ** k, [[s[i] * x for x in o[i]] for i in range(k)]))
    return out

log = []
def check(name, ok, msg):
    log.append(("PASS " if ok else "FAIL ") + name + ": " + msg)
    print(log[-1])
    return ok

n = 3  # tangent space of a four-state centre

# ---------------- PV1: E[eps_i ^ eps_j] = Alt(C_ij); common shocks give zero; directional noise does not
ok = True
for _ in range(30):
    law = rand_law(2, n)
    lhs = E(law, lambda o: W(o[0], o[1]))
    ok &= lhs == alt2(crosscov(law, 0, 1))
# common shock: eps_1 = eta, eps_2 = 2 eta (+ independent part)
eta = [(Fr(1, 4), s) for s in (vec(1, 0, 0), vec(-1, 0, 0), vec(0, 2, -1), vec(0, -2, 1))]
shock = [(p, [v, [2 * x for x in v]]) for p, v in eta]
z1 = E(shock, lambda o: W(o[0], o[1])) == {}
C = crosscov(shock, 0, 1)
sym = all(C[a][b] == C[b][a] for a in range(n) for b in range(n))
nz = any(C[a][b] != 0 for a in range(n) for b in range(n))
# directional: eps_2 = R eps_1 with R non-symmetric
R = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
dirl = [(p, [v, [sum(R[a][b] * v[b] for b in range(n)) for a in range(n)]]) for p, v in eta]
dw = E(dirl, lambda o: W(o[0], o[1]))
check("PV1", ok and z1 and sym and nz and dw != {} and dw == alt2(crosscov(dirl, 0, 1)),
      "E[eps_i ^ eps_j] = Alt(C_ij) on 30 random finite laws; a common shock (C symmetric, nonzero) gives expected wedge 0; "
      f"directional noise eps_2 = R eps_1 gives {dict((k, str(v)) for k, v in dw.items())} = Alt(C)")

# ---------------- PV2: third-order expansion with predictable parts; parity
def third(law, P):
    return E(law, lambda o: W(*[[P[i][a] + o[i][a] for a in range(n)] for i in range(3)]))

ok_gen = ok_par = ok_br = True
for _ in range(20):
    P = [rand_vec(n) for _ in range(3)]
    law = rand_law(3, n)
    two = add(wedge(alt2(crosscov(law, 0, 1)), ext1(P[2])),
              scale(-1, wedge(alt2(crosscov(law, 0, 2)), ext1(P[1]))),
              wedge(ext1(P[0]), alt2(crosscov(law, 1, 2))))
    three = E(law, lambda o: W(o[0], o[1], o[2]))
    ok_gen &= third(law, P) == add(W(*P), two, three)
    g = global_flip(law)
    ok_par &= E(g, lambda o: W(o[0], o[1], o[2])) == {}
    two_g = add(wedge(alt2(crosscov(g, 0, 1)), ext1(P[2])),
                scale(-1, wedge(alt2(crosscov(g, 0, 2)), ext1(P[1]))),
                wedge(ext1(P[0]), alt2(crosscov(g, 1, 2))))
    ok_par &= third(g, P) == add(W(*P), two_g)
    b = branch_flip(law)
    ok_br &= third(b, P) == W(*P)
# a globally symmetric law whose two-noise term does not vanish
P = [vec(1, 0, 0), vec(0, 1, 0), vec(0, 0, 1)]
g = global_flip([(Fr(1), [vec(1, 0, 0), vec(0, 1, 0), vec(0, 0, 0)])])
surv = add(third(g, P), scale(-1, W(*P)))
check("PV2", ok_gen and ok_par and ok_br and surv != {},
      "E[a1^a2^a3] = p1^p2^p3 + Alt(C12)^p3 - Alt(C13)^p2 + p1^Alt(C23) + E[eps1^eps2^eps3] (20 random laws, mean-zero noise); "
      "under a global sign flip the pure-noise volume vanishes but the two-noise terms survive "
      f"(example contamination {dict((k, str(v)) for k, v in surv.items())}); under per-branch sign flips E[a1^a2^a3] = p1^p2^p3 exactly")

# ---------------- PV3: magnitude of a pure-noise wedge never vanishes in expectation
def norm2(A):
    return sum(v * v for v in A.values())
ok = True
for _ in range(20):
    l1 = rand_law(1, n); l2 = rand_law(1, n)
    ind = [(p * q, [o[0], u[0]]) for p, o in l1 for q, u in l2]
    lhs = sum(p * norm2(W(o[0], o[1])) for p, o in ind)
    S1 = crosscov(l1, 0, 0); S2 = crosscov(l2, 0, 0)
    tr = lambda M: sum(M[a][a] for a in range(n))
    prod_ = [[sum(S1[a][c] * S2[c][b] for c in range(n)) for b in range(n)] for a in range(n)]
    rhs = tr(S1) * tr(S2) - tr(prod_)
    ok &= lhs == rhs and (rhs > 0 or all(len(set(map(tuple, (o[0] for _, o in l)))) <= 2 for l in (l1, l2)))
check("PV3", ok, "independent mean-zero noise: E|eps ^ eps'|^2 = tr S tr S' - tr(S S') > 0 (20 laws): a nonzero wedge in one observation is no evidence of structure")

# ---------------- PV4: factorial third-order contrast and the main-effect wedge are independent
def contrast(pz):
    out = [Fr(0)] * 4
    for z, p in pz.items():
        s = (-1) ** (3 - sum(z))
        out = [o + s * x for o, x in zip(out, p)]
    return out
def tang(v):  # coordinates of a sum-zero vector of R^4 in the basis e1-e4, e2-e4, e3-e4
    return v[:3]
def valid(pz):
    return all(all(x >= 0 for x in p) and sum(p) == 1 for p in pz.values())
p0 = vec(Fr(1, 4), Fr(1, 4), Fr(1, 4), Fr(1, 4))
d = [vec(Fr(1, 20), 0, 0, Fr(-1, 20)), vec(0, Fr(1, 20), 0, Fr(-1, 20)), vec(0, 0, Fr(1, 20), Fr(-1, 20))]
add_ = {z: [p0[a] + sum(z[i] * d[i][a] for i in range(3)) for a in range(4)] for z in product((0, 1), repeat=3)}
main = [[add_[tuple(1 if j == i else 0 for j in range(3))][a] - add_[(0, 0, 0)][a] for a in range(4)] for i in range(3)]
caseA = valid(add_) and contrast(add_) == [0] * 4 and W(*[tang(m) for m in main]) != {}
d123 = vec(Fr(1, 10), Fr(-1, 10), 0, 0)
pure = {z: [p0[a] + (z[0] * z[1] * z[2]) * d123[a] for a in range(4)] for z in product((0, 1), repeat=3)}
mainB = [[pure[tuple(1 if j == i else 0 for j in range(3))][a] - pure[(0, 0, 0)][a] for a in range(4)] for i in range(3)]
caseB = valid(pure) and contrast(pure) == d123 and W(*[tang(m) for m in mainB]) == {}
check("PV4", caseA and caseB,
      "additive three-action design: Delta_123 = 0 but d1^d2^d3 = "
      f"{[str(v) for v in W(*[tang(m) for m in main]).values()]}; pure three-way design: Delta_123 = d123 != 0 but every main effect is 0, so the wedge is 0 (both designs are valid laws)")

# ---------------- PV5: an orientation can be hidden only by having none on average
# design: three fixed effects d_i, the third applied with a random sign s (P(s=1)=q), plus branch-flip-symmetric noise
dd = [vec(1, 0, 0), vec(0, 1, 0), vec(0, 0, 1)]
noise = branch_flip(rand_law(3, n))
ok = True
for q in (Fr(1, 2), Fr(3, 4), Fr(1)):
    law = [(p * (q if s == 1 else 1 - q), [[dd[i][a] * (s if i == 2 else 1) + o[i][a] for a in range(n)] for i in range(3)])
           for p, o in noise for s in (1, -1)]
    mean_vol = E(law, lambda o: W(o[0], o[1], o[2]))
    effect = add(scale(q, W(*dd)), scale(1 - q, W(dd[0], dd[1], [-x for x in dd[2]])))  # designer's own mean oriented effect
    ok &= mean_vol == effect
    if q == Fr(1, 2):
        ok &= mean_vol == {}
check("PV5", ok, "with orientation-free noise the mean signed volume equals the designer's own mean oriented effect: "
      "a random sign (q = 1/2) hides the orientation exactly by giving it up; q = 3/4 and q = 1 leave 1/2 and 1 of it visible")

with open(__file__.replace(".py", "_output.txt"), "w") as fh:
    fh.write("\n".join(log) + "\n")
