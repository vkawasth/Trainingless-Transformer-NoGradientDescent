#!/usr/bin/env python3
"""Item 2: gluing obstructions (contexts) are invisible to every mirror invariant. Exact checks CN1-CN3 (2026-11-27).

Family: three binary variables X1, X2, X3; contexts {X1,X2}, {X2,X3}, {X1,X3}; every pairwise table has uniform margins
and P(X_i != X_j) = q. Mirror coefficients of a table are a_ij = exp(-L f_i g_j) (prop:contrasts), functions of its margins.
"""
from fractions import Fraction as Fr
from itertools import product, combinations
import sympy as sp

log = []
def check(name, ok, msg):
    log.append(("PASS " if ok else "FAIL ") + name + ": " + msg); print(log[-1]); return ok

PAIRS = [(0, 1), (1, 2), (0, 2)]
OUT = list(product((0, 1), repeat=3))
def pair_table(q):
    # uniform margins, disagreement q: P(00) = P(11) = (1-q)/2, P(01) = P(10) = q/2
    return {(0, 0): (1 - q) / 2, (1, 1): (1 - q) / 2, (0, 1): q / 2, (1, 0): q / 2}
def marg(joint, pair):
    t = {}
    for o, p in joint.items():
        k = (o[pair[0]], o[pair[1]]); t[k] = t.get(k, 0) + p
    return t
def global_law(q):
    """explicit joint for q <= 2/3: mix the six outcomes with exactly two disagreeing pairs (each has disagreement 2/3)
    with {000, 111} (disagreement 0)."""
    lam = Fr(3, 2) * q                   # weight on the six-outcome part
    j = {}
    for o in OUT:
        d = sum(o[a] != o[b] for a, b in PAIRS)
        j[o] = (lam / 6) if d == 2 else ((1 - lam) / 2 if d == 0 else Fr(0))
    return j

# ---------------- CN1: a global law exists iff q <= 2/3
ok = True
for q in [Fr(0), Fr(1, 3), Fr(1, 2), Fr(2, 3)]:
    j = global_law(q)
    ok &= all(v >= 0 for v in j.values()) and sum(j.values()) == 1 and all(marg(j, pr) == pair_table(q) for pr in PAIRS)
cert = max(sum(o[a] != o[b] for a, b in PAIRS) for o in OUT) == 2      # every outcome disagrees on at most 2 pairs
for q in [Fr(3, 4), Fr(5, 6), Fr(1)]:
    ok &= 3 * q > 2                                                     # sum of disagreements would exceed 2: Farkas certificate
check("CN1", ok and cert,
      "three binary variables with uniform margins and pairwise disagreement q: an explicit global law exists for q = 0, 1/3, 1/2, 2/3; "
      "for q = 3/4, 5/6, 1 none exists, because every outcome disagrees on at most two pairs, so any global law has "
      "sum of disagreements <= 2 < 3q (an exact certificate): the gluing obstruction switches on at q = 2/3")

# ---------------- CN2: every mirror invariant of every context is constant in q
L, qs = sp.Symbol("L", positive=True), sp.Symbol("q")
def coeffs(table):
    f = [sum(v for (i, j), v in table.items() if i == r) for r in (0, 1)]
    g = [sum(v for (i, j), v in table.items() if j == c) for c in (0, 1)]
    return [sp.exp(-L * sp.nsimplify(f[i]) * sp.nsimplify(g[j])) for i in (0, 1) for j in (0, 1)]
tabs = {q: pair_table(q) for q in [Fr(0), Fr(1, 2), Fr(2, 3), Fr(3, 4), Fr(1)]}
co = {q: coeffs(t) for q, t in tabs.items()}
const = all(co[q] == co[Fr(0)] for q in co)
differ = len({tuple(sorted(t.items())) for t in tabs.values()}) == len(tabs)
check("CN2", const and differ,
      "the five families (q = 0, 1/2, 2/3, 3/4, 1) have pairwise different tables but identical margins (1/2, 1/2), hence identical mirror "
      "coefficients a_ij = exp(-L/4) on every context, exactly; every mirror invariant (critical points and values, thimbles, bases, the "
      "directed category, K_0) is a function of the coefficients, so none distinguishes q <= 2/3 (glues) from q > 2/3 (does not)")

# ---------------- CN3: the obstruction is polyhedral, not linear: signed global solutions exist for every q
x = sp.symbols("x0:8")
ok = True; neg_example = None
for q in [Fr(0), Fr(2, 3), Fr(3, 4), Fr(1)]:
    eqs = [sum(x) - 1]
    for pr in PAIRS:
        t = pair_table(q)
        for key, val in t.items():
            eqs.append(sum(x[k] for k, o in enumerate(OUT) if (o[pr[0]], o[pr[1]]) == key) - sp.nsimplify(val))
    sol = sp.linsolve(eqs, *x)
    ok &= sol != sp.EmptySet
    if q == 1:
        s0 = list(sol)[0]
        free = sorted(set().union(*[e.free_symbols for e in s0]), key=str)
        s0 = [e.subs({v: 0 for v in free}) for e in s0]
        neg_example = s0
ok &= neg_example is not None and min(neg_example) < 0
check("CN3", ok,
      f"for every q the linear matching (normalization and all pairwise marginals) has signed solutions; at q = 1 one is "
      f"{[str(v) for v in neg_example]} with negative entries: the obstruction is not an H^1 class of the linear matching but the "
      "non-negativity constraint (a polyhedral, LP obstruction; prop:meetaffine)")

with open(__file__.replace(".py", "_output.txt"), "w") as fh:
    fh.write("\n".join(log) + "\n")
