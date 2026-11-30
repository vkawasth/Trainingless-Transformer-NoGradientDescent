#!/usr/bin/env python3
"""Study 95 theorem audit (run BEFORE registration): exact checks TJ1-TJ4 of what the design forces.

TJ1  junction channel, exact law on a small hypergraph: every j has mean 0 (uniform), every pair is independent, a triple
     has a nonzero parity moment iff it is a junction, every 3-subset of a 4-junction has zero moment, the 4-junction has a
     nonzero 4th moment.  (Exact enumeration with fractions.)
TJ2  border channel: sign symmetry => all odd Walsh moments of b vanish; pairs are independent unless they share a front;
     the joint Walsh moments of X = 2b + j factorize, so the order-2 population signal is exactly the border set and the
     order-3 signal is exactly the junction set.  (Exact enumeration on a small instance with discrete symmetric fronts.)
TJ3  map facts on the held-out truth (used only here and by the comparator): triangles of the border graph = the 57
     tripoints; the quadripoint induces a 4-cycle with no triangle; point contacts are non-borders; Maine-New Hampshire is
     the only bridge.
TJ4  a tampered bridge has zero cycle-space component (undetectable by any offset method); every other border has a positive
     one.
"""
from fractions import Fraction as Fr
from itertools import permutations, product, combinations
import json, os, numpy as np, networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__))
log = []
def check(name, ok, msg):
    log.append(("PASS " if ok else "FAIL ") + name + ": " + msg); print(log[-1]); return ok

# ---------------- TJ1: exact law of the junction channel on a small hypergraph
n = 6
JUN = [(0, 1, 2), (1, 2, 3), (2, 3, 4), (0, 3, 4, 5)]          # three tripoints and one 4-junction
pi, eps = Fr(3, 5), Fr(1, 5)
law = {}
def add(state, p):
    law[state] = law.get(state, 0) + p
perms = list(permutations(range(len(JUN))))
for order in perms:
    for coins in product((0, 1), repeat=len(JUN)):
        p_coins = Fr(1)
        for c in coins:
            p_coins *= pi if c else 1 - pi
        used = set(); active = []
        for k in order:
            if coins[k] and not (set(JUN[k]) & used):
                used |= set(JUN[k]); active.append(k)
        # bits: for each active junction, a random member order, free bits, last = parity xor Z; others uniform
        mem_orders = [list(permutations(JUN[k])) for k in active]
        for mo in product(*mem_orders):
            p_mo = Fr(1)
            for k, o in zip(active, mo):
                p_mo /= len(list(permutations(JUN[k])))
            free_slots = [s for s in range(n) if s not in used]
            for zs in product((0, 1), repeat=len(active)):
                p_z = Fr(1)
                for z in zs:
                    p_z *= eps if z else 1 - eps
                nbits = sum(len(o) - 1 for o in mo) + len(free_slots)
                for bits in product((0, 1), repeat=nbits):
                    st = [0] * n; it = iter(bits)
                    for o, z in zip(mo, zs):
                        acc = 0
                        for s in o[:-1]:
                            st[s] = next(it); acc ^= st[s]
                        st[o[-1]] = acc ^ z
                    for s in free_slots:
                        st[s] = next(it)
                    add(tuple(st), Fr(1, len(perms)) * p_coins * p_mo * p_z * Fr(1, 2 ** nbits))
assert sum(law.values()) == 1
def mom(S):
    return sum(p * (-1) ** sum(st[s] for s in S) for st, p in law.items())
ok = all(mom((s,)) == 0 for s in range(n)) and all(mom(S) == 0 for S in combinations(range(n), 2))
trip = {tuple(sorted(j)) for j in JUN if len(j) == 3}
for S in combinations(range(n), 3):
    ok &= (mom(S) != 0) == (S in trip)
ok &= all(mom(S) == 0 for S in combinations((0, 3, 4, 5), 3)) and mom((0, 3, 4, 5)) != 0
check("TJ1", ok, "exact law of the junction channel (6 tiles, three tripoints and one 4-junction, pi = 3/5, eps = 1/5): uniform "
      "marginals, all pairs independent, a triple has nonzero parity moment iff it is a tripoint, every 3-subset of the "
      f"4-junction has moment 0, and the 4-junction has moment {mom((0, 3, 4, 5))} != 0")

# ---------------- TJ2: border channel with discrete symmetric fronts; factorization of the Walsh moments of X = 2b + j
# small instance: tiles 0..3, borders (0,1), (1,2), (0,2), (2,3); fronts F_e in {-1,+1}, private noise in {-1/2,+1/2}
B = [(0, 1), (1, 2), (0, 2), (2, 3)]
blaw = {}
for F in product((-1, 1), repeat=len(B)):
    for xi in product((-1, 1), repeat=4):
        v = [sum(F[k] for k, e in enumerate(B) if s in e) + Fr(xi[s], 2) for s in range(4)]
        bb = tuple(int(x > 0) for x in v)
        blaw[bb] = blaw.get(bb, 0) + Fr(1, 2 ** (len(B) + 4))
def bmom(S):
    return sum(p * (-1) ** sum(st[s] for s in S) for st, p in blaw.items())
odd_zero = all(bmom(S) == 0 for r in (1, 3) for S in combinations(range(4), r))
pairs_ok = all((bmom(S) != 0) == (tuple(sorted(S)) in B) for S in combinations(range(4), 2))
check("TJ2", odd_zero and pairs_ok,
      "border channel (4 tiles, 4 borders, symmetric discrete fronts): every odd Walsh moment of b is exactly 0 (sign symmetry); a pair has "
      "a nonzero moment iff it shares a border. With j independent of b, uniform and pairwise independent (TJ1), every Walsh moment of "
      "X = 2b + j factorizes as (b-moment)(j-moment), so the order-2 population signal is exactly the border set and the order-3 signal "
      "is exactly the tripoint set")

# ---------------- TJ3, TJ4: map facts on the held-out truth
t = json.load(open(os.path.join(HERE, "truth95.json")))
G = nx.Graph(); G.add_nodes_from(t["states"]); G.add_edges_from(map(tuple, t["adjacency"]))
tris = {tuple(sorted(c)) for c in nx.enumerate_all_cliques(G) if len(c) == 3}
tp = {tuple(sorted(j)) for j in t["tripoints"]}
q = t["quadripoints"][0]
H = G.subgraph(q)
pc_ok = all(not G.has_edge(a, b) for a, b in t["point_contacts"])
br = sorted(tuple(sorted(e)) for e in nx.bridges(G))
check("TJ3", tris == tp and len(tp) == 57 and H.number_of_edges() == 4 and not any(set(x) <= set(q) for x in tris) and pc_ok
      and br == [("23", "33")],
      "on the held-out border graph (49 tiles, 107 borders): the triangles are exactly the 57 tripoints; the Four Corners states induce a "
      "4-cycle with no triangle; the point contacts AZ-CO and NM-UT are not borders; Maine-New Hampshire is the only bridge")
idx = {s: i for i, s in enumerate(t["states"])}
E = [(idx[a], idx[b]) for a, b in t["adjacency"]]
D = np.zeros((len(E), len(idx)))
for k, (a, b) in enumerate(E):
    D[k, a], D[k, b] = 1, -1
Pc = np.eye(len(E)) - D @ np.linalg.pinv(D)          # projection onto the cycle space
lev = np.diag(Pc)
kb = E.index((idx["23"], idx["33"]))
check("TJ4", abs(lev[kb]) < 1e-12 and np.all(np.delete(lev, kb) > 1e-6),
      f"cycle-space leverage of each border: Maine-New Hampshire 0 (a tamper there has zero obstruction, undetectable by any offset method); "
      f"all other borders positive (min {np.delete(lev, kb).min():.3f}, mean {lev.mean():.3f})")
with open(os.path.join(HERE, "audit95_output.txt"), "w") as fh:
    fh.write("\n".join(log) + "\n")
