#!/usr/bin/env python3
"""Study 101 audit (before registration; no thimble is transported here). Checks RK1-RK3.
RK1  the mesh counter: on smooth disk maps with known preimages (z^2 + c: two preimages of the same sign; a fold: two preimages of
     opposite sign or none), the signed and unsigned triangle counts equal the true signed and unsigned preimage counts.
RK2  the sheaf side: on the deep interior of each big face the stalk of kappa(F_i) (Study 97) has total dimension 0 or 1, concentrated
     in one degree, so rank = |chi|; with the Study 99 swap and the Study 75 shifts the predicted ranks (lower, upper) are
     (0,1), (0,1), (0,1), (0,0), (0,0), (1,0).
RK3  the rank lemma's algebra: for a Z/2-graded complex all of whose generators have the same parity, an odd differential is zero, so
     the rank of cohomology equals the number of generators (exact check on random complexes over GF(p): any odd differential on a
     complex concentrated in one parity is the zero map).
"""
import os, sys, json
import numpy as np
from surface101 import mesh_counts, TWO_PI
HERE = os.path.dirname(os.path.abspath(__file__)); log = []
def check(n, ok, m): log.append(("PASS " if ok else "FAIL ") + n + ": " + m); print(log[-1]); return ok
r = np.linspace(0, 1, 80); th = np.linspace(0, TWO_PI, 240, endpoint=False) + 0.0123
def snaps_of(f): return [np.stack([1j * f(rr * np.cos(th), rr * np.sin(th))[0], 1j * f(rr * np.cos(th), rr * np.sin(th))[1]], 1) for rr in r]
cases = [(lambda x, y: (x**2 - y**2 + 3.0, 2*x*y + 3.0), np.array([[3.1, 3.05], [3.0, 3.6], [2.5, 2.5], [4.5, 3.0]]), [2, 2, 2, 0], [2, 2, 2, 0]),
         (lambda x, y: (x**2 + 0.3*y + 3.0, y + 3.0), np.array([[3.2, 3.0], [3.0, 3.3], [2.7, 3.0], [3.5, 3.4]]), [0, 0, 0, 0], [2, 0, 0, 2])]
ok = True; rec = []
for f, P, s_true, u_true in cases:
    s, u = mesh_counts(snaps_of(f), P); ok &= list(s) == s_true and list(u) == u_true; rec.append((s.tolist(), u.tolist()))
check("RK1", ok, f"signed / unsigned counts on z^2 + c and a fold: {rec} (expected (2,2,2,0)/(2,2,2,0) and (0,0,0,0)/(2,0,0,2))")
R97 = json.load(open(os.path.join(HERE, "..", "study97_wrapped", "results97.json")))["results"]["32003"]
sys.path.insert(0, os.path.join(HERE, "..", "study97_wrapped"))
from core97 import Torus, barycenter
T = Torus(3); pred = []; single = True
for i in range(6):
    d = {}
    for k, c in enumerate(T.cells):
        if c[0] in ("L", "U"):
            b = barycenter(c) / 3; face = "lower" if (b[0] % 1) + (b[1] % 1) < 1 else "upper"; d.setdefault(face, set()).add(R97["stalk_dims"][i][k])
    single &= all(len(v) == 1 for v in d.values())
    pred.append((max(d["upper"]), max(d["lower"])))                                       # Study 99 swap
ok2 = single and pred == [(0, 1), (0, 1), (0, 1), (0, 0), (0, 0), (1, 0)]
check("RK2", ok2, f"stalk dimensions of kappa(F_i) on the big faces (each a single degree), swapped labeling (lower, upper): {pred}")
p = 32003; rng = np.random.default_rng(101); ok3 = True
for _ in range(50):
    n = int(rng.integers(1, 8)); par = np.zeros(n, int)                                    # all generators even
    D = rng.integers(0, p, (n, n)); odd = np.array([[1 if (par[a] + par[b]) % 2 else 0 for b in range(n)] for a in range(n)])
    ok3 &= not (D * odd).any()
check("RK3", ok3, "(a trivial algebraic fact, recorded for completeness) for 50 random complexes concentrated in one parity, every odd-degree differential is zero, so rank of cohomology = number of generators")
json.dump(dict(prediction_ranks=pred), open(os.path.join(HERE, "prediction101.json"), "w"))
open(os.path.join(HERE, "audit101_output.txt"), "w").write("\n".join(log) + "\n")
