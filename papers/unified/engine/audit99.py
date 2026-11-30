#!/usr/bin/env python3
"""Study 99 theorem audit (before registration; no thimble is transported here). Checks SG1-SG4.
SG1  the three critical points of W = a1 x + a2 y + a3/(xy) are exact (gradient and value residuals at machine precision), with
     values 3 c, c^3 = a1 a2 a3, and are nondegenerate.
SG2  the prediction from Study 97's model (core97, P2 rays, sigma = -1): the stalk Euler characteristics of kappa(O(k)) on the two
     big faces are (k(k+1)/2, k(k-1)/2) for k >= 1, (0, 0) for k = 0 and (|k|(|k|-1)/2, |k|(|k|+1)/2) for k <= -1, for k = -3..3.
SG3  discriminating power: ordered |chi| sequences of (O(a), O(a+1), O(a+2)) under the identity labeling never coincide with any
     under the swapped labeling (dev run 1 tested unordered multisets with a single a and missed that identity(a) = swap(-2-a) as
     multisets, so the unordered test cannot decide; kept as audit99_output_dev1.txt).
SG4  the deep-face sample set (80 x 80 grid, margin 0.5 rad from the three lines <v_k, theta> = 0.3) is non-empty on both faces.
"""
import os, sys, json
import numpy as np
from geom99 import *
from transport99 import LG
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "study97_wrapped"))
from core97 import Torus, GF, kappa_nef, kappa_antinef, barycenter
log = []
def check(name, ok, msg):
    log.append(("PASS " if ok else "FAIL ") + name + ": " + msg); print(log[-1]); return ok
lg = LG(A, V, S0); crit = critical(); c3 = np.prod(A)
ok = all(abs(lg.grad(u0[None])).max() < 1e-12 and abs(lg.W(u0[None])[0] - v) < 1e-12 and abs((v / 3) ** 3 - c3) < 1e-12
         and abs(np.linalg.det(lg.hess(u0))) > 1e-6 for u0, v in crit)
check("SG1", ok, f"critical values {[np.round(v, 6) for _, v in crit]}, residuals < 1e-12, (v/3)^3 = a1 a2 a3, Hessians nondegenerate")
T = Torus(3); P2 = V
def pattern(k):
    rep, s = (kappa_nef(T, P2, [k, 0, 0]) if k >= 0 else kappa_antinef(T, P2, [-k, 0, 0], -1))
    out = {}
    for n, c in enumerate(T.cells):
        if c[0] in ("L", "U"):
            b = barycenter(c) / 3; f = "lower" if (b[0] % 1) + (b[1] % 1) < 1 else "upper"; out.setdefault(f, set()).add((-1) ** s * int(rep.dims[n]))
    assert all(len(v) == 1 for v in out.values())
    return (out["lower"].pop(), out["upper"].pop())
pats = {k: pattern(k) for k in range(-3, 4)}
closed = {k: ((k * (k + 1) // 2, k * (k - 1) // 2) if k > 0 else (0, 0) if k == 0 else (-k * (-k - 1) // 2, -k * (-k + 1) // 2)) for k in range(-3, 4)}
check("SG2", pats == closed, f"kappa(O(k)) stalk chi (lower, upper), k = -3..3: {pats}")
pats.update({k: closed_k for k, closed_k in ((k, ((k * (k + 1) // 2, k * (k - 1) // 2) if k > 0 else (0, 0) if k == 0 else (-k * (-k - 1) // 2, -k * (-k + 1) // 2))) for k in range(-7, 8)) if k not in pats})
def seq(a, swap):
    """|chi| patterns along the ordered collection (O(a), O(a+1), O(a+2)); swap exchanges the faces"""
    return [((abs(pats[k][1]), abs(pats[k][0])) if swap else (abs(pats[k][0]), abs(pats[k][1]))) for k in (a, a + 1, a + 2)]
ID = {a: seq(a, False) for a in range(-5, 4)}; SW = {a: seq(a, True) for a in range(-5, 4)}
clash = [(a, b) for a in ID for b in SW if ID[a] == SW[b]]
unordered_clash = [(a, b) for a in ID for b in SW if sorted(ID[a]) == sorted(SW[b])]
allp = dict(identity=ID, swap=SW)
check("SG3", not clash and len(unordered_clash) > 0, f"ORDERED |chi| sequences along (O(a), O(a+1), O(a+2)), a = -5..3, under the identity labeling never equal any "
      f"under the swapped labeling (swap reverses the direction of k: swap(O(k)) = pattern of O(-k)); as unordered multisets they do clash "
      f"({len(unordered_clash)} pairs, e.g. {unordered_clash[:3]}), so the order of the thimbles (Study 45 convention: increasing arg(v - s0)) is "
      f"what makes the test decisive. Cyclic rotations of an identity sequence are identity sequences (helix, S = - (x) O(-3)[2])")
g = np.stack(np.meshgrid(np.linspace(0, TWO_PI, 80, endpoint=False), np.linspace(0, TWO_PI, 80, endpoint=False)), -1).reshape(-1, 2) + 0.02
deep = line_distance(g) >= 0.5; fc = big_face(g)
check("SG4", (deep & (fc == "lower")).sum() > 0 and (deep & (fc == "upper")).sum() > 0, f"deep samples: lower {(deep & (fc == 'lower')).sum()}, upper {(deep & (fc == 'upper')).sum()}")
json.dump(dict(patterns={str(k): v for k, v in pats.items()}, identity={str(a): v for a, v in ID.items()}, swap={str(a): v for a, v in SW.items()}), open(os.path.join(HERE, "prediction99.json"), "w"))
open(os.path.join(HERE, "audit99_output.txt"), "w").write("\n".join(log) + "\n")
