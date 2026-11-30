#!/usr/bin/env python3
"""Study 97 calibration (before registration; NOT dP6): fixes the sign sigma of the closed (anti-nef) polytopes and checks the
torsion-cone construction, on P2, P1xP1 and F1 (P2 blown up at one point). Every Ext group of every pair, in every degree, is
compared with the coherent side (toric line-bundle cohomology; Study 75 formulas for O_E(-1)). Output pilot97_output.txt."""
import sys, time, itertools
import numpy as np
from core97 import *
gf = GF(32003); T = Torus(3); log = []
def say(s):
    print(s, flush=True); log.append(s)
def build(rays, spec, sigma):
    kind, x = spec
    if kind == "nef":
        return kappa_nef(T, rays, x)
    if kind == "anti":
        return kappa_antinef(T, rays, x, sigma)
    A = kappa_antinef(T, rays, x[0], sigma)[0]; B = kappa_antinef(T, rays, x[1], sigma)[0]
    return torsion_cone(A, B, gf)
def run(name, rays, objs, sigma):
    built = [build(rays, o[1], sigma) for o in objs]; bad = []
    for (i, (ni, si, ci)), (j, (nj, sj, cj)) in itertools.product(enumerate(objs), repeat=2):
        e, _ = ext_shifted(built[i], built[j], gf)
        # sheaf object X[s] vs coherent X: our torsion object K[1] is O_E(-1) itself (cone), so compare Hom^d directly
        ref = coherent_ext(rays, ci, cj)
        if e != ref:
            bad.append((ni, nj, e, ref))
    say(f"{name}, sigma = {sigma}: {len(objs)} objects, {len(objs) ** 2} ordered pairs, mismatches {len(bad)}" + ("" if not bad else f"; first {bad[:3]}"))
    return not bad
t0 = time.time()
P2 = [(1, 0), (0, 1), (-1, -1)]
objs = [(f"O({a})", ("nef", [a, 0, 0]) if a >= 0 else ("anti", [-a, 0, 0]), ("line", [a, 0, 0])) for a in range(-2, 3)]
for s in (1, -1):
    run("P2 O(a), a = -2..2", P2, objs, s)
Q = [(1, 0), (0, 1), (-1, 0), (0, -1)]
ab = [(0, 0), (1, 0), (0, 1), (1, 1), (-1, 0), (0, -1), (-1, -1)]
objs = [(f"O({a},{b})", ("nef", [a, b, 0, 0]) if a >= 0 and b >= 0 else ("anti", [-a, -b, 0, 0]), ("line", [a, b, 0, 0])) for a, b in ab]
for s in (1, -1):
    run("P1xP1 O(a,b), nef and anti-nef", Q, objs, s)
F1 = [(1, 0), (1, 1), (0, 1), (-1, -1)]          # E = D_1 (ray (1,1)), H = D_3, H - E ~ D_0
e = lambda r: list(np.eye(4, dtype=int)[r])
neg = lambda v: [-x for x in v]
objs = [("O_E(-1)", ("tors", (e(3), e(0))), ("tors", 1)), ("O(-H)", ("anti", e(3)), ("line", neg(e(3)))),
        ("O(E-H)", ("anti", e(0)), ("line", neg(e(0)))), ("O", ("nef", [0] * 4), ("line", [0] * 4)),
        ("O(H-E)", ("nef", e(0)), ("line", e(0))), ("O(H)", ("nef", e(3)), ("line", e(3)))]
run("F1 with the torsion object O_E(-1) = cone(O(-H) -> O(E-H))", F1, objs, -1)
say(f"time {time.time() - t0:.0f} s")
open("pilot97_output.txt", "w").write("\n".join(log) + "\n")
