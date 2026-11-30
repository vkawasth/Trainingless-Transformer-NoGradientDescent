#!/usr/bin/env python3
"""Study 98 theorem audit (before registration; no thimble degree is computed here). Checks TH1-TH4.
TH1  degree = winding: for smooth maps of the closed disk to R^2 with known preimage counts (z -> z^2 shifted, a fold map, an
     orientation-reversing map), the winding number of the boundary image around a point equals the signed preimage count.
TH2  the torus degree: summing windings over lattice translates gives the degree on R^2 / 2 pi Z^2 (checked on a disk whose image
     covers a fundamental domain twice with known multiplicity, and on a translate-invariance test).
TH3  forced data fact: each of the six vanishing cycles has Arg winding (0, 0) (it bounds the thimble disk, so its Arg image is
     null-homologous in T^2); this is what makes the lift, hence the degree, well defined.
TH4  the prediction from Study 97 (results97.json): on the deep interior of each big face the stalk Euler characteristic
     (-1)^shift dim of kappa(F_i); the deep-interior sample set (margin 0.5 rad from the six lines) is non-empty in both faces.
"""
import json, os, pickle
import numpy as np
from core98 import *
log = []
def check(name, ok, msg):
    log.append(("PASS " if ok else "FAIL ") + name + ": " + msg); print(log[-1]); return ok
rng = np.random.default_rng(98)
t = np.linspace(0, TWO_PI, 4001)[:-1]; circ = np.stack([np.cos(t), np.sin(t)], 1)
def count_preimages(f, p, n=700):
    """signed count of preimages of p under f on the unit disk, by a fine grid and local Jacobian signs (Newton refinement)"""
    from scipy.optimize import fsolve
    sols = []
    for z0 in rng.uniform(-1, 1, (n, 2)):
        if np.hypot(*z0) > 1: continue
        z, info, ier, _ = fsolve(lambda z: f(z[None])[0] - p, z0, full_output=True)
        if ier == 1 and np.hypot(*z) < 1 - 1e-6 and np.linalg.norm(f(z[None])[0] - p) < 1e-10:
            if not any(np.linalg.norm(z - s) < 1e-6 for s in sols): sols.append(z)
    sgn = 0
    for z in sols:
        h = 1e-6; J = np.column_stack([(f((z + h * e)[None])[0] - f((z - h * e)[None])[0]) / (2 * h) for e in np.eye(2)])
        sgn += int(np.sign(np.linalg.det(J)))
    return sgn
maps = {"z^2 + c": lambda z: np.stack([z[:, 0] ** 2 - z[:, 1] ** 2 + 0.1, 2 * z[:, 0] * z[:, 1] + 0.05], 1),
        "fold": lambda z: np.stack([z[:, 0] ** 2 + 0.3 * z[:, 1], z[:, 1]], 1),
        "reflection": lambda z: np.stack([z[:, 0], -z[:, 1]], 1) * 2}
ok = True; rec = []
for name, f in maps.items():
    for p in rng.uniform(-0.6, 0.6, (4, 2)):
        w = winding(f(circ), p[None])[0]; c = count_preimages(f, p); ok &= w == c; rec.append((name, w, c))
check("TH1", ok, f"winding of the boundary image = signed preimage count for 12 random points on three disk maps (z^2 + c, a fold, a reflection): {sorted(set((n, w) for n, w, c in rec))}")
# TH2: a disk whose lifted image covers [0, 2pi]^2 once (scaled square) and a loop going around twice
sq = np.concatenate([np.stack([np.linspace(-0.1, 6.4, 500), np.full(500, -0.1)], 1), np.stack([np.full(500, 6.4), np.linspace(-0.1, 6.4, 500)], 1),
                     np.stack([np.linspace(6.4, -0.1, 500), np.full(500, 6.4)], 1), np.stack([np.full(500, -0.1), np.linspace(6.4, -0.1, 500)], 1)])
pts = rng.uniform(0, TWO_PI, (200, 2)); d1 = torus_degree(sq, pts)
d2 = torus_degree(np.concatenate([sq, sq]), pts)
d3 = torus_degree(sq + TWO_PI * np.array([3, -2]), pts)
inside_overlap = (pts[:, 0] < 0.2) | (pts[:, 0] > TWO_PI - 0.2) | (pts[:, 1] < 0.2) | (pts[:, 1] > TWO_PI - 0.2)
ok2 = np.all(d1[~inside_overlap] == 1) and np.all(d2[~inside_overlap] == 2) and np.array_equal(d1, d3)
check("TH2", ok2, "a square of side 6.5 rad (slightly more than one fundamental domain) has torus degree 1 away from its 0.2 rad overlap strips, its double "
      "traversal degree 2, and a lattice translate of the loop gives the same degrees")
tr = pickle.load(open(TP, "rb")); W = [lifted_arg_loop(tr[p]["u"])[1] for p in range(6)]
check("TH3", all(np.all(np.abs(w) < 0.01) for w in W), f"Arg winding of the six vanishing cycles: {[np.round(w, 4).tolist() for w in W]} (all (0, 0) to 1e-2: null-homologous, as boundaries of disks)")
R97 = json.load(open(os.path.join(HERE, "..", "study97_wrapped", "results97.json")))["results"]["32003"]
import sys; sys.path.insert(0, os.path.join(HERE, "..", "study97_wrapped"))
from core97 import Torus, barycenter
T = Torus(3); pred = []
for i in range(6):
    dims = R97["stalk_dims"][i]; s = R97["shifts"][i]; chi = {}
    for k, c in enumerate(T.cells):
        if c[0] in ("L", "U"):
            b = barycenter(c) / 3; face = "lower" if (b[0] % 1) + (b[1] % 1) < 1 else "upper"
            chi.setdefault(face, set()).add((-1) ** s * dims[k])
    pred.append({f: sorted(v) for f, v in chi.items()})
const = all(len(v) == 1 for p in pred for v in p.values())
P = [(p["lower"][0], p["upper"][0]) for p in pred]
g = np.stack(np.meshgrid(np.linspace(0, TWO_PI, 80, endpoint=False), np.linspace(0, TWO_PI, 80, endpoint=False)), -1).reshape(-1, 2) + 0.02
deep = line_distance(g) >= 0.5; faces = big_face(g)
nl, nu = int(np.sum(deep & (faces == "lower"))), int(np.sum(deep & (faces == "upper")))
check("TH4", const and nl > 0 and nu > 0, f"stalk Euler characteristics of kappa(F_i) are constant on each big face, (lower, upper) = {P}; deep-interior samples (80 x 80 grid, "
      f"margin 0.5 rad): {nl} lower, {nu} upper")
json.dump(dict(prediction_lower_upper=P), open(os.path.join(HERE, "prediction98.json"), "w"))
open(os.path.join(HERE, "audit98_output.txt"), "w").write("\n".join(log) + "\n")
