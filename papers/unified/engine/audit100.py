#!/usr/bin/env python3
"""Study 100 audit (before registration; no dP6 degree is computed at any new rung). Checks LD1-LD4.
LD1  for dP6 the compact-edge lines <v_k - v_{k+1}, theta> = pi are the kagome circles theta1 = pi, theta2 = pi, theta1 + theta2 = pi
     (differences of cyclically adjacent rays are again rays), so they cross the deep interiors of both big faces.
LD2  the prediction, registered as INFORMED by Studies 98-99: swapped labeling (Study 99) and the corrected Euler characteristics
     (torsion objects carry the Study 75 shift [-1], chi = +1): (lower, upper) = (0,1), (0,1), (0,1), (0,0), (0,0), (1,0).
LD3  orientation normalization: the Study 75 CI3 rule (reverse a loop when its period is closer to minus its Study 45 class) applied
     to the six loops at R = 480; the flips are recorded and carried along the ray transport.
LD4  pilot of the new ray-transport routine on the P2 mirror of Study 99 (not dP6): from R = 480 to 1500 and 4800 the loops stay on
     the fibre, keep Arg winding (0,0), and their deep-face degrees are unchanged.
"""
import os, sys, json, pickle
import numpy as np
from geom100 import *
from ray100 import ray_transport
sys.path.insert(0, os.path.join(HERE, "..", "study98_thimbles"))
from core98 import torus_degree
log = []
def check(name, ok, msg):
    log.append(("PASS " if ok else "FAIL ") + name + ": " + msg); print(log[-1], flush=True); return ok
cyc = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]
diffs = {tuple(np.subtract(cyc[(k + 1) % 6], cyc[k]).tolist()) for k in range(6)}
g = np.stack(np.meshgrid(np.linspace(0, TWO_PI, 80, endpoint=False), np.linspace(0, TWO_PI, 80, endpoint=False)), -1).reshape(-1, 2) + 0.02
deep = stop_distance(g) >= 0.5; fc = big_face(g); onk = kagome_distance(g) < 0.05
check("LD1", diffs == set(cyc) and (deep & onk & (fc == "lower")).any() and (deep & onk & (fc == "upper")).any(),
      "differences of adjacent dP6 rays are the six rays, so the compact-edge lines are the kagome circles at pi; they cross both deep faces")
p98 = json.load(open(os.path.join(HERE, "..", "study98_thimbles", "prediction98.json")))["prediction_lower_upper"]
corr = [(abs(a), abs(b)) if i < 2 else (a, b) for i, (a, b) in enumerate(p98)]          # torsion: chi of O_E(-1)[-1] = +1
pred = [(b, a) for a, b in corr]                                                         # swapped labeling (Study 99)
check("LD2", pred == [(0, 1), (0, 1), (0, 1), (0, 0), (0, 0), (1, 0)], f"prediction (lower, upper) under the swapped labeling with corrected chi: {pred}")
s4 = c.S4(); T = c.Torus(s4["wa"], s4["wb"], s4["PUN"]); tr = pickle.load(open(os.path.join(HERE, "..", "study75_cat", "transport75.pkl"), "rb"))
flips = []
for p in range(6):
    per = tr[p]["z"][-1] - tr[p]["z"][0]; lamv = T.vec(s4["lam"][p]); flips.append(bool(abs(per + lamv) < abs(per - lamv)))
check("LD3", len(flips) == 6, f"CI3 orientation flips at R = 480 (True = reverse the stored loop): {flips}")
# LD4: P2 pilot
sys.path.insert(0, os.path.join(HERE, "..", "study99_p2sign"))
import geom99 as G9
from transport99 import LG
t99 = pickle.load(open(os.path.join(HERE, "..", "study99_p2sign", "transport99.pkl"), "rb"))
deep9 = G9.line_distance(g) >= 0.5; fc9 = G9.big_face(g)
def faces(loop):
    d = torus_degree(loop[:: max(1, len(loop) // 3000)], g); return tuple(tuple(sorted(set(d[deep9 & (fc9 == k)].tolist()))) for k in ("lower", "upper"))
ok = True; rec = []
for p in range(3):
    u = t99[p]["u"]; base = faces(np.unwrap(u.imag, axis=0)); sa = G9.S0; row = [base]
    for R in (1500.0, 4800.0):
        sb = R * np.exp(1j * G9.PHI); lg = LG(G9.A, G9.V, sb); r = ray_transport(lg, u, sa, sb); u, sa = r["u"], sb
        a = np.unwrap(u.imag, axis=0); w = (a[-1] - a[0]) / TWO_PI
        ok &= r["resid"] < 1e-6 and np.all(np.abs(w) < 0.01); f = faces(a); ok &= f == base; row.append(f)
    rec.append(row)
check("LD4", ok, f"P2 pilot: deep-face degree sets at R = 480, 1500, 4800 per thimble {rec}; residuals < 1e-6, windings (0,0)")
json.dump(dict(prediction=pred, flips=flips), open(os.path.join(HERE, "prediction100.json"), "w"))
open(os.path.join(HERE, "audit100_output.txt"), "w").write("\n".join(log) + "\n")
