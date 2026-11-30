#!/usr/bin/env python3
"""Study 100 evaluation (registered; run once after all rungs exist): degree maps per rung, the convergence rule, U1-U4, and the
registered lobe classification U5. Output: evaluate100_output.txt, verdicts100.log, results100.json."""
import os, sys, json, pickle
import numpy as np
from geom100 import *
sys.path.insert(0, os.path.join(HERE, "..", "study98_thimbles"))
from core98 import torus_degree
P = json.load(open(os.path.join(HERE, "prediction100.json"))); pred = [tuple(x) for x in P["prediction"]]
log = []
def say(s): print(s, flush=True); log.append(s)
g = np.stack(np.meshgrid(np.linspace(0, TWO_PI, 80, endpoint=False), np.linspace(0, TWO_PI, 80, endpoint=False)), -1).reshape(-1, 2) + 0.02
deep = stop_distance(g) >= 0.5; fc = big_face(g)
rungs = {}
tr75 = pickle.load(open(os.path.join(HERE, "..", "study75_cat", "transport75.pkl"), "rb"))
rungs[0] = {p: dict(u=(tr75[p]["u"][::-1].copy() if P["flips"][p] else tr75[p]["u"]), resid=0.0, wind=[0, 0]) for p in range(6)}
for k in range(1, len(LADDER)):
    rungs[k] = pickle.load(open(os.path.join(HERE, f"rung_{k}.pkl"), "rb"))
faces, lobes, kag, degmaps = {}, {}, {}, {}
for k in rungs:
    for p in range(6):
        a = np.unwrap(rungs[k][p]["u"].imag, axis=0); step = max(1, len(a) // 3000); d = torus_degree(a[::step], g)
        degmaps[(k, p)] = d
        faces[(k, p)] = tuple(tuple(sorted(set(d[deep & (fc == f)].tolist()))) for f in ("lower", "upper"))
        pts = a % TWO_PI; seg = np.linalg.norm(np.diff(a, axis=0, append=a[:1]), axis=1)
        lob = stop_distance(pts) >= 0.5; lobes[(k, p)] = float(seg[lob].sum() / seg.sum())
        kag[(k, p)] = float(seg[lob & (kagome_distance(pts) < 0.1)].sum() / max(seg[lob].sum(), 1e-300))
    say(f"R = {LADDER[k]:.0f}: deep-face degree sets " + "; ".join(f"T{p + 1} {faces[(k, p)]}" for p in range(6)))
    say(f"          lobe mass (share of Arg arc length >= 0.5 rad from the stop lines) " + ", ".join(f"T{p + 1} {lobes[(k, p)]:.3f}" for p in range(6))
        + "; share of lobe mass within 0.1 of the kagome lines " + ", ".join(f"{kag[(k, p)]:.2f}" for p in range(6)))
V_ = []
def verdict(n, ok, m): V_.append(("PASS " if ok else "FAIL ") + n + ": " + m); say(V_[-1])
u1 = all(rungs[k][p]["resid"] < 1e-6 and np.all(np.abs(rungs[k][p]["wind"]) < 0.01) for k in rungs for p in range(6))
verdict("U1", u1, "(calibration) every transported loop lies on its fibre (residual < 1e-6) with Arg winding (0,0), at every rung")
const = lambda k: all(len(s) == 1 for p in range(6) for s in faces[(k, p)])
Rstar = next((k for k in range(len(LADDER) - 1) if const(k) and all(faces[(k, p)] == faces[(k + 1, p)] for p in range(6))), None)
verdict("U2", Rstar is not None, f"convergence: first rung with all degrees constant on the deep faces and unchanged at the next rung: "
        + (f"R* = {LADDER[Rstar]:.0f}" if Rstar is not None else "none") + f"; constant at rungs {[LADDER[k] for k in rungs if const(k)]}")
if Rstar is not None:
    obs = [(faces[(Rstar, p)][0][0], faces[(Rstar, p)][1][0]) for p in range(6)]
    verdict("U3", [(abs(a), abs(b)) for a, b in obs] == pred, f"|degree| (lower, upper) at R* {[(abs(a), abs(b)) for a, b in obs]} vs prediction {pred}")
    nz = [x for o in obs for x in o if x]
    verdict("U4", len(set(np.sign(nz))) == 1, f"after the CI3 orientation flips, all nonzero degrees at R* have one common sign: {obs}")
else:
    verdict("U3", False, "not evaluated: no R* (U2 failed)"); verdict("U4", False, "not evaluated: no R* (U2 failed)")
L0 = [lobes[(0, p)] for p in range(6)]; LL = [lobes[(len(LADDER) - 1, p)] for p in range(6)]
shrink = all(LL[p] <= 0.5 * L0[p] + 1e-3 for p in range(6))
cls = ("row 1: lobes shrink and degrees stabilize" if Rstar is not None and shrink else
       "row 2: lobes persist but degrees stabilize" if Rstar is not None else
       "row 3: lobes persist and degrees fail" if not shrink else "lobes shrink but degrees fail (not anticipated)")
say(f"U5 (registered classification, not pass/fail): lobe mass R=480 -> R=48000 {[round(x, 3) for x in L0]} -> {[round(x, 3) for x in LL]}; {cls}")
json.dump(dict(faces={f"{k},{p}": v for (k, p), v in faces.items()}, lobes={f"{k},{p}": v for (k, p), v in lobes.items()}, kagome={f"{k},{p}": v for (k, p), v in kag.items()},
               Rstar=Rstar, classification=cls, grid=g.tolist(), degrees={f"{k},{p}": d.tolist() for (k, p), d in degmaps.items()}), open(os.path.join(HERE, "results100.json"), "w"))
open(os.path.join(HERE, "verdicts100.log"), "w").write("\n".join(V_) + "\n"); open(os.path.join(HERE, "evaluate100_output.txt"), "w").write("\n".join(log) + "\n")
