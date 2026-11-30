#!/usr/bin/env python3
"""Study 101 evaluation (registered; run once): signed and unsigned preimage counts of the six thimble surfaces over the deep faces,
the calibrations, the rank test, and the thin-face diagnostic. Output: evaluate101_output.txt, verdicts101.log, results101.json."""
import os, sys, json, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "study100_ladder"))
from geom100 import stop_distance, big_face, TWO_PI, LADDER
from surface101 import mesh_counts
P = json.load(open(os.path.join(HERE, "prediction101.json")))["prediction_ranks"]
R100 = json.load(open(os.path.join(HERE, "..", "study100_ladder", "results100.json")))
F100 = json.load(open(os.path.join(HERE, "..", "study100_ladder", "prediction100.json")))["flips"]
tr75 = pickle.load(open(os.path.join(HERE, "..", "study75_cat", "transport75.pkl"), "rb"))
g = np.array(R100["grid"]); deep = stop_distance(g) >= 0.5; fc = big_face(g); log = []
def say(s): print(s, flush=True); log.append(s)
V = []
def verdict(n, ok, m): V.append(("PASS " if ok else "FAIL ") + n + ": " + m); say(V[-1])
out = {}; cal_loop, cal_deg, rank_ok, pattern = [], [], [], []
for p in range(6):
    z = np.load(os.path.join(HERE, f"thimble_{p}.npz")); snaps, marks = z["snaps"], z["marks"]
    # calibration a: the loop at R = 480 reproduces Study 75's (Arg images within 1e-2 rad, both directions)
    A = z["loop480"].imag % TWO_PI; B = tr75[p]["u"].imag % TWO_PI
    def hd(X, Y):
        d = np.full(len(X), np.inf)
        for j in range(0, len(Y), 2000):
            D = np.abs(((X[:, None, :] - Y[None, j:j + 2000, :]) + np.pi) % TWO_PI - np.pi).max(2); d = np.minimum(d, D.min(1))
        return d.max()
    h = max(hd(A[::5], B), hd(B[::5], A)); cal_loop.append(h)
    s48, u48 = mesh_counts(list(snaps[: marks[-1]]), g); s15, u15 = mesh_counts(list(snaps[: marks[1]]), g)
    d100 = np.array(R100["degrees"][f"1,{p}"])                                            # Study 100 degree at R = 1500 (flipped loops)
    agree = np.mean(np.abs(s15[deep]) == np.abs(d100[deep])); cal_deg.append(agree)
    ok = bool(np.all(u48[deep] == np.abs(s48[deep])) and np.all(np.abs(s48[deep]) <= 1)); rank_ok.append(ok)
    pat = tuple(int(np.median(u48[deep & (fc == f)])) for f in ("lower", "upper")); pattern.append(pat)
    folds = int(np.sum(u48[deep] != np.abs(s48[deep])))
    say(f"thimble {p + 1}: loop at 480 vs Study 75 Hausdorff {h:.1e} rad; |signed| = |Study 100 degree| on {agree:.4f} of deep points; "
        f"at R = 48000 deep points with unsigned != |signed| (folds): {folds}; max unsigned {int(u48[deep].max())}; median unsigned (lower, upper) {pat}")
    out[p] = dict(signed48=s48.tolist(), unsigned48=u48.tolist(), signed15=s15.tolist(), unsigned15=u15.tolist())
verdict("X0", all(h < 1e-2 for h in cal_loop) and all(a >= 0.995 for a in cal_deg),
        f"(calibration) re-transported loops reproduce Study 75 (max Hausdorff {max(cal_loop):.1e} rad) and mesh degrees reproduce Study 100's on >= 99.5% of deep points (min {min(cal_deg):.4f})")
verdict("X1", all(rank_ok), "on every deep-face grid point, every thimble (to R = 48000) has unsigned count = |signed count| <= 1: all intersection points of one sign, so rank HW = |degree| (rank lemma)")
verdict("X2", [tuple(int(x) for x in q) for q in pattern] == [tuple(q) for q in P], f"ranks (lower, upper) {pattern} equal the stalk dimensions of kappa(F_i) {P}")
# thin faces (registered diagnostic, not pass/fail): share of thin-face grid points whose Study 100 degree is unchanged from R = 15000 to 48000
thin = ~deep; diag = []
for p in range(6):
    a, b = np.array(R100["degrees"][f"3,{p}"]), np.array(R100["degrees"][f"4,{p}"]); diag.append(float(np.mean(a[thin] == b[thin])))
say("X3 (registered diagnostic): share of thin-face grid points whose degree is unchanged from R = 15000 to 48000, per thimble: " + ", ".join(f"{x:.3f}" for x in diag)
    + "; thin faces carry the thimble ends, so end avoidance (lem:degwrap) is not expected there")
json.dump(dict(per_thimble={str(k): v for k, v in out.items()}, cal_loop=cal_loop, cal_deg=cal_deg, pattern=pattern, thin_stability=diag), open(os.path.join(HERE, "results101.json"), "w"))
open(os.path.join(HERE, "verdicts101.log"), "w").write("\n".join(V) + "\n"); open(os.path.join(HERE, "evaluate101_output.txt"), "w").write("\n".join(log) + "\n")
