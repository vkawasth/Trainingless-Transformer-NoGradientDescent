#!/usr/bin/env python3
"""Study 101b evaluation (AMEND101.md; run once, per thimble: python3 evaluate101b.py p, then python3 evaluate101b.py summary).
Jacobian sign of Arg on each thimble at every snapshot point (d/dt from the same label in the next snapshot, d/ds from the next label
in the same snapshot), restricted to points whose Arg lies in a deep face; folds = both signs present over a deep face."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "study100_ladder"))
from geom100 import stop_distance, big_face, TWO_PI
wrap = lambda x: (x + np.pi) % TWO_PI - np.pi
if sys.argv[1] != "summary":
    p = int(sys.argv[1]); z = np.load(os.path.join(HERE, f"thimbleB_{p}.npz")); U, L, off = z["U"], z["L"], z["off"]
    cnt = {f: {+1: 0, -1: 0} for f in ("lower", "upper")}; small = 0; tot = 0
    for i in range(len(off) - 2):
        u0, l0 = U[off[i]:off[i + 1]], L[off[i]:off[i + 1]]; u1, l1 = U[off[i + 1]:off[i + 2]], L[off[i + 1]:off[i + 2]]
        o0 = np.argsort(l0); u0, l0 = u0[o0], l0[o0]; o1 = np.argsort(l1); u1, l1 = u1[o1], l1[o1]
        pos = np.searchsorted(l1, l0); pos = np.minimum(pos, len(l1) - 1); match = np.abs(l1[pos] - l0) < 1e-15
        a0 = u0.imag; dt = wrap(u1[pos].imag - a0); ds = wrap(np.roll(a0, -1, 0) - a0)
        det = dt[:, 0] * ds[:, 1] - dt[:, 1] * ds[:, 0]
        pts = a0 % TWO_PI; deep = (stop_distance(pts) >= 0.5) & match; fc = big_face(pts)
        scale = np.median(np.abs(det[match])) if match.any() else 0
        ok = deep & (np.abs(det) > 1e-9 * max(scale, 1e-300)); small += int(np.sum(deep & ~ok)); tot += int(np.sum(deep))
        for f in ("lower", "upper"):
            m = ok & (fc == f); cnt[f][+1] += int(np.sum(det[m] > 0)); cnt[f][-1] += int(np.sum(det[m] < 0))
    json.dump(dict(cnt={f: {str(k): v for k, v in d.items()} for f, d in cnt.items()}, small=small, total=tot), open(os.path.join(HERE, f"jac101b_{p}.json"), "w"))
    print(p, cnt, small, tot)
else:
    R100 = json.load(open(os.path.join(HERE, "..", "study100_ladder", "results100.json"))); F = json.load(open(os.path.join(HERE, "..", "study100_ladder", "prediction100.json")))["flips"]
    P = json.load(open(os.path.join(HERE, "prediction101.json")))["prediction_ranks"]
    g = np.array(R100["grid"]); deep = stop_distance(g) >= 0.5; fc = big_face(g); V = []; log = []
    def say(s): print(s); log.append(s)
    def verdict(n, ok, m): V.append(("PASS " if ok else "FAIL ") + n + ": " + m); say(V[-1])
    cal, nofold, ranks = True, True, []
    for p in range(6):
        J = json.load(open(os.path.join(HERE, f"jac101b_{p}.json"))); d = np.array(R100["degrees"][f"4,{p}"])
        row = []
        for f in ("lower", "upper"):
            plus, minus = J["cnt"][f]["1"], J["cnt"][f]["-1"]; deg = int(np.median(d[deep & (fc == f)]))
            row.append(abs(deg))
            if plus + minus:
                nofold &= (plus == 0 or minus == 0)
                js = 1 if plus > minus else -1; expect = np.sign(deg) * (-1 if F[p] else 1)
                cal &= deg != 0 and js == expect
            else:
                cal &= deg == 0
        ranks.append(tuple(row))
        say(f"thimble {p + 1}: Jacobian signs over the deep faces {J['cnt']}; near-zero excluded {J['small']} of {J['total']}; Study 100 degree (lower, upper) {tuple(row)}")
    verdict("Y0", cal, "(calibration) on each deep face the thimble covers, the Jacobian sign of Arg (with the CI3 flips) equals the sign of the Study 100 degree; faces it does not cover have degree 0")
    verdict("Y1", nofold, "no folds: on each deep face, the Jacobian of Arg has one sign at every thimble point mapping into it, for all six thimbles (to R = 48000)")
    verdict("Y2", nofold and ranks == [tuple(q) for q in P], f"hence rank HW = |degree| on the deep faces (rank lemma), and the ranks {ranks} equal the stalk dimensions of kappa(F_i) {P}")
    open(os.path.join(HERE, "verdicts101b.log"), "w").write("\n".join(V) + "\n"); open(os.path.join(HERE, "evaluate101b_output.txt"), "w").write("\n".join(log) + "\n")
