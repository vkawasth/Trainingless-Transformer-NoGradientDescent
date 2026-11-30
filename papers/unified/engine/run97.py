#!/usr/bin/env python3
"""Study 97 registered run (PREREG97.md): the six candidate objects C' of Study 69/75 in the finite microlocal-sheaf model of the
wrapped category, and their directed category, compared with the coherent side (cat75_aside.json, Study 75 CI1) which Study 76's
signed isomorphism Phi identifies with the thimble algebra. Output: run97_output.txt, verdicts97.log, results97.json."""
import json, os, itertools, time
import numpy as np
from core97 import *
HERE = os.path.dirname(os.path.abspath(__file__))
REF = json.load(open(os.path.join(HERE, "..", "study75_cat", "cat75_aside.json")))
log = []
def say(s):
    print(s, flush=True); log.append(s)
# dP6 in the Study 75 conventions (cat75_aside: V, H, E1, E2, E3 = D5, D4, D3); recorded, not imported, so that no coherent code runs here
V = [(1, 1), (-1, 0), (0, -1), (-1, -1), (1, 0), (0, 1)]
H = np.array([-1, 1, 1, 2, 0, 0]); e = lambda r: np.eye(6, dtype=int)[r]
E1, E2, E3 = e(5), e(4), e(3)
NAMES = ["O_E1(-1)", "O_E2(-1)", "O(-H)", "O(E3-H)", "O", "O(H)"]
SIGMA = -1                                    # fixed by the calibration (pilot97_output.txt)
results = {}
for p in (32003, 65521):
    gf = GF(p); T = Torus(3); t0 = time.time()
    OH = kappa_antinef(T, V, list(H), SIGMA)
    objs = [torsion_cone(OH[0], kappa_antinef(T, V, list(H - E1), SIGMA)[0], gf),
            torsion_cone(OH[0], kappa_antinef(T, V, list(H - E2), SIGMA)[0], gf),
            OH, kappa_antinef(T, V, list(H - E3), SIGMA), kappa_nef(T, V, [0] * 6), kappa_nef(T, V, list(H))]
    cons = [constructible(o[0], gf) for o in objs]
    ext = {}; homs = {}
    for i, j in itertools.product(range(6), repeat=2):
        g, h = ext_shifted(objs[i], objs[j], gf); ext[(i, j)] = g; homs[(i, j)] = h
    # compositions in degree 0 after the Study 75 shifts: F_i = O_E(-1)[-1] for i = 0, 1
    sh = [1, 1, 0, 0, 0, 0]
    def deg(i, j):          # the Ext degree n of rep_i -> rep_j that is Hom^0(F_i, F_j)
        s_i = objs[i][1] - sh[i]; s_j = objs[j][1] - sh[j]; return s_j - s_i
    ranks = {}
    for i, j, k in itertools.combinations(range(6), 3):
        a, b, c = homs[(i, j)], homs[(j, k)], homs[(i, k)]; n1, n2 = deg(i, j), deg(j, k)
        if not (0 <= n1 <= 2 and 0 <= n2 <= 2) or a.reps[n1].shape[1] == 0 or b.reps[n2].shape[1] == 0:
            continue
        M = np.array([c.coords(n1 + n2, cup(a, n1, a.reps[n1][:, x], b, n2, b.reps[n2][:, y], c))
                      for x in range(a.reps[n1].shape[1]) for y in range(b.reps[n2].shape[1])], np.int64)
        ranks[f"{i}{j}{k}"] = gf.rank(M.T) if M.size else 0
    arrows = {}
    for i, k in itertools.combinations(range(6), 2):
        n = deg(i, k); tot = homs[(i, k)].reps[n].shape[1] if 0 <= n <= 2 else 0
        imgs = []
        for j in range(i + 1, k):
            a, b, c = homs[(i, j)], homs[(j, k)], homs[(i, k)]; n1, n2 = deg(i, j), deg(j, k)
            if 0 <= n1 <= 2 and 0 <= n2 <= 2:
                imgs += [c.coords(n, cup(a, n1, a.reps[n1][:, x], b, n2, b.reps[n2][:, y], c))
                         for x in range(a.reps[n1].shape[1]) for y in range(b.reps[n2].shape[1])]
        arrows[f"{i}{k}"] = tot - (gf.rank(np.array(imgs, np.int64).T) if imgs else 0)
    results[p] = dict(constructible=cons, ext={f"{i}{j}": {str(k): v for k, v in g.items()} for (i, j), g in ext.items()},
                      ranks=ranks, arrows=arrows, stalk_dims=[o[0].dims.tolist() for o in objs], shifts=[o[1] for o in objs],
                      time=round(time.time() - t0, 1))
    say(f"prime {p}: computed in {results[p]['time']} s; constructible {cons}")
R = results[32003]; same = all(results[32003][k] == results[65521][k] for k in ("ext", "ranks", "arrows", "constructible"))
say(f"the two primes agree on every Ext dimension, rank and arrow count: {same}")
# ---------------- verdicts
V_ = []
def verdict(name, ok, msg):
    V_.append(("PASS " if ok else "FAIL ") + name + ": " + msg); say(V_[-1])
verdict("R1", all(R["constructible"]) and same, "(calibration) all six objects are constructible for the FLTZ stratification (so lie in Sh_Lambda); "
        "both primes agree")
refext = {f"{i}{j}": {str(k): v for k, v in enumerate(REF["ext"][i][j]) if v} for i in range(6) for j in range(6)}
mism = [(k, R["ext"][k], refext[k]) for k in refext if R["ext"][k] != refext[k]]
verdict("R2", not mism, f"graded Ext table, 36 ordered pairs, every degree, equals Study 75 CI1: {36 - len(mism)}/36 agree" + (f"; mismatches {mism}" if mism else ""))
sh = [1, 1, 0, 0, 0, 0]
deg0 = all(set(int(k) + sh[j] - sh[i] for k in R["ext"][f"{i}{j}"]) <= {0} for i in range(6) for j in range(i + 1, 6))
exc = all(R["ext"][f"{i}{i}"] == {"0": 1} for i in range(6)) and all(not R["ext"][f"{j}{i}"] for i in range(6) for j in range(i + 1, 6))
verdict("R3", deg0 and exc, "exceptional (End = k, no backward Ext) and, with the Study 75 shifts [-1] on F1, F2, every directed Hom in degree 0")
rk_ok = R["ranks"] == REF["ranks"]
verdict("R4", rk_ok, f"composition ranks on all {len(REF['ranks'])} triples with nonzero Homs equal Study 75 CI1 (= the thimble algebra under Study 76's Phi): "
        + ", ".join(f"{k}: {R['ranks'].get(k)}/{v}" for k, v in REF["ranks"].items()))
ar_ok = {k: v for k, v in R["arrows"].items() if v} == {k: v for k, v in REF["arrows"].items() if v}
verdict("R5", ar_ok, "quiver (irreducible morphisms) equals Study 75: " + ", ".join(f"{int(k[0]) + 1}->{int(k[1]) + 1}: {v}" for k, v in R["arrows"].items() if v))
json.dump(dict(results={str(k): v for k, v in results.items()}, names=NAMES, sigma=SIGMA), open(os.path.join(HERE, "results97.json"), "w"), indent=1)
open(os.path.join(HERE, "verdicts97.log"), "w").write("\n".join(V_) + "\n")
open(os.path.join(HERE, "run97_output.txt"), "w").write("\n".join(log) + "\n")
