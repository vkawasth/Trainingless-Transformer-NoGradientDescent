#!/usr/bin/env python3
"""Study 99 stage 2 (registered evaluation, run once): Arg-degree maps of the three P2 thimbles (core98 method), the registered
checks S1-S3, verdicts99.log, results99.json."""
import json, os, pickle, sys
import numpy as np
from geom99 import *
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "study98_thimbles"))
from core98 import torus_degree
P = json.load(open(os.path.join(HERE, "prediction99.json"))); ID = {int(a): [tuple(x) for x in v] for a, v in P["identity"].items()}
SW = {int(a): [tuple(x) for x in v] for a, v in P["swap"].items()}
tr = pickle.load(open(os.path.join(HERE, "transport99.pkl"), "rb")); log = []
def say(s): print(s, flush=True); log.append(s)
g = np.stack(np.meshgrid(np.linspace(0, TWO_PI, 80, endpoint=False), np.linspace(0, TWO_PI, 80, endpoint=False)), -1).reshape(-1, 2) + 0.02
deep = line_distance(g) >= 0.5; fc = big_face(g); degs, fv = [], []
for pos in range(3):
    loop = np.unwrap(tr[pos]["u"].imag, axis=0); step = max(1, len(loop) // 3000)
    d = torus_degree(loop[::step], g); degs.append(d)
    f = {k: sorted(set(d[deep & (fc == k)].tolist())) for k in ("lower", "upper")}; fv.append(f)
    say(f"thimble {pos + 1}: deep lower {f['lower']}, deep upper {f['upper']}; all values {sorted(set(d.tolist()))}")
V_ = []
def verdict(name, ok, msg): V_.append(("PASS " if ok else "FAIL ") + name + ": " + msg); say(V_[-1])
tr_ok = all(abs(tr[p]["resid"]) < 1e-6 and np.all(np.abs(tr[p]["wind"]) < 0.01) for p in range(3))
verdict("S1", tr_ok, "(calibration) the three transported loops lie on the fibre (residual < 1e-6) and have Arg winding (0, 0)")
const = all(len(f[k]) == 1 for f in fv for k in f)
verdict("S2", const, "(calibration) each thimble's degree is constant on the deep interior of each big face")
obs = [(abs(f["lower"][0]), abs(f["upper"][0])) for f in fv] if const else None
rot = [obs[r:] + obs[:r] for r in range(3)] if const else []
m_id = sorted({a for a, s in ID.items() for o in rot if o == s}); m_sw = sorted({a for a, s in SW.items() for o in rot if o == s})
decided = "identity" if m_id and not m_sw else "swap" if m_sw and not m_id else None
verdict("S3", const and decided is not None, f"the ordered |degree| sequence {obs} (positions by increasing arg(v - s0), up to cyclic rotation) equals the sequence of "
        f"(O(a), O(a+1), O(a+2)) under exactly one labeling: identity matches a = {m_id}, swap matches a = {m_sw} -> {decided}")
json.dump(dict(grid=g.tolist(), degrees=[d.tolist() for d in degs], observed=obs, identity=m_id, swap=m_sw, decided=decided), open(os.path.join(HERE, "results99.json"), "w"))
open(os.path.join(HERE, "verdicts99.log"), "w").write("\n".join(V_) + "\n"); open(os.path.join(HERE, "stage2_output.txt"), "w").write("\n".join(log) + "\n")
