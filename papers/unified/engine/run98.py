#!/usr/bin/env python3
"""Study 98 registered run (PREREG98.md): Arg-degrees of the six actual thimbles on T^2, compared with the stalk Euler
characteristics of kappa(F_i) from Study 97. Output: run98_output.txt, verdicts98.log, results98.json (degree maps)."""
import json, os, pickle
import numpy as np
from core98 import *
log = []
def say(s):
    print(s, flush=True); log.append(s)
P = [tuple(x) for x in json.load(open(os.path.join(HERE, "prediction98.json")))["prediction_lower_upper"]]
tr = pickle.load(open(TP, "rb"))
g = np.stack(np.meshgrid(np.linspace(0, TWO_PI, 80, endpoint=False), np.linspace(0, TWO_PI, 80, endpoint=False)), -1).reshape(-1, 2) + 0.02
deep = line_distance(g) >= 0.5; faces = big_face(g)
degs, face_vals = [], []
for p in range(6):
    loop, w = lifted_arg_loop(tr[p]["u"]); d = torus_degree(loop[::2], g); degs.append(d)
    fv = {f: sorted(set(d[deep & (faces == f)].tolist())) for f in ("lower", "upper")}
    face_vals.append(fv)
    say(f"thimble {p + 1}: degree values on deep lower {fv['lower']}, deep upper {fv['upper']}; all values on the grid {sorted(set(d.tolist()))}")
V = []
def verdict(name, ok, msg):
    V.append(("PASS " if ok else "FAIL ") + name + ": " + msg); say(V[-1])
const = all(len(fv[f]) == 1 for fv in face_vals for f in fv)
verdict("Q1", const, "(calibration) each thimble's degree is constant on the deep interior of each big face (12 thimble-face cases)")
obs = [(fv["lower"][0], fv["upper"][0]) if const else None for fv in face_vals]
ok_id = const and all((abs(o[0]), abs(o[1])) == (abs(q[0]), abs(q[1])) for o, q in zip(obs, P))
ok_sw = const and all((abs(o[1]), abs(o[0])) == (abs(q[0]), abs(q[1])) for o, q in zip(obs, P))
verdict("Q2", ok_id or ok_sw, f"|degree| pattern on the two big faces equals the Study 97 prediction under one labeling of the faces: observed (lower, upper) {obs}; "
        f"predicted |chi| {[(abs(a), abs(b)) for a, b in P]}; identity labeling {ok_id}, swapped labeling {ok_sw}")
# reported, not predicted: signs
if const:
    eps = [np.sign(o[0] * q[0] + o[1] * q[1]) if (q[0] or q[1]) else 0 for o, q in zip(obs, P)]
    say(f"reported: sign of degree relative to chi(kappa F_i) per thimble (0 where both vanish): {eps}")
json.dump(dict(grid=g.tolist(), degrees=[d.tolist() for d in degs], observed=obs, predicted=P), open(os.path.join(HERE, "results98.json"), "w"))
open(os.path.join(HERE, "verdicts98.log"), "w").write("\n".join(V) + "\n")
open(os.path.join(HERE, "run98_output.txt"), "w").write("\n".join(log) + "\n")
