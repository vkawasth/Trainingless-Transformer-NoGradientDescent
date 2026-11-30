#!/usr/bin/env python3
"""Study 100 transport stage (registered procedure): python3 stage_rung100.py k [p] transports the loops of rung k-1 to rung k along the
ray arg s = 0.3 (LADDER[k]); optional p restricts to one thimble (for resuming). Rung 0 = the Study 75 loops at R = 480 with the CI3
orientation flips applied. Computes NO degree. Saves rung_<k>.pkl (merged per thimble) and appends to stages_output.txt."""
import os, sys, pickle, time, json
import numpy as np
from geom100 import *
from ray100 import ray_transport
k = int(sys.argv[1]); only = [int(sys.argv[2])] if len(sys.argv) > 2 else list(range(6))
def load(rung):
    if rung == 0:
        tr = pickle.load(open(os.path.join(HERE, "..", "study75_cat", "transport75.pkl"), "rb"))
        fl = json.load(open(os.path.join(HERE, "prediction100.json")))["flips"]
        return {p: dict(u=(tr[p]["u"][::-1].copy() if fl[p] else tr[p]["u"])) for p in range(6)}
    return pickle.load(open(os.path.join(HERE, f"rung_{rung}.pkl"), "rb"))
prev = load(k - 1); path = os.path.join(HERE, f"rung_{k}.pkl")
cur = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
sa, sb = LADDER[k - 1] * np.exp(1j * PHI), LADDER[k] * np.exp(1j * PHI); lg = lg_at(LADDER[k])
for p in only:
    if p in cur:
        continue
    t0 = time.time(); r = ray_transport(lg, prev[p]["u"], sa, sb); a = np.unwrap(r["u"].imag, axis=0); w = (a[-1] - a[0]) / TWO_PI
    cur[p] = dict(u=r["u"], resid=r["resid"], steps=r["steps"], nref=r["nref"], wind=w.tolist())
    pickle.dump(cur, open(path, "wb"))
    msg = f"rung {k} (R = {LADDER[k]:.0f}) thimble {p + 1}: points {len(r['u'])}, steps {r['steps']}, fibre residual {r['resid']:.1e}, Arg winding {np.round(w, 4).tolist()}, {time.time() - t0:.0f} s"
    print(msg, flush=True); open(os.path.join(HERE, "stages_output.txt"), "a").write(msg + "\n")
