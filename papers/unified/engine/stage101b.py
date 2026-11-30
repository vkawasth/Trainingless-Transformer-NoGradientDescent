#!/usr/bin/env python3
"""Study 101b (AMEND101.md) transport stage: as stage101.py, but every snapshot is stored at FULL resolution with its labels
(labels are only ever added by refinement, so snapshot i's labels are a subset of snapshot i+1's). Computes NO Jacobian or count.
Saves thimbleB_<p>.npz (concatenated arrays with offsets)."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "study100_ladder"))
from geom100 import c, lg_at, LADDER, PHI
import surface101 as S
store = []
def keep(u, lab): store.append((u.copy(), lab.copy()))
S.resample = lambda u, lab, ns: keep(u, lab) or None          # snapshot hook: record full loop and labels instead of resampling
p = int(sys.argv[1]); k = c.ORDER[p]; t0 = time.time()
lg = lg_at(LADDER[0]); u0 = np.log(np.array(c.CRIT[k], complex)); v = c.VAL[k]
_, u, lab, res = S.transport_with_snapshots(lg, u0, v, LADDER[0] * np.exp(1j * PHI))
store[-1] = (u.copy(), lab.copy()); marks = [len(store)]; resid = [res]
for j in range(1, len(LADDER)):
    sa, sb = LADDER[j - 1] * np.exp(1j * PHI), LADDER[j] * np.exp(1j * PHI)
    _, u, lab, res = S.ray_with_snapshots(lambda s: lg_at(abs(s)), u, lab, sa, sb); store[-1] = (u.copy(), lab.copy()); marks.append(len(store)); resid.append(res)
off = np.cumsum([0] + [len(x[0]) for x in store])
np.savez_compressed(os.path.join(HERE, f"thimbleB_{p}.npz"), U=np.concatenate([x[0] for x in store]), L=np.concatenate([x[1] for x in store]), off=off,
                    marks=np.array(marks), resid=np.array(resid))
msg = f"thimble {p + 1}: {len(store)} full snapshots ({off[-1]} points), marks {marks}, residuals {np.round(np.log10(np.maximum(resid, 1e-300)), 1).tolist()}, {time.time() - t0:.0f} s"
print(msg); open(os.path.join(HERE, "stage101b_output.txt"), "a").write(msg + "\n")
