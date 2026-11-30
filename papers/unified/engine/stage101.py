#!/usr/bin/env python3
"""Study 101 transport stage (registered procedure): python3 stage101.py p  builds thimble p (0..5) as a surface: Morse circle ->
base fibre R = 480 (straight path, Study 75 setting), then along the ray to 1500, 4800, 15000, 48000, storing resampled snapshots
(400 points each). Saves thimble_<p>.npz. Computes NO counts."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "study100_ladder"))
from geom100 import c, lg_at, LADDER, PHI
from surface101 import transport_with_snapshots, ray_with_snapshots
p = int(sys.argv[1]); k = c.ORDER[p]; t0 = time.time()
lg = lg_at(LADDER[0]); u0 = np.log(np.array(c.CRIT[k], complex)); v = c.VAL[k]
snaps, u, lab, res = transport_with_snapshots(lg, u0, v, LADDER[0] * np.exp(1j * PHI))
marks = [len(snaps)]; resid = [res]; loops = {0: u.copy()}
for j in range(1, len(LADDER)):
    sa, sb = LADDER[j - 1] * np.exp(1j * PHI), LADDER[j] * np.exp(1j * PHI)
    sn, u, lab, res = ray_with_snapshots(lambda s: lg_at(abs(s)), u, lab, sa, sb); snaps += sn; marks.append(len(snaps)); resid.append(res); loops[j] = u.copy()
np.savez_compressed(os.path.join(HERE, f"thimble_{p}.npz"), snaps=np.array(snaps), marks=np.array(marks), resid=np.array(resid),
                    loop480=loops[0])
msg = f"thimble {p + 1}: {len(snaps)} snapshots, marks at the rungs {marks}, fibre residuals {np.round(np.log10(np.maximum(resid, 1e-300)), 1).tolist()} (log10), {time.time() - t0:.0f} s"
print(msg); open(os.path.join(HERE, "stage101_output.txt"), "a").write(msg + "\n")
