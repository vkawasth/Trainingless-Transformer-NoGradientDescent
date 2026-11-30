#!/usr/bin/env python3
"""Study 99 stage 1 (registered procedure): transport the three vanishing cycles of the P2 mirror to the base fibre W = s0 and save
them (transport99.pkl). Computes NO degree. Order: positions 1..3 by increasing arg(v - s0) (the Study 45 convention)."""
import pickle, time, numpy as np
from geom99 import *
from transport99 import LG
lg = LG(A, V, S0); crit = critical()
order = sorted(range(3), key=lambda k: np.angle(crit[k][1] - S0))
out = {}
for pos, k in enumerate(order):
    t0 = time.time(); r = lg.transport(*crit[k]); u = r["u"]
    wind = (np.unwrap(u.imag, axis=0)[-1] - np.unwrap(u.imag, axis=0)[0]) / TWO_PI
    out[pos] = dict(u=u, value=crit[k][1], resid=r["resid"], steps=r["steps"], nref=r["nref"], wind=wind)
    print(f"position {pos + 1}: critical value {np.round(crit[k][1], 6)}, points {len(u)}, steps {r['steps']}, fibre residual {r['resid']:.1e}, "
          f"Arg winding {np.round(wind, 4).tolist()}, {time.time() - t0:.0f} s", flush=True)
    pickle.dump(out, open("transport99.pkl", "wb"))
