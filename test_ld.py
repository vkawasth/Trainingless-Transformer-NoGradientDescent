"""Study 91 DIAGNOSTIC (labelled): does the extended-precision tracker pass the two crash points? Tracker internals only."""
import sys, os, pickle, time; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np, lib91 as Q
for p, L in ((2, 30.0), (0, 20.0)):
    d = pickle.load(open(os.path.join(os.path.dirname(__file__), f"crash_{p}_L{L:.0f}.pkl"), "rb")); S = Q.Sys(3, 4); Fw, Gw = Q.gen(9102)[p]; W = Q.Walker(S, Fw, Gw, L)
    t0 = d["T"][-1]; x, res = S.newton(np.asarray(d["X"][-1]), *W.prm(t0), it=6); t = time.time()
    print(f"path {p} L{L:.0f}: polished at t {t0}: rel res {res.max():.1e}, min|P| {float(np.abs(S.P(x)).min()):.1e}", flush=True)
    try:
        for q in range(1, 13):
            t1 = round(t0 + q / 40, 10); x, dt = W.step(x, t1 - 1 / 40, t1)
        print(f"  passed 12 substeps beyond the crash ({time.time()-t:.0f}s); min sep {float((np.abs(x[:, None] - x[None]).max(-1) + 9 * np.eye(96)).min()):.1e}")
    except RuntimeError as e: print("  still failing:", e)
