"""Study 91 DIAGNOSTIC 3 (labelled; tracker internals only): does the multiprecision fallback pass t = 5.925 on path 0, L = 30?"""
import sys, os, time; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np, lib91 as Q
S = Q.Sys(3, 4); Fw, Gw = Q.gen(9102)[0]; L = 30.0; x, r, n, ok = Q.start_solutions(S, Fw[0], Gw[0], L); W = Q.Walker(S, Fw, Gw, L); t = 0.0; t0 = time.time()
try:
    for k in range(int(6.2 * 40)):
        t1 = (k + 1) / 40; x, _ = W.step(x, t, t1); t = t1
    print(f"passed to t = {t} ({time.time()-t0:.0f}s); min sep {float((np.abs(x.astype(complex)[:, None] - x.astype(complex)[None]).max(-1) + 9 * np.eye(96)).min()):.2e}")
except RuntimeError as e: print("still failing at", t, e)
