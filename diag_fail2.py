"""Study 91 CALIBRATION (labelled): the singular point near t = 3.9968 on calibration path 0 (L = 20)."""
import sys, os; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np, lib91 as Q
S = Q.Sys(3, 4); Fw, Gw = Q.gen(9101)[0]; x0, r, n, ok = Q.start_solutions(S, Fw[0], Gw[0], 20.0); W = Q.Walker(S, Fw, Gw, 20.0)
x = x0; t = 0.0
for t1 in np.arange(0.025, 3.976, 0.025): x, _ = W.step(x, t, t1); t = t1
print("at", t)
for tt in (3.99, 3.996, 3.9967, 3.99678, 3.9969, 3.998, 4.0):
    y, ok = S.track(x, W.seg(t, tt, detour=1.0)); d = np.abs(y[:, None] - y[None]).max(-1) + 9 * np.eye(96); i, j = np.unravel_index(np.argmin(d), d.shape)
    v = S.value(y); bad = np.where(~ok)[0]
    print(tt, "ok", ok.all(), "bad", bad.tolist(), "min sep", f"{d.min():.2e}", (i, j), np.round(v[[i, j]], 5), "minP", f"{np.abs(S.P(y)).min():.1e}", "max|x|", f"{np.abs(y).max():.1e}",
          "detJ bad", [f"{abs(np.linalg.det(S.J(y[[b]]))[0]):.1e}" for b in bad], "minP bad", [f"{np.abs(S.P(y[[b]])).min():.1e}" for b in bad])
print("walls week 3", [(round(3 + w[0], 5), w[1], w[2]) for w in Q.walls_on(Fw[3], Gw[3], Fw[4], Gw[4])])
