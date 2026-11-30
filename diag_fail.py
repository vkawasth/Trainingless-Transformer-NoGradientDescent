"""Study 91 CALIBRATION (labelled): what happens near t = 2.6982 on calibration path 0 (L = 20)."""
import sys, os; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np, lib91 as Q
S = Q.Sys(3, 4); Fw, Gw = Q.gen(9101)[0]; x0, r, n, ok = Q.start_solutions(S, Fw[0], Gw[0], 20.0); W = Q.Walker(S, Fw, Gw, 20.0)
x = x0; t = 0.0
for t1 in np.arange(0.025, 2.676, 0.025): x, _ = W.step(x, t, t1); t = t1
print("at", t, "min|P|", np.abs(S.P(x)).min(), "max|x|", np.abs(x).max())
for tt in (2.69, 2.695, 2.697, 2.698, 2.6981):
    y, ok = S.track(x, W.seg(t, tt, detour=1.0)); bad = np.where(~ok)[0]
    print(tt, "failed paths", bad.tolist(), "min|P| of them", [float(np.abs(S.P(y[b:b+1])).min()) for b in bad], "max|x|", [float(np.abs(y[b]).max()) for b in bad],
          "min |det J|", [float(abs(np.linalg.det(S.J(y[b:b+1])))) for b in bad])
f, g = W.fg(2.6982); print("margins at 2.6982", f, g); print("walls in week 2", [(round(2 + w[0], 5), w[1], w[2]) for w in Q.walls_on(Fw[2], Gw[2], Fw[3], Gw[3])])
for tt in (2.699, 2.6999, 2.7, 2.7001, 2.701, 2.705):
    y, ok = S.track(x, W.seg(t, tt, detour=1.0)); d = np.abs(y[:, None] - y[None]).max(-1) + 9 * np.eye(96); i, j = np.unravel_index(np.argmin(d), d.shape)
    v = S.value(y); print(tt, "ok", ok.all(), "min sep", f"{d.min():.2e}", "pair", (i, j), "values", np.round(v[[i, j]], 6), "real", Q.isreal(v[[i, j]]), "|detJ|", f"{abs(np.linalg.det(S.J(y[[i]]))[0]):.2e}")
