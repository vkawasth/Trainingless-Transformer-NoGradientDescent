"""Study 91 CALIBRATION (labelled): continue the 96 solutions from calibration point 2 to calibration point 1 along a slightly
complexified straight margin path; report convergence and magnitudes."""
import sys, os, time; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np, lib91 as Q
S = Q.Sys(3, 4); rng = np.random.default_rng(9101); F = [(rng.dirichlet([6] * 3), rng.dirichlet([6] * 4)) for _ in range(2)]
al, be = Q.params(*F[1], 20.0); x, res, n = Q.solve(S, al, be, seed=1, target=96, max_loops=600); print("start", n, (res < 1e-10).sum())
(f0, g0), (f1, g1) = F[1], F[0]
path = lambda t: Q.params(f0 + (t + 0.2j * t * (1 - t)) * (f1 - f0), g0 + (t + 0.2j * t * (1 - t)) * (g1 - g0), 20.0)
y, ok = S.track(x, path, n0=400); y, r = S.newton(y, *Q.params(f1, g1, 20.0))
d = np.abs(y[:, None] - y[None]).max(-1) + 9 * np.eye(96)
v = S.value(y); print("arrived", ok.sum(), "converged", (r < 1e-10).sum(), "min separation", d.min(), "|v| range", np.abs(v).min(), np.abs(v).max(), "max |x|", np.abs(y).max(), "min |P|", np.abs(S.P(y)).min())
print("real values", int((np.abs(v.imag) < 1e-9 * (1 + np.abs(v))).sum()))
al1, be1 = Q.params(f1, g1, 20.0); P = S.P(y)
rel = np.concatenate([np.abs(P.prod(-1) / al1 - 1), np.abs(P.prod(-2) / be1 - 1)], -1).max(-1)
print("absolute residuals of the non-converged", np.sort(r)[-6:]); print("relative residuals max", rel.max(), "of non-converged", rel[r >= 1e-10])
print("alpha", np.abs(al1), "beta", np.abs(be1)); print("min |det J|", np.sort(np.abs(np.linalg.det(S.J(y))))[:6])
