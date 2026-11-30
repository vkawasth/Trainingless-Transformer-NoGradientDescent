"""Study 91 CALIBRATION (labelled): number of critical points of the 3x4 mirror at two calibration margin points (seed 9101)."""
import sys, os, time; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np, lib91 as Q
S = Q.Sys(3, 4); rng = np.random.default_rng(9101)
for k in range(2):
    f = rng.dirichlet([6] * 3); g = rng.dirichlet([6] * 4); t0 = time.time()
    al, be = Q.params(f, g, 20.0); x, res, n = Q.solve(S, al, be, seed=k, target=96, max_loops=600)
    good = res < 1e-10; xs = x[good]; d = np.abs(xs[:, None] - xs[None]).max(-1) + np.eye(len(xs)) * 9
    v = S.value(xs); nreal = int((np.abs(v.imag) < 1e-9 * (1 + np.abs(v))).sum())
    print(f"f {np.round(f,3)} g {np.round(g,3)}: monodromy found {n}; at target {good.sum()} converged, min separation {d.min():.2e}, "
          f"min |det J| {np.abs(np.linalg.det(S.J(xs))).min():.2e}, real values {nreal}, |v| range {np.abs(v).min():.3g}..{np.abs(v).max():.3g}, {time.time()-t0:.0f}s")
