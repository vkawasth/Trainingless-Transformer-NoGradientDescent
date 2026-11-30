"""viz34 step 1 (2026-11-26, exploratory, not registered): the 96 critical points of the 3x4 mirror at the Study 91 calibration
point 2 (seed 9101; synthetic margins), at L = 10, 20, 30. Saves sols_L*.npz (u, v; values). Solver: lib91 (frozen AMEND1 copy)."""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "study91_3x4")))
import lib91_amend1_frozen as Q
S = Q.Sys(3, 4); f, g = Q.base_point()
for L in (10.0, 20.0, 30.0):
    t0 = time.time(); al, be = Q.params(f, g, L); x, res, n = Q.solve(S, al, be, seed=1, target=96, max_loops=600)
    good = res < 1e-10; x = x[good]; d = np.abs(x[:, None] - x[None]).max(-1) + 9 * np.eye(len(x))
    np.savez(f"sols_L{int(L)}.npz", x=x, f=f, g=g, L=L, v=S.value(x))
    print(f"L={L}: found {n}, converged distinct {len(x)}, min sep {d.min():.2e}, {time.time()-t0:.0f}s", flush=True)
