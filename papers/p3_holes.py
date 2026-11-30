"""P3 hole search for the 2x3 mirror (exploratory numerics, not registered). Added 2026-11-26.
Gauss-Manin transport of a cycle is flat off the caustic locus K (critical points merging); Maxwell points are not singular for it.
For real margins the coefficients a = exp(-L f_i g_j) are real, so K meets the real margin space in
  (i) real folds: two real critical points merge (or a conjugate pair becomes real) -- real codimension 1, a path must cross it;
  (ii) 'holes': two NON-real, non-conjugate critical points merge (their conjugates merge too) -- real codimension 2; a real loop can
       wind around such a set without meeting K, and transport along it can then be nontrivial.
Samples where the sextic solver is not trusted (non-finite points, relative residual > 1e-10) are discarded.
This script samples (f1, g1, g2, L) and minimises the separation of non-real non-conjugate pairs, and of pairs merging on the real axis.
Separation = max(|log x_i - log x_j|, |log y_i - log y_j|) on the principal branch (points are compared, not values)."""
import os, sys, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "study92_groups"))
import alg23 as A
CELL = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
def coeffs(p):
    f1, g1, g2, L = p; f = (f1, 1 - f1); g = (g1, g2, 1 - g1 - g2); return np.array([np.exp(-L * f[i] * g[j]) for i, j in CELL])
def inside(p): f1, g1, g2, L = p; return 0.02 < f1 < 0.98 and g1 > 0.02 and g2 > 0.02 and 1 - g1 - g2 > 0.02 and 0.5 < L < 40
def seps(p):
    try: xs, ys, v = A.crit(coeffs(p))
    except np.linalg.LinAlgError: xs, ys, v = A.crit(coeffs(p), polish=False)   # singular Hessian: a merge
    ok = np.all(np.isfinite(xs)) and np.all(np.isfinite(ys)) and np.all(np.abs(xs) > 1e-12) and np.all(np.abs(ys) > 1e-12)
    if not ok or A.residual(coeffs(p), xs, ys) > 1e-10: return np.inf, np.inf, -1        # solver not trusted here: sample discarded
    hes = [np.linalg.det(np.array([[1, 1], [-1, 0], [0, -1], [-1, -1], [1, 0], [0, 1]]).T @ np.diag(coeffs(p) * np.array([x * y, 1 / x, 1 / y, 1 / (x * y), x, y]))
            @ np.array([[1, 1], [-1, 0], [0, -1], [-1, -1], [1, 0], [0, 1]])) for x, y in zip(xs, ys)]
    P = np.stack([xs, ys], 1); real = (np.abs(xs.imag) < 1e-9 * np.abs(xs)) & (np.abs(ys.imag) < 1e-9 * np.abs(ys))
    hole, fold = np.inf, np.inf
    for i in range(6):
        for j in range(i + 1, 6):
            d = np.abs(P[i] - P[j]).max() / (1 + np.abs(P[i]).max())
            conj = np.abs(P[i] - P[j].conj()).max() / (1 + np.abs(P[i]).max()) < 1e-7
            if not real[i] and not real[j] and not conj: hole = min(hole, d)
            elif (real[i] and real[j]) or conj: fold = min(fold, d)
    return hole, fold, int(real.sum())
rng = np.random.default_rng(20261126); S = []
while len(S) < 4000:
    p = (rng.uniform(.02, .98), *rng.dirichlet([1, 1, 1])[:2], rng.uniform(.5, 40))
    if inside(p): S.append((seps(p), p))
nreal = np.array([s[0][2] for s in S]); print('discarded (solver not trusted):', int((nreal < 0).sum())); print("real critical points per sample:", dict(zip(*np.unique(nreal, return_counts=True))))
for kind in (0, 1):
    best = sorted(S, key=lambda s: s[0][kind])[:12]; res = []
    for (h, p) in best:
        obj = lambda q: seps(q)[kind] if inside(q) else 1e3
        r = minimize(obj, p, method="Nelder-Mead", options=dict(xatol=1e-12, fatol=1e-14, maxiter=4000)); res.append((r.fun, r.x))
    res.sort(key=lambda t: t[0])
    print(["HOLE (non-real non-conjugate pair)", "FOLD (real pair / conjugate pair)"][kind], "smallest separations after minimisation:")
    for fun, x in res[:6]: print(f"   {fun:.3e} at f1={x[0]:.6f} g=({x[1]:.6f},{x[2]:.6f},{1-x[1]-x[2]:.6f}) L={x[3]:.4f}")
