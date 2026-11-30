#!/usr/bin/env python3
"""Validation of hs3_far.py (not part of the certificate): find actual Milnor points at radii r >= 24 by root finding and check that
(i) Re(conj W ZW) > 0 there and (ii) the normalized value Re(conj X Y) is >= the lower bound certify_arc reports for the arc containing them."""
import numpy as np, sys
from scipy.optimize import fsolve
import hs3_far as F
CM, M = F.CLO, F.M
def norm_terms(r, al, th):
    om = np.array([np.cos(al), np.sin(al)]); p = M @ om; a = M @ np.array([-np.sin(al), np.cos(al)])
    B = CM * np.exp(r * (p - np.sort(p)[-2:].max())) * np.exp(1j * (M @ th)); return p, a, B
def G(x, r, th2):
    al, th1 = x; p, a, B = norm_terms(r, al, np.array([th1, th2])); g = (a * B).sum(); return [g.real, g.imag]
rng = np.random.default_rng(3); found = []; worst_ratio = np.inf; viol = 0
for r in [24, 30, 40, 60]:
    for _ in range(4000):
        x0 = [rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)]; th2 = rng.uniform(0, 2 * np.pi)
        sol, info, ier, _m = fsolve(G, x0, args=(r, th2), full_output=True)
        if ier != 1 or np.hypot(*G(sol, r, th2)) > 1e-11: continue
        al = sol[0] % (2 * np.pi); p, a, B = norm_terms(r, al, np.array([sol[1], th2]))
        X = B.sum(); Y = (p * B).sum(); val = (np.conj(X) * Y).real
        n0 = 7200; k = int(al / (2 * np.pi / n0)); res = F.certify_arc(2 * np.pi * k / n0, 2 * np.pi * (k + 1) / n0, r)
        lbs = [float(s.split()[1]) for s in (res[1] if res else []) if s.startswith("lb")]
        if val <= 0: viol += 1
        if lbs: worst_ratio = min(worst_ratio, val / min(lbs))
        found.append((r, np.degrees(al), val, min(lbs) if lbs else None))
print(f"Milnor points found {len(found)}; Re(conj X Y) <= 0 at {viol}; min value {min(f[2] for f in found):.4e}; "
      f"min (actual / certified lower bound on that arc) {worst_ratio:.9f}  (must be >= 1)")
print("directions (deg) seen:", sorted(set(round(f[1]) for f in found))[:40])
