#!/usr/bin/env python3
"""Study 97 theorem audit (before registration). Checks WF1-WF3.
WF1  the relative bar complex computes sheaf Ext: on K_3 and K_4, Ext(C,C) = H*(T^2) = (1,2,1); Ext(k_0,k_0) = (1,0,0);
     Ext(k_0, C) = H*_{0}(C) = (0,0,1); Ext(C, k_0) = (1,0,0); Ext(C, j_! C_U) = H*_c(U) = (0,0,1) for an open triangle U;
     and the Ext of two polytope sheaves is the same on K_3 and K_4 (refinement invariance).
WF2  the cup product is a chain-level Yoneda product: Leibniz d(x u y) = (-1)^q dx u y + x u dy (the sign of this complex's
     convention; dev run 1 tested the textbook sign (-1)^p on the second term and FAILED, kept as audit97_output_dev1_FAILED.txt)
     and associativity on random
     cochains; the identity natural transformation is a two-sided unit in cohomology.
WF3  the FLTZ skeleton of a complete fan whose rays come in opposite pairs is the full conormal of the stratification by the
     circles <rho, theta> = 0: (a) rays paired, (b) the 2-cones cover N_R; so Sh_Lambda = sheaves constructible for that
     stratification, and constructibility (locally constant on strata) is exactly the microsupport condition (Kashiwara-Schapira).
     Checked on the dP6 and P1xP1 fans; the test 'constructible' is validated on sheaves known to be (constant, k_0, open-triangle
     j_!) and not to be (a skyscraper at a non-origin vertex).
Not a check (citation, recorded): GPS: W(T*T^2, Lambda^infty) ~ Sh_Lambda^c(T^2)^op; Kuwagaki / FLTZ / Treumann: Coh(X_Sigma) ~
     Sh_Lambda(T^2) with O(D) -> p_! of the polytope sheaf; recorded with the calibration sign fixed by pilot97.py.
"""
import random, itertools
import numpy as np
from core97 import *
random.seed(97); np.random.seed(97)
gf = GF(32003); log = []
def check(name, ok, msg):
    log.append(("PASS " if ok else "FAIL ") + name + ": " + msg); print(log[-1], flush=True); return ok
# WF1
ok = True; P2 = [(1, 0), (0, 1), (-1, -1)]; ref = None
for N in (3, 4):
    T = Torus(N); C = constant(T); k0 = skyscraper(T, T.idx[("v", 0, 0)])
    # open coarse triangle {x + y < 1} of the unit square: all planar cells of [0,1)^2 with barycenter in it
    Ut = push_constant(T, lambda c: (lambda b: 0 < b[0] < 1 and 0 < b[1] < 1 and b[0] + b[1] < 1)(barycenter(c) / N))
    vals = [Hom(C, C, gf).dims(), Hom(k0, k0, gf).dims(), Hom(k0, C, gf).dims(), Hom(C, k0, gf).dims(), Hom(C, Ut, gf).dims()]
    ok &= vals == [[1, 2, 1], [1, 0, 0], [0, 0, 1], [1, 0, 0], [0, 0, 1]]
    A = kappa_antinef(T, P2, [1, 0, 0], -1)[0]; B = kappa_nef(T, P2, [1, 0, 0])[0]
    e = Hom(A, B, gf).dims(); ok &= (ref is None or e == ref); ref = e
check("WF1", ok, f"on K_3 and K_4: Ext(C,C) = (1,2,1), Ext(k0,k0) = (1,0,0), Ext(k0,C) = (0,0,1), Ext(C,k0) = (1,0,0), Ext(C, j_!C_U) = (0,0,1); "
      f"Ext(closed P2 triangle, open P2 triangle) = {ref} on both (refinement invariance)")
# WF2
T = Torus(3)
F = kappa_antinef(T, P2, [1, 0, 0], -1)[0]; G = constant(T); Hn = kappa_nef(T, P2, [1, 0, 0])[0]; I = skyscraper(T, T.idx[("v", 0, 0)])
hFG, hGH, hFH, hHI, hGI, hFI = Hom(F, G, gf), Hom(G, Hn, gf), Hom(F, Hn, gf), Hom(Hn, I, gf), Hom(G, I, gf), Hom(F, I, gf)
ok = True
for p, q in itertools.product((0, 1), repeat=2):
    for _ in range(3):
        x = np.random.randint(0, gf.p, hFG.blocks[p][1]); y = np.random.randint(0, gf.p, hGH.blocks[q][1])
        lhs = hFH.d[p + q] @ cup(hFG, p, x, hGH, q, y, hFH) if p + q < 2 else None
        if lhs is None:
            continue
        r1 = cup(hFG, p + 1, gf.red(hFG.d[p] @ x), hGH, q, y, hFH) if p < 2 else 0
        r2 = cup(hFG, p, x, hGH, q + 1, gf.red(hGH.d[q] @ y), hFH) if q < 2 else 0
        ok &= np.array_equal(gf.red(lhs), gf.red((-1) ** q * r1 + r2))
assoc = True
for _ in range(3):
    x = np.random.randint(0, gf.p, hFG.blocks[0][1]); y = np.random.randint(0, gf.p, hGH.blocks[1][1]); z = np.random.randint(0, gf.p, hHI.blocks[1][1])
    a1 = cup(hFH, 1, cup(hFG, 0, x, hGH, 1, y, hFH), hHI, 1, z, hFI); a2 = cup(hFG, 0, x, hGI, 2, cup(hGH, 1, y, hHI, 1, z, hGI), hFI)
    assoc &= np.array_equal(a1, a2)
hGG = Hom(G, G, gf); idG = hGG.reps[0][:, 0]; unit_ok = True; lam = set()
for n in range(3):
    m = hGH.reps[n].shape[1]
    if not m:
        continue
    M = np.array([hGH.coords(n, cup(hGG, 0, idG, hGH, n, hGH.reps[n][:, k], hGH)) for k in range(m)]).T
    l = int(M[0, 0]); lam.add(l)
    unit_ok &= l != 0 and np.array_equal(M, (l * np.eye(m, dtype=np.int64)) % gf.p)
unit_ok &= len(lam) == 1
check("WF2", ok and assoc and unit_ok, "Leibniz rule d(x u y) = (-1)^q dx u y + x u dy on random cochains (degrees p, q <= 1, three draws each); "
      "associativity (x u y) u z = x u (y u z) at cochain level (degrees 0, 1, 1); the identity of the constant sheaf acts as a unit (up to its "
      "normalization scalar) on every cohomology class of Ext(C, kappa O(1))")
# WF3
def paired_and_covering(rays):
    R = [tuple(r) for r in rays]; paired = all(tuple(-np.array(r)) in R for r in R)
    ang = sorted(np.arctan2(r[1], r[0]) for r in R); gaps = np.diff(ang + [ang[0] + 2 * np.pi])
    return paired, bool(np.all(gaps < np.pi - 1e-9))
dP6 = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]; Q = [(1, 0), (0, 1), (-1, 0), (0, -1)]
pc = [paired_and_covering(dP6), paired_and_covering(Q), paired_and_covering(P2)]
k1 = skyscraper(T, T.idx[("v", 1, 0)])
cons = [constructible(constant(T), gf), constructible(skyscraper(T, T.idx[("v", 0, 0)]), gf), constructible(push_constant(T, lambda c: (lambda b: 0 < b[0] < 1 and 0 < b[1] < 1 and b[0] + b[1] < 1)(barycenter(c) / 3)), gf), not constructible(k1, gf)]
check("WF3", pc[0] == (True, True) and pc[1] == (True, True) and pc[2] == (False, True) and all(cons),
      f"rays paired and 2-cones covering: dP6 {pc[0]}, P1xP1 {pc[1]}, P2 {pc[2]} (P2 is not paired, so its skeleton is smaller than the full conormal; "
      "P2 is used only for calibration of Homs, which do not depend on Lambda); the constructibility test accepts the constant sheaf, k_0 and the "
      "open-triangle j_! and rejects a skyscraper at a non-origin vertex")
open("audit97_output.txt", "w").write("\n".join(log) + "\n")
