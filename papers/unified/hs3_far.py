#!/usr/bin/env python3
"""HS3 part (B): for r = |w| >= R_c, every Milnor point of W (fibre tangent to the sphere |w| = r) has Re(conj(W) Z W) > 0, where
Z = w . d/dw is the radial Liouville field. Proof by interval bounds on arcs of directions omega (no sampling gaps).

Normalize by H = e^{r max(p_i, p_j)} where (m_i, m_j) are the top two exponents on the arc, p_m = <m, omega>, a_m = <m, omega_perp>,
B_m = c_m z^m / H, so |B_dom| = c_dom, |B_sub| = c_sub e^{-r g} (g = |p_i - p_j|), rest |B_m| <= c_m e^{-r gamma_m}.
Milnor (G / (r H) = 0):  a_i B_i + a_j B_j + E' = 0, |E'| <= sum_rest |a_m| |B_m|.
With e = the eliminated index (larger |a| lower bound), k = the kept one:
  X = W / H = B_k (a_e - a_k) / a_e - E' / a_e + E,     Y = Z W / (r H) = B_k det(m_k, m_e) / a_e - p_e E' / a_e + E''
  Re(conj(X) Y) >= L1 |B_k|^2 - K1 |B_k| - K2,  L1 = min_arc (a_e - a_k) det(m_k, m_e) / a_e^2 (must be > 0).
|B_k| bounds: if k dominant, |B_k| = c_k; if k subdominant, |B_k| >= (|a_e| c_e - |E'|) / |a_k| from the Milnor equation.
An arc is certified if, for both dominance cases, either the Milnor equation is infeasible or the lower bound is positive.
Floating point: all bounds are inflated by a relative 1e-9 and absolute 1e-15 (margins far above double rounding)."""
import sys, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import check_cat51 as c
M = np.array(c.V, float)
CLO = np.array(c.a, float); CHI = CLO.copy()          # default: the Study 45 state
def set_box(cmin=3.73e-4, cmax=0.899):
    global CLO, CHI
    CLO = np.full(6, cmin); CHI = np.full(6, cmax)
CM = CLO
def arc_bounds(f, a0, a1, lip):
    m = f((a0 + a1) / 2); h = lip * (a1 - a0) / 2 + 1e-12; return m - h, m + h      # Lipschitz enclosure + rounding slack
def certify_arc(a0, a1, Rc):
    am = (a0 + a1) / 2; om = np.array([np.cos(am), np.sin(am)]); p_mid = M @ om
    o = np.argsort(-p_mid); i, j = o[0], o[1]; rest = o[2:]
    nrm = np.linalg.norm(M, axis=1)
    P = [arc_bounds(lambda t, m=M[k]: m @ np.array([np.cos(t), np.sin(t)]), a0, a1, nrm[k]) for k in range(6)]
    A = [arc_bounds(lambda t, m=M[k]: m @ np.array([-np.sin(t), np.cos(t)]), a0, a1, nrm[k]) for k in range(6)]
    top_lb = max(P[i][0], P[j][0])
    gam = [top_lb - P[k][1] for k in rest]
    if min(gam) <= 0: return None                                  # third exponent not separated: subdivide
    Er = sum(CHI[k] * np.exp(-Rc * gam[n]) for n, k in enumerate(rest))
    Ep = sum(max(abs(A[k][0]), abs(A[k][1])) * CHI[k] * np.exp(-Rc * gam[n]) for n, k in enumerate(rest))
    Epp = sum(max(abs(P[k][0]), abs(P[k][1])) * CHI[k] * np.exp(-Rc * gam[n]) for n, k in enumerate(rest))
    Er, Ep, Epp = [x * (1 + 1e-9) + 1e-15 for x in (Er, Ep, Epp)]
    absA = lambda k: (0.0 if A[k][0] <= 0 <= A[k][1] else min(abs(A[k][0]), abs(A[k][1])), max(abs(A[k][0]), abs(A[k][1])))
    gap_lb = max(0.0, max(P[i][0] - P[j][1], P[j][0] - P[i][1]))     # lower bound of |p_i - p_j| (0 if they may cross)
    ok_all = True; detail = []
    for dom, sub in ((i, j), (j, i)):
        # feasibility of Milnor: | |a_dom| c_dom - |a_sub| |B_sub| | <= |E'| for some |B_sub| in [0, c_sub e^{-Rc gap_lb}]
        bsub_max = CHI[sub] * np.exp(-Rc * gap_lb)
        if absA(dom)[0] * CLO[dom] - absA(sub)[1] * bsub_max > Ep:
            detail.append("infeasible"); continue
        best = None
        for e, k in ((dom, sub), (sub, dom)):
            ae_lb = absA(e)[0]
            if ae_lb <= 1e-12: continue
            D = M[k][0] * M[e][1] - M[k][1] * M[e][0]
            # L1 = min over the arc of (a_e - a_k) D / a_e^2, with a_e of fixed sign on the arc
            if A[e][0] <= 0 <= A[e][1]: continue
            lo_d = A[e][0] - A[k][1]; hi_d = A[e][1] - A[k][0]
            prod = sorted([lo_d * D, hi_d * D]); ae2_max = max(A[e][0] ** 2, A[e][1] ** 2); ae2_min = min(A[e][0] ** 2, A[e][1] ** 2)
            L1 = prod[0] / ae2_max if prod[0] > 0 else prod[0] / ae2_min
            if L1 <= 0: continue
            eX = Ep / ae_lb + Er; eY = max(abs(P[e][0]), abs(P[e][1])) * Ep / ae_lb + Epp
            K1 = eX * abs(D) / ae_lb + (max(abs(hi_d), abs(lo_d)) / ae_lb) * eY; K2 = eX * eY
            if k == dom:
                bl, bu = CLO[k], CHI[k]
            else:
                ak_ub = absA(k)[1]
                if ak_ub <= 0: continue
                bl = max(0.0, (absA(e)[0] * CLO[e] - Ep) / ak_ub); bu = CHI[k] * np.exp(-Rc * gap_lb)
                if bl > bu: detail.append("infeasible*"); best = 1.0; break
            cand = [bl, bu, min(max(K1 / (2 * L1), bl), bu)]
            lb = min(L1 * b * b - K1 * b - K2 for b in cand)
            if lb > 0 and (best is None or lb > best): best = lb
        if best is None:
            ok_all = False; detail.append("FAIL"); break
        detail.append(f"lb {float(best)!r}")
    return ok_all, detail
def run(Rc, n0=7200, max_depth=12, hasher=None):
    stack = [(2 * np.pi * k / n0, 2 * np.pi * (k + 1) / n0, 0) for k in range(n0)]; cert = 0; failed = []; minlb = np.inf
    while stack:
        a0, a1, d = stack.pop(); r = certify_arc(a0, a1, Rc)
        if r is not None and r[0]:
            cert += 1
            if hasher is not None: hasher.update(np.array([a0, a1]).tobytes()); hasher.update(';'.join(r[1]).encode())
            for x in r[1]:
                if x.startswith("lb"): minlb = min(minlb, float(x.split()[1]))
            continue
        if d >= max_depth: failed.append((a0, a1, None if r is None else r[1])); continue
        am = (a0 + a1) / 2; stack += [(a0, am, d + 1), (am, a1, d + 1)]
    return cert, failed, minlb
if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "box": set_box(); args = args[1:]; print("mode: coefficient box [3.73e-4, 0.899]^6 (all registered states)")
    for Rc in [float(x) for x in args] or [24.0]:
        cert, failed, minlb = run(Rc)
        print(f"R_c = {Rc}: certified arcs {cert}, failed {len(failed)}, min positive lower bound {minlb:.3e}"
              + (f"; first failures (deg) {[(round(np.degrees(a), 4), round(np.degrees(b), 4), d) for a, b, d in failed[:4]]}" if failed else ""))
