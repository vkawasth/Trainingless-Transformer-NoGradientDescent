#!/usr/bin/env python3
"""HS3 certification: theorem audit HTA1-HTA4 (run before registration). Output: audit_hs3_output.txt.
HTA1 the algebra the certificate rests on (Milnor reduction; lambda = 2 ZW / r^2; completion-lemma criterion; psh of rho).
HTA2 soundness of the far-region bound hs3_far.certify_arc against actual Milnor points (state and box modes).
HTA3 soundness of the core enclosures hs3_core.evaluate on random boxes (every enclosure contains the sampled values).
HTA4 the Giroux-Pardon Def 1.4 data are on record for all 42 states (HS1, HS2, HS4 outputs of Study 84b)."""
import sys, os, json, numpy as np
from scipy.optimize import fsolve
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import hs3_far as F, hs3_core as H, states_hs3 as S
OUT = open(os.path.join(HERE, "audit_hs3_output.txt"), "a")
def say(s): print(s, flush=True); OUT.write(s + "\n"); OUT.flush()
def check(n, ok, info): say(("PASS " if ok else "FAIL ") + n + f"   [{info}]"); return ok
M = H.M; rng = np.random.default_rng(20261128); states = S.load_states(); c45 = states[0][1]
say("=== HS3 audit (HTA1-HTA4), 2026-11-28")
# ---------------- HTA1
def fields(c, u, th):
    t = c * np.exp(u @ M.T) * np.exp(1j * (th @ M.T)); W = t.sum(); dW = M.T @ t               # dW_k = dW/ds_k, s = u + i th
    return t, W, dW
err1 = err2 = err3 = 0.0; ok_psh = True
for _ in range(2000):
    c = c45 * np.exp(rng.uniform(-1, 1, 6)); u = rng.uniform(-6, 6, 2); th = rng.uniform(0, 2 * np.pi, 2)
    t, W, dW = fields(c, u, th); drho = u / 2                                                  # d rho / d s_k = u_k / 2
    wedge = drho[0] * dW[1] - drho[1] * dW[0]; G = ((u @ H.PERP.T) * t).sum()
    err1 = max(err1, abs(wedge - G / 2) / (np.abs(t).sum() * (1 + np.abs(u).sum())))          # (a) d rho ^ dW = (G/2) ds1 ^ ds2
    ZW = ((u @ M.T) * t).sum(); err2 = max(err2, abs(ZW - (u @ dW)) / (np.abs(t).sum() * (1 + np.abs(u).sum())))   # (b) ZW = <u, dW>
    # (d) Levi form of rho in s-coordinates: d^2 rho / ds_j ds-bar_k = delta_jk / 4 (finite differences)
    hh = 1e-4; L = np.zeros((2, 2))
    rho = lambda uu: 0.5 * (uu ** 2).sum()
    for j in range(2):
        e = np.eye(2)[j]; L[j, j] = (rho(u + hh * e) - 2 * rho(u) + rho(u - hh * e)) / hh ** 2 / 4   # d^2/ds ds-bar = (1/4)(d_u^2 + d_th^2)
    ok_psh &= np.allclose(L, np.eye(2) / 4, atol=1e-6)
# (c) at actual Milnor points dW = lambda drho with lambda = 2 ZW / r^2, and the completion criterion: d(kappa log|W|^2 + eps rho) = 0
#     iff ZW / W = -eps r^2 / (2 kappa) (a negative real), tested by constructing kappa, eps from such a point when it exists
def Gfun(x, r, th2):
    al, th1 = x; u = r * np.array([np.cos(al), np.sin(al)]); t = c45 * np.exp(u @ M.T) * np.exp(1j * (np.array([th1, th2]) @ M.T))
    g = ((u @ H.PERP.T) * t).sum() / np.abs(t).sum(); return [g.real, g.imag]
nm = 0; neg_found = 0; crit_ok = True
for _ in range(3000):
    r = rng.uniform(0.5, 6); th2 = rng.uniform(0, 2 * np.pi)
    sol, _i, ier, _m = fsolve(Gfun, [rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)], args=(r, th2), full_output=True)
    if ier != 1 or np.hypot(*Gfun(sol, r, th2)) > 1e-12: continue
    u = r * np.array([np.cos(sol[0]), np.sin(sol[0])]); th = np.array([sol[1], th2]); t, W, dW = fields(c45, u, th); ZW = (u @ dW)
    lam = 2 * ZW / r ** 2; err3 = max(err3, np.abs(dW - lam * u / 2).max() / np.abs(t).sum()); nm += 1
    q = ZW / W
    if q.real < 0 and abs(q.imag) < 1e-9 * abs(q):
        neg_found += 1
    # criterion check: with kappa = 1, eps = -2 Re(q) / r^2 when Re q < 0, the 1-form kappa dW/W + eps drho has modulus |Im q| scale
    if q.real < 0:
        eps = -2 * q.real / r ** 2; form = dW / W + eps * u / 2
        crit_ok &= abs(np.abs(form).max() - abs(q.imag) * 2 / r ** 2 * np.abs(u / 2).max() * 0 - np.abs(1j * q.imag * 2 / r ** 2 * u / 2).max()) < 1e-6 * (1 + np.abs(form).max())
check("HTA1", err1 < 1e-12 and err2 < 1e-12 and err3 < 1e-9 and ok_psh and crit_ok and nm > 100,
      f"(a) d rho ^ dW = (G/2) ds1^ds2: rel err {err1:.1e}; (b) ZW = <u,dW>: {err2:.1e}; (c) dW = (ZW/r^2) u at {nm} Milnor points: {err3:.1e}; "
      f"completion criterion d(log|W|^2 + eps rho) = 0 iff ZW/W in R_<0 consistent: {crit_ok}; (d) Levi form of rho = I/4: {ok_psh}")
# ---------------- HTA2
def far_validate(box):
    if box: F.set_box()
    else: F.CLO = np.array(c45, float); F.CHI = F.CLO.copy()
    worst = np.inf; n = 0; viol = 0
    for r in [24, 30, 45]:
        for _ in range(2500):
            th2 = rng.uniform(0, 2 * np.pi)
            def G(x):
                al, th1 = x; om = np.array([np.cos(al), np.sin(al)]); p = M @ om; a = M @ np.array([-np.sin(al), np.cos(al)])
                B = c45 * np.exp(r * (p - p.max())) * np.exp(1j * (M @ np.array([th1, th2]))); g = (a * B).sum(); return [g.real, g.imag]
            sol, _i, ier, _m = fsolve(G, [rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)], full_output=True)
            if ier != 1 or np.hypot(*G(sol)) > 1e-11: continue
            al = sol[0] % (2 * np.pi); om = np.array([np.cos(al), np.sin(al)]); p = M @ om
            B = c45 * np.exp(r * (p - p.max())) * np.exp(1j * (M @ np.array([sol[1], th2]))); val = (np.conj(B.sum()) * (p * B).sum()).real
            k = int(al / (2 * np.pi / 7200)); res = F.certify_arc(2 * np.pi * k / 7200, 2 * np.pi * (k + 1) / 7200, r)
            lbs = [float(s.split()[1]) for s in res[1] if s.startswith("lb")] if res else []
            n += 1; viol += val <= 0
            if lbs: worst = min(worst, val / min(lbs))
    return n, viol, worst
nS, vS, wS = far_validate(False); nB, vB, wB = far_validate(True)
check("HTA2", vS == 0 and vB == 0 and wS >= 1 and wB >= 1 and nS > 1000,
      f"state mode: {nS} Milnor points, S <= 0 at {vS}, min actual/bound {wS:.6f}; box mode: {nB} points, S <= 0 at {vB}, min actual/bound {wB:.4g} (both must be >= 1)")
# ---------------- HTA3
enc = dict(W=0, G=0, S=0); cert = dict(W=0, G=0, S=0); N = 30000
for c in (c45, states[-1][1]):
    ctr = np.column_stack([rng.uniform(-24, 24, (N, 2)), rng.uniform(0, 2 * np.pi, (N, 2))])
    hw = np.exp(rng.uniform(np.log(1e-4), np.log(0.5), (N, 1))) * rng.uniform(0.3, 1, (N, 4))
    B = np.column_stack([ctr[:, 0] - hw[:, 0], ctr[:, 0] + hw[:, 0], ctr[:, 1] - hw[:, 1], ctr[:, 1] + hw[:, 1],
                         ctr[:, 2] - hw[:, 2], ctr[:, 2] + hw[:, 2], ctr[:, 3] - hw[:, 3], ctr[:, 3] + hw[:, 3]])
    r = H.evaluate(c, B)
    for i in range(N):
        s = rng.uniform(0, 1, (30, 4)); u = B[i, [0, 2]] + s[:, :2] * (B[i, [1, 3]] - B[i, [0, 2]]); th = B[i, [4, 6]] + s[:, 2:] * (B[i, [5, 7]] - B[i, [4, 6]])
        u = np.vstack([u, B[i, [[0, 2], [1, 3], [0, 3], [1, 2]]]]); th = np.vstack([th, B[i, [[4, 6], [5, 7], [4, 7], [5, 6]]]])
        t = c * np.exp(u @ M.T) * np.exp(1j * (th @ M.T)); W = t.sum(-1); Gx = ((u @ H.PERP.T) * t).sum(-1); Sx = np.real(np.conj(W) * ((u @ M.T) * t).sum(-1))
        enc["W"] += bool((np.abs(W) > r["W_up"][i]).any()); enc["G"] += bool((np.abs(Gx - r["Gc"][i]) > r["G_rad"][i] * (1 + 1e-9)).any())
        enc["S"] += bool((Sx < r["S_lo"][i]).any())
        cert["W"] += r["W_up"][i] < 960; cert["G"] += bool(r["G_ok"][i]); cert["S"] += r["S_lo"][i] > 0
check("HTA3", sum(enc.values()) == 0 and min(cert.values()) > 1000,
      f"{2 * N} random boxes (base state and last state), half-widths 1e-4..0.5: enclosure failures {enc}; boxes certified per test {cert}")
# ---------------- HTA4
l1 = json.load(open(os.path.join(HERE, "..", "study84b_lemmas", "hs_l1.json"))); o1 = open(os.path.join(HERE, "..", "study84b_lemmas", "hs_l1_output.txt")).read()
o2 = open(os.path.join(HERE, "..", "study84b_lemmas", "hs_l2_output.txt")).read()
ok4 = (l1["n_states"] == 42 == len(states) and l1["R"] == 24.0 and l1["VMAX"] < 720 < l1["T"] and "PASS HS1" in o1 and "PASS HS2 quantitative" in o1
       and "PASS HS2-pre six critical points at every registered state (BKK-complete" in o1 and "PASS HS4" in o2
       and all(l1["cmin"] <= a.min() and a.max() <= l1["cmax"] for _, a in states))
check("HTA4", ok4, f"42 states; HS1 PASS (nondegenerate, convenient); HS2-pre PASS (6 nondegenerate critical points each, BKK-complete); HS2 PASS (R = 24, T = 960); "
      f"HS4 PASS (distinct angles at s0, so distinct critical values); max |critical value| {l1['VMAX']:.1f} < T' = 720 < T; every state inside the coefficient box")
