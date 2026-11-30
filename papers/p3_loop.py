"""P3 hole verification (exploratory, not registered). Added 2026-11-26. Around a candidate point p* of the hole locus found by
p3_holes.py, run small loops in REAL margins (random 2-planes through p*), continue the six critical points by nearest matching
(fine steps, step-size check), and report the permutation and the minimum pair separation met on the loop."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import p3_holes as H
import alg23 as A
def pts(p):
    try: xs, ys, _ = A.crit(H.coeffs(p))
    except np.linalg.LinAlgError: xs, ys, _ = A.crit(H.coeffs(p), polish=False)
    return np.stack([np.log(xs), np.log(ys)], 1), xs, ys
def loop(p0, e1, e2, r, n=4000):
    U0, xs0, ys0 = pts(p0 + r * e1); cur = np.stack([xs0, ys0], 1); start = cur.copy(); minsep = np.inf; worst = 0
    for k in range(1, n + 1):
        t = 2 * np.pi * k / n; _, xs, ys = pts(p0 + r * (np.cos(t) * e1 + np.sin(t) * e2)); new = np.stack([xs, ys], 1)
        D = np.abs(cur[:, None] - new[None]).max(-1) / (1 + np.abs(cur).max(-1))[:, None]
        perm = D.argmin(1); 
        if len(set(perm)) < 6: return None, minsep, "ambiguous"
        srt = np.sort(D, 1); worst = max(worst, (srt[:, 0] / srt[:, 1]).max()); cur = new[perm]
        P = new; sep = min(np.abs(P[i] - P[j]).max() / (1 + np.abs(P[i]).max()) for i in range(6) for j in range(i + 1, 6)); minsep = min(minsep, sep)
    D = np.abs(start[:, None] - cur[None]).max(-1); return [int(q) for q in D.argmin(0)], minsep, f"worst step ratio {worst:.2e}"
if __name__ == "__main__":
    cands = [np.array([0.029880, 0.072709, 0.831800, 38.3638]), np.array([0.041413, 0.115710, 0.818844, 37.9313])]
    from scipy.optimize import minimize
    rng = np.random.default_rng(7)
    for c in cands:
        r0 = minimize(lambda q: H.seps(q)[0] if H.inside(q) else 1e3, c, method="Nelder-Mead", options=dict(xatol=1e-13, fatol=1e-16, maxiter=6000))
        p = r0.x; _, xs, ys = pts(p); print("candidate", np.round(p, 8), "hole separation", f"{r0.fun:.2e}", "real points", int(H.seps(p)[2]))
        print("   points:", np.round(np.stack([xs, ys], 1), 6).tolist())
        for trial in range(3):
            Q = np.linalg.qr(rng.normal(size=(4, 2)))[0]; e1, e2 = Q[:, 0] * np.array([1, 1, 1, 50.]), Q[:, 1] * np.array([1, 1, 1, 50.])
            for r in (1e-3, 3e-4):
                perm, ms, note = loop(p, e1, e2, r); print(f"   plane {trial} r={r:g}: permutation {perm}, min pair separation on loop {ms:.2e}, {note}")
