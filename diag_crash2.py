"""Study 91 DIAGNOSTIC 2 (labelled; tracker internals only): path 0, L = 30 under AMEND1 -- conditioning at the last accepted point
t = 5.925 and whether nearby grid endpoints are reachable."""
import sys, os, pickle; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np, lib91 as Q
S = Q.Sys(3, 4); Fw, Gw = Q.gen(9102)[0]; L = 30.0; x, r, n, ok = Q.start_solutions(S, Fw[0], Gw[0], L); W = Q.Walker(S, Fw, Gw, L)
t = 0.0
for k in range(int(5.925 * 40)):
    t1 = (k + 1) / 40; x, _ = W.step(x, t, t1); t = t1
print("reached", t, flush=True)
P = S.P(x); xs = x.astype(complex); d = np.abs(xs[:, None] - xs[None]).max(-1) + 9 * np.eye(96); i, j = np.unravel_index(np.argmin(d), d.shape)
dj = np.abs(np.linalg.det(S.J(x).astype(complex)))
print(f"min sep {d.min():.2e} pair {(i, j)}; min|P| {float(np.abs(P).min()):.1e}; smallest |detJ| {np.sort(dj)[:4]}")
v = S.value(x).astype(complex); print("values of the closest pair", v[[i, j]], "real", Q.isreal(v[[i, j]]))
for h in (1e-6, 1e-5, 1e-4, 1e-3, 5e-3):
    y, okk = S.track(x, W.seg(t, t + h)); y2, ok2 = S.track(x, W.seg(t, t + h, detour=1.0))
    bad = np.where(~okk)[0]; bad2 = np.where(~ok2)[0]
    print(f"+{h}: straight failing {bad.tolist()}, detour failing {bad2.tolist()}", [f"min|P| {float(np.abs(S.P(x[b:b+1])).min()):.1e} |x| {float(np.abs(x[b]).max()):.1e} cond {np.linalg.cond(S.J(x[b:b+1]).astype(complex)[0]):.1e}" for b in sorted(set(bad) | set(bad2))[:3]])
