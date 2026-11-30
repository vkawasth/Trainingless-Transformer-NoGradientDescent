"""Study 91 DIAGNOSTIC (labelled; tracker internals only, no check quantities): walk a held-out path until the tracking failure and
report the conditioning of the strands at the last accepted point. Usage: python3 diag_crash.py <path> <L>"""
import sys, os, pickle; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np, lib91 as Q
p, L = int(sys.argv[1]), float(sys.argv[2]); S = Q.Sys(3, 4); Fw, Gw = Q.gen(9102)[p]; x, r, n, ok = Q.start_solutions(S, Fw[0], Gw[0], L)
W = Q.Walker(S, Fw, Gw, L); T = [0.0]; X = [x]
try:
    for k in range(13):
        for q in range(1, 41):
            t1 = k + q / 40; x, _ = W.step(x, T[-1], t1); T.append(t1); X.append(x)
except RuntimeError as e: print("failed:", e)
t0 = T[-1]; x = X[-1]; P = S.P(x); dj = np.abs(np.linalg.det(S.J(x))); d = np.abs(x[:, None] - x[None]).max(-1) + 9 * np.eye(96)
print("last accepted t", t0, "min|P| per strand (5 smallest)", np.sort(np.abs(P).reshape(96, -1).min(1))[:5], "min|detJ|", np.sort(dj)[:4], "min sep", d.min())
# which strands fail over a short straight step and a short detour
for h in (1e-3, 1e-4, 1e-5):
    y, okk = S.track(x, W.seg(t0, t0 + h)); bad = np.where(~okk)[0]
    print(f"straight +{h}: failing strands {bad.tolist()}", [f"|x|max {np.abs(x[b]).max():.2e} min|P| {np.abs(S.P(x[b:b+1])).min():.2e} |detJ| {dj[b]:.2e} cond {np.linalg.cond(S.J(x[b:b+1])[0]):.1e}" for b in bad[:3]])
pickle.dump(dict(T=T, X=X), open(os.path.join(os.path.dirname(__file__), f"crash_{p}_L{L:.0f}.pkl"), "wb"))
