"""Thimbles of each disclosure state (residual margins -> 2x3 mirror at L = 20) and the walk of the combined state along the ledger."""
import os, sys, pickle, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lib91 as Q, lead_data as D
L = 20.0; S = Q.Sys(2, 3)
LEDGER = [("B", 8), ("A", 0), ("B", 9), ("A", 1), ("B", 10), ("B", 11), ("release", 6), ("release", 7)]
ALT = [("A", 0), ("A", 1), ("B", 8), ("B", 9), ("B", 10), ("B", 11), ("release", 6), ("release", 7)]   # same disclosures, other order
def margins(dis):
    _, rr, rc = D.residual(dis); return rr / rr.sum(), rc / rc.sum()
def crit(dis, seed=1):
    f, g = margins(dis); al, be = Q.params(f, g, L); x, res, n = Q.solve(S, al, be, seed=seed, target=6)
    v = S.value(x).astype(complex); xx = x.astype(complex); u = xx[:, :2]; w = np.c_[xx[:, 2:], np.zeros(len(xx))]
    P = u[:, :, None] + w[:, None, :]; pos = [k for k in range(len(x)) if np.all(np.abs(P[k].imag) < 1e-9 * np.abs(P[k]).max()) and np.all(P[k].real > 0)]
    return v, pos, n
def walk(order):
    states = [[]]; cur = []
    for _, w in order: cur = cur + [w]; states.append(sorted(cur))
    M = [margins(s) for s in states]; Fw = np.array([m[0] for m in M]); Gw = np.array([m[1] for m in M])
    al, be = Q.params(Fw[0], Gw[0], L); x, res, n = Q.solve(S, al, be, seed=1, target=6)
    W = Q.Walker(S, Fw, Gw, L).run(x, nsub=40); ev = Q.analyse(W); return states, W, ev
if __name__ == "__main__":
    out = {}
    for nm, dis in (("A", D.A_DISC), ("B", D.B_DISC), ("combined", sorted(set(D.A_DISC) | set(D.B_DISC))), ("after release", sorted(set(D.A_DISC) | set(D.B_DISC) | {6, 7}))):
        v, pos, n = crit(dis); out[nm] = dict(v=v, pos=pos); print(nm, "solutions", n, "positive", pos, "values", np.round(v, 3))
    for nm, order in (("ledger", LEDGER), ("alt", ALT)):
        st, W, ev = walk(order); out["walk_" + nm] = dict(T=W.T, V=W.V, ev=ev, states=st)
        print(nm, "events:", [(e["kind"], round(e["t"], 3)) for e in ev if e["kind"] in ("collision", "caustic")])
    pickle.dump(out, open("lead_geometry.pkl", "wb"))
