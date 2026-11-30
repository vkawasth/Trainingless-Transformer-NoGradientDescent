"""Study 93 helpers. Experiment A: two regions sharing a climatology (2x3: rows seeded/unseeded share, columns below/normal/above).
Region margins = climatology(t + shift) + a small persistent regional offset; the control region uses a different climatology seed.
Event sequences from the lib91 walker on Sys(2, 3): tie collisions labelled by the tied margins, caustics 'C'."""
import numpy as np, lib91 as Q
def climatology(seed, K=13, r=2, c=3, step=0.15):
    rng = np.random.default_rng(seed); lf = np.log(np.ones(r) / r) + 0.25 * rng.normal(size=r); lg = np.log(np.ones(c) / c) + 0.25 * rng.normal(size=c)
    Lf, Lg = [], []
    for k in range(K + 1 + 8):                                              # 8 spare weeks for shifts
        Lf.append(lf.copy()); Lg.append(lg.copy()); lf = lf + step * rng.normal(size=r); lg = lg + step * rng.normal(size=c)
    return np.array(Lf), np.array(Lg)
def region(clim, shift, offset_seed, K=13, off=0.03):
    Lf, Lg = clim; rng = np.random.default_rng(offset_seed); of, og = off * rng.normal(size=Lf.shape[1]), off * rng.normal(size=Lg.shape[1])
    Fw = np.exp(Lf[shift:shift + K + 1] + of); Gw = np.exp(Lg[shift:shift + K + 1] + og)
    return Fw / Fw.sum(1, keepdims=True), Gw / Gw.sum(1, keepdims=True)
def events(Fw, Gw, L=20.0, seed=1):
    S = Q.Sys(2, 3); al, be = Q.params(Fw[0], Gw[0], L); x, res, n = Q.solve(S, al, be, seed=seed, target=6)
    if n != 6: return None
    W = Q.Walker(S, Fw, Gw, L).run(x, nsub=40); ev = Q.analyse(W); seq = []
    for e in sorted(ev, key=lambda e: e["t"]):
        if e["kind"] == "collision":
            d, lab = Q.tie_distance(W, e["t"]); seq.append((e["t"], f"{lab[0]}{lab[1][0]}{lab[1][1]}" if d < 1e-6 else "X"))
        elif e["kind"] == "caustic": seq.append((e["t"], "C"))
    return seq
def edit(a, b):
    D = np.zeros((len(a) + 1, len(b) + 1), int); D[:, 0] = range(len(a) + 1); D[0, :] = range(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1): D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    return D[-1, -1] / max(1, len(a), len(b))
def overlap_seq(seq, lo, hi): return [lab for t, lab in seq if lo <= t < hi]
