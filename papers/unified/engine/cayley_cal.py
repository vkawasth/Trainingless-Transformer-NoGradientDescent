"""CALIBRATION (Study 93 Experiment C): is the stacked 4x3 exponent set a Cayley configuration of the two 2x3 blocks, and what are
the volumes? Exact-ish (Qhull volumes, rounded to integers after normalisation)."""
import itertools, math, numpy as np
from scipy.spatial import ConvexHull
def expo(r, c):
    """exponents m_ij in Z^{(r-1)(c-1)} as in QF1: basis cells (i<r-1, j<c-1)"""
    B = [(i, j) for i in range(r - 1) for j in range(c - 1)]; m = {}
    for (i, j) in B: e = np.zeros(len(B), int); e[B.index((i, j))] = 1; m[(i, j)] = e
    for i in range(r - 1): m[(i, c - 1)] = -sum(m[(i, j)] for j in range(c - 1))
    for j in range(c): m[(r - 1, j)] = -sum(m[(i, j)] for i in range(r - 1))
    return m
def nvol(P):
    P = np.array(P, float); d = np.linalg.matrix_rank(P - P[0])
    if d < P.shape[1]:
        U, S, Vt = np.linalg.svd(P - P[0]); Q = (P - P[0]) @ Vt[:d].T                 # volume in its own affine span (lattice index ignored)
        return ConvexHull(Q).volume * math.factorial(d), d
    return ConvexHull(P).volume * math.factorial(d), d
for (r, c) in ((2, 3), (3, 3), (3, 4), (4, 3)):
    m = expo(r, c); v, d = nvol(list(m.values())); print(f"{r}x{c}: dim {d}, normalised volume {v:.3f}")
# stacked 4x3: rows 0,1 = region 1 (seeded, unseeded), rows 2,3 = region 2; blocks = rows {0,1} and {2,3}
m = expo(4, 3); B1 = [m[(i, j)] for i in (0, 1) for j in range(3)]; B2 = [m[(i, j)] for i in (2, 3) for j in range(3)]
# a Cayley split needs an affine function h with h = 0 on B1 and h = 1 on B2
A = np.array([np.r_[x, 1] for x in B1 + B2], float); y = np.r_[np.zeros(6), np.ones(6)]
sol, res, rk, _ = np.linalg.lstsq(A, y, rcond=None); print("Cayley split (affine h: 0 on block 1, 1 on block 2): residual", float(np.abs(A @ sol - y).max()))
v1, d1 = nvol(B1); v2, d2 = nvol(B2); print(f"block dims {d1}, {d2}; block volumes in own span {v1:.3f}, {v2:.3f}")
# mixed volumes: project both blocks to the level set of h (4-dim), compute vol(l1 P1 + l2 P2) for several l and fit
h = sol[:-1]; hn = h / np.linalg.norm(h); Pr = lambda X: [x - (x @ hn) * hn for x in X]
U, S, Vt = np.linalg.svd(np.array(Pr(B1 + B2)) - Pr(B1)[0]); basis = Vt[:4]
P1 = np.array(Pr(B1)) @ basis.T; P2 = np.array(Pr(B2)) @ basis.T
def mink(l1, l2): return ConvexHull(np.array([l1 * a + l2 * b for a in P1 for b in P2])).volume
ls = [(1, t) for t in (0.5, 1, 1.5, 2, 3)]; M = np.array([[math.comb(4, k) * l2 ** (4 - k) * l1 ** k for k in range(5)] for l1, l2 in ls]); vals = np.array([mink(*l) for l in ls])
coef = np.linalg.lstsq(M, vals, rcond=None)[0]                     # vol(l1 P1 + l2 P2) = sum_k C(4,k) MV(P1^k, P2^{4-k}) l1^k l2^{4-k}
print("mixed volumes MV(P1^k, P2^{4-k}), k=0..4 (Euclidean, in the projected lattice):", np.round(coef, 4))
print("sum_k MV * 4! / (normalising) -> compare with the 4x3 normalised volume above")
