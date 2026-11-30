#!/usr/bin/env python3
"""Study 96 core: Fisher-metric tripoints on the real US tiling (planes-first model).

Junction cells: the 57 tripoints of truth95.json (the Four Corners quadripoint is excluded and reported). Each cell v has a
4-state law p_v; its tangent space T_v (dimension 3) carries the Fisher metric. Each incident tile i (4-state law p_i)
influences the cell through a rank-2 dependence effect whose image is the tile's plane S_{i,v} in T_v:
    P(Y_v = . | x_1, x_2, x_3) = p_v + kappa * sum_i ( f1_i(x_i) s1_i + f2_i(x_i) s2_i ),
with (s1_i, s2_i) a Fisher-orthonormal basis of S_{i,v} and f1_i, f2_i mean-zero, unit-variance, uncorrelated under p_i.
Then P(Y_v | X_i) - p_v has rows in S_{i,v} (tiles independent), so S_{i,v} is estimable from the pairwise (tile, cell) table.

Planes: round 0 = each tile's preferred plane (its local best). The country maker (CM) estimates every plane, computes the
normalized Fisher volume of the three Fisher normals, and calls a junction open if it exceeds tau. For a junction called
open it broadcasts the best common line (the Fisher direction closest to the three estimated planes); a broadcast line is
never changed afterwards. Each tile complies with probability c per round (for all its broadcast junctions): its plane
becomes the plane containing the broadcast line closest to its current plane. A decision maker (DM) sees only that each of
its borders works (pairwise meets of distinct planes are always lines), so the naive DM view is "every junction closes".
"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
T95 = os.path.join(HERE, "..", "study95_tiling", "truth95.json")
BASIS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]], float)   # columns span T (sum zero)

def fisher_frame(p):
    """W (4x3): columns a Fisher-orthonormal basis of T_p"""
    G = BASIS.T @ np.diag(1 / p) @ BASIS
    L = np.linalg.cholesky(G)
    return BASIS @ np.linalg.inv(L).T                    # columns orthonormal in the Fisher metric
def to_w(v, p):
    """whitened (Fisher-orthonormal) coordinates of a tangent vector v in R^4"""
    W = fisher_frame(p); return W.T @ np.diag(1 / p) @ v
def from_w(c, p):
    return fisher_frame(p) @ c

def unit(x):
    return x / np.linalg.norm(x)
def plane_normal_w(Pw):
    """Pw: 3x2 whitened spanning vectors -> unit normal (whitened)"""
    return unit(np.cross(Pw[:, 0], Pw[:, 1]))
def nvol(normals_w):
    return abs(np.linalg.det(np.column_stack([unit(n) for n in normals_w])))
def best_line_w(normals_w):
    M = sum(np.outer(unit(n), unit(n)) for n in normals_w); w, V = np.linalg.eigh(M); return V[:, 0]
def comply_w(Pw, line_w):
    """plane containing line_w closest to the plane spanned by Pw (whitened coordinates)"""
    Q, _ = np.linalg.qr(Pw)
    proj = Q @ (Q.T @ line_w)
    if np.linalg.norm(proj) < 1e-12:
        m = Q[:, 0]
    else:
        m = Q @ np.array([-(Q.T @ proj)[1], (Q.T @ proj)[0]])   # in the plane, orthogonal to the projected line
    return np.column_stack([unit(line_w), unit(m - (m @ unit(line_w)) * unit(line_w))])

def plane_angle(P, Q):
    """largest Fisher principal angle between two planes (whitened coordinates)"""
    a, _ = np.linalg.qr(P); b, _ = np.linalg.qr(Q)
    return float(np.arccos(np.clip(np.linalg.svd(a.T @ b, compute_uv=False).min(), -1, 1)))
def line_angle(l, m):
    return float(np.arccos(np.clip(abs(unit(l) @ unit(m)), 0, 1)))

class Country:
    def __init__(self, seed):
        t = json.load(open(T95)); self.S = t["states"]; self.names = t["names"]
        idx = {s: i for i, s in enumerate(self.S)}
        self.J = [tuple(idx[s] for s in j) for j in t["tripoints"]]
        rng = np.random.default_rng(seed)
        self.p_tile = rng.dirichlet(20 * np.ones(4), size=len(self.S))
        self.p_cell = rng.dirichlet(20 * np.ones(4), size=len(self.J))
        self.f = {}
        for v, j in enumerate(self.J):
            for i in j:
                p = self.p_tile[i]
                Z = rng.standard_normal((4, 2)); Z -= p @ Z                     # mean zero under p
                C = Z.T @ np.diag(p) @ Z; Lc = np.linalg.cholesky(C)
                self.f[(i, v)] = Z @ np.linalg.inv(Lc).T                       # unit variance, uncorrelated under p
        self.pref = {(i, v): np.linalg.qr(rng.standard_normal((3, 2)))[0] for v, j in enumerate(self.J) for i in j}
        self.plane = dict(self.pref)                                          # current planes (whitened coords)
        self.broadcast = {}                                                    # v -> line (whitened)
        self.first = {}                                                        # junction -> round of first broadcast
        self.cost = {}                                                         # (tile, junction) -> Fisher angle moved
        # admissible effect scale per cell, independent of the planes: |s_k| <= sqrt(p_k) for a Fisher-unit s, so
        # kappa_v * sum_i max_x(|f1_i(x)| + |f2_i(x)|) < min_k sqrt(p_k) keeps every conditional law positive
        self.kmax = np.array([np.sqrt(self.p_cell[v]).min()
                              / sum(np.abs(self.f[(i, v)]).sum(1).max() for i in j) for v, j in enumerate(self.J)])
    def true_vol(self, v):
        return nvol([plane_normal_w(self.plane[(i, v)]) for i in self.J[v]])
    def ideal_line(self, v):
        return best_line_w([plane_normal_w(self.pref[(i, v)]) for i in self.J[v]])
    def sample(self, v, N, rng, rho):
        """rho in (0, 1): effect scale as a fraction of the admissible maximum kmax[v]"""
        p = self.p_cell[v]; tiles = self.J[v]; kappa = rho * self.kmax[v]
        X = np.column_stack([rng.choice(4, size=N, p=self.p_tile[i]) for i in tiles])
        probs = np.tile(p, (N, 1))
        for k, i in enumerate(tiles):
            Pw = self.plane[(i, v)]
            s = np.column_stack([from_w(Pw[:, 0], p), from_w(Pw[:, 1], p)])          # Fisher-orthonormal basis of the plane in R^4
            probs += kappa * (self.f[(i, v)][X[:, k]] @ s.T)
        assert probs.min() > 0, "rho too large"
        u = rng.random(N)[:, None]
        Y = (u > np.cumsum(probs, 1)).sum(1)
        return X, Y

def estimate_planes(X, Y, alpha=0.5):
    """Fisher-weighted PCA of the tile-to-cell dependence effects: returns whitened normals (one per tile)"""
    N = len(Y); pv = (np.bincount(Y, minlength=4) + alpha) / (N + 4 * alpha)
    normals = []
    for k in range(X.shape[1]):
        T = np.bincount(4 * X[:, k] + Y, minlength=16).reshape(4, 4) + alpha
        px = T.sum(1) / T.sum(); K = T / T.sum(1, keepdims=True)
        rows = np.array([to_w(K[x] - pv, pv) * np.sqrt(px[x]) for x in range(4)])     # 4x3, whitened, weighted
        _, sv, Vt = np.linalg.svd(rows)
        normals.append(Vt[2])
    return normals, pv

def run_rounds(seed, c, N, rho, tau, rounds=2):
    """returns per round: true volumes, CM volumes and calls, closure truth; plus compliance record"""
    rng = np.random.default_rng(seed + 7919)
    C = Country(seed)
    hist = []
    def observe():
        vols, calls, est_lines = [], [], []
        for v in range(len(C.J)):
            X, Y = C.sample(v, N, rng, rho)
            nw, pv = estimate_planes(X, Y)
            vol = nvol(nw); vols.append(vol); calls.append(vol > tau); est_lines.append(best_line_w(nw))
        return np.array(vols), np.array(calls), est_lines
    truth_vol = np.array([C.true_vol(v) for v in range(len(C.J))])
    vols, calls, lines = observe()
    hist.append(dict(true_vol=truth_vol, cm_vol=vols, cm_open=calls))
    for r in range(1, rounds + 1):
        for v in range(len(C.J)):
            if calls[v] and v not in C.broadcast:
                C.broadcast[v] = lines[v]                      # the line is fixed once broadcast
                C.first[v] = r
        comply = rng.random(len(C.S)) < c
        for v, line in C.broadcast.items():
            for i in C.J[v]:
                if comply[i]:
                    new = comply_w(C.plane[(i, v)], line)
                    C.cost[(i, v)] = C.cost.get((i, v), 0.0) + plane_angle(C.plane[(i, v)], new)
                    C.plane[(i, v)] = new
        truth_vol = np.array([C.true_vol(v) for v in range(len(C.J))])
        vols, calls, lines = observe()
        hist.append(dict(true_vol=truth_vol, cm_vol=vols, cm_open=calls, complied=comply.copy()))
    return C, hist
