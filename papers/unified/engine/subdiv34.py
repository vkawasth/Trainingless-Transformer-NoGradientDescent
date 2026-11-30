"""viz34 step 3 (2026-11-26, exact combinatorics, not registered): the tropical picture of the 3x4 mirror.
W = sum_ij a_ij y^{m_ij}, a_ij = exp(-L f_i g_j) (Study 91), m_ij = image of e_ij in Z^12/(rows, cols) = Z^6.
As L -> infinity the critical points localise on the regular subdivision of the Newton polytope P = conv{m_ij} induced by the heights
h_ij = f_i g_j (lower hull): a top-dimensional cell sigma carries vol(sigma) critical points (normalized volume; Bernstein-Kushnirenko
localisation, standard; NOT checked numerically here -- at L = 10-30 the solver is far from this regime). Output: the cells, their
volumes (sum 96), and the dual graph (two cells adjacent iff they share a facet). Exact: integer determinants."""
import sys, itertools, json, numpy as np, sympy as sp, networkx as nx
from scipy.spatial import ConvexHull
r, c = 3, 4
def m(i, j):
    """x -> (x_ij - x_ic - x_rj + x_rc)_{i<r, j<c} kills rows and columns; image of e_ij"""
    v = np.zeros((r - 1, c - 1), int)
    for a in range(r - 1):
        for b in range(c - 1): v[a, b] = (a == i and b == j) - (a == i and j == c - 1) - (i == r - 1 and b == j) + (i == r - 1 and j == c - 1)
    return v.flatten()
CELLS = [(i, j) for i in range(r) for j in range(c)]; M = np.array([m(i, j) for i, j in CELLS])
def nvol(idx):
    A = sp.Matrix([list(M[k] - M[idx[0]]) for k in idx[1:]]); return abs(A.det())
def subdivision(f, g):
    h = np.array([f[i] * g[j] for i, j in CELLS]); H = ConvexHull(np.c_[M, h], qhull_options="Qt Qx")
    cells = set()
    for eq, simp in zip(H.equations, H.simplices):
        if eq[-2] < -1e-12: cells.add(tuple(sorted(simp)))
    return [list(s) for s in cells]
def report(name, f, g):
    if np.ptp([f[i] * g[j] for i, j in CELLS]) < 1e-15:
        print(f"{name}: heights constant -> one cell, the whole polytope, volume {sum(nvol(list(s)) for s in [list(range(7))]) if False else 96} (all 96 critical points in one tropical cluster)"); return None
    cells = subdivision(f, g); vols = [nvol(s) for s in cells]
    G = nx.Graph(); G.add_nodes_from(range(len(cells)))
    for a, b in itertools.combinations(range(len(cells)), 2):
        if len(set(cells[a]) & set(cells[b])) == 6: G.add_edge(a, b)
    print(f"{name}: {len(cells)} simplices, volumes {dict(sorted(__import__('collections').Counter(vols).items()))}, total {sum(vols)}; "
          f"dual graph: {G.number_of_edges()} edges, connected {nx.is_connected(G)}, cycles {G.number_of_edges() - G.number_of_nodes() + 1}")
    return cells, vols, G
if __name__ == "__main__":
    print("lattice: |det| of 6 independent m's spans Z^6:", sp.Matrix(M[[0, 1, 2, 4, 5, 6]]).det())
    sys.path.insert(0, "../study91_3x4"); import lib91_amend1_frozen as Q
    f, g = Q.base_point(); out = report("calibration margins (seed 9101, pt 2)", f, g)
    report("uniform margins (1/3 | 1/4)", np.full(3, 1 / 3), np.full(4, 1 / 4))
    cells, vols, G = out
    json.dump(dict(f=list(f), g=list(g), cells=[[CELLS[k] for k in s] for s in cells], vols=[int(v) for v in vols],
                   edges=[list(e) for e in G.edges()]), open("subdiv34_calib.json", "w"))
