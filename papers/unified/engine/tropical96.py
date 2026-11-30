"""viz34 step 2 (2026-11-26, exploratory, not registered): tropical reading of the 96 critical points of the 3x4 mirror.
At a critical point p_ij = u_i + v_j with prod_j p_ij = exp(-L f_i), prod_i p_ij = exp(-L g_j). Put X_ij = -log|p_ij| / L: X has row sums f
and column sums g exactly. Claim checked here: as L grows, X approaches a VERTEX of the transportation polytope T(f, g) (tables >= 0 with
margins f, g), each vertex being hit by exactly one critical point; the support of a nondegenerate vertex is a spanning tree of K_{3,4}.
Exact part: the vertices of T(f, g) are enumerated from the 3^3 4^2 = 432 spanning trees of K_{3,4} (rational arithmetic)."""
import sys, itertools, numpy as np, networkx as nx
from fractions import Fraction as Fr
r, c = 3, 4
def vertices(f, g):
    """vertices of T(f,g): for each spanning tree of K_{r,c}, the unique table supported on it; keep the nonnegative ones"""
    G = nx.complete_bipartite_graph(r, c); out = []
    for T in nx.SpanningTreeIterator(G):
        E = [(min(a, b), max(a, b) - r) for a, b in T.edges()]; F = list(f); Gm = list(g); X = {}; H = nx.Graph([(i, r + j) for i, j in E])
        while H.number_of_edges():
            leaf = next(n for n in H.nodes if H.degree(n) == 1); nb = next(iter(H[leaf]))
            i, j = (leaf, nb - r) if leaf < r else (nb, leaf - r)
            val = F[i] if leaf < r else Gm[j]; X[(i, j)] = val; F[i] -= val; Gm[j] -= val; H.remove_node(leaf)
        if all(x >= 0 for x in X.values()): out.append((tuple(sorted(E)), X))
    return out
if __name__ == "__main__":
    for fn in sys.argv[1:]:
        z = np.load(fn); x, f, g, L = z["x"], z["f"], z["g"], float(z["L"])
        fq = [Fr(a).limit_denominator(10**12) for a in f]; gq = [Fr(a).limit_denominator(10**12) for a in g]
        gq[-1] = sum(fq) - sum(gq[:-1])
        V = vertices(fq, gq); M = np.zeros((len(V), r, c))
        for k, (E, X) in enumerate(V):
            for (i, j), val in X.items(): M[k, i, j] = float(val)
        u = x[:, :r]; v = np.concatenate([x[:, r:], np.zeros((len(x), 1))], 1); P = u[:, :, None] + v[:, None, :]
        Xn = -np.log(np.abs(P)) / L
        D = np.abs(Xn[:, None] - M[None]).max((-1, -2)); nn = D.argmin(1); dist = D.min(1)
        degenerate = sum(1 for E, X in V if any(val == 0 for val in X.values()))
        print(f"{fn}: L={L}  critical points {len(x)}; spanning trees 432; vertices of T(f,g) {len(V)} (degenerate {degenerate}); "
              f"nearest-vertex map injective: {len(set(nn)) == len(x)}; max distance to its vertex {dist.max():.4f}, median {np.median(dist):.4f}")
