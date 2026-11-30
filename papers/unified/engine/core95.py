#!/usr/bin/env python3
"""Study 95 core: generator (reads the held-out truth), the decision maker's pipeline (orders <= 2) and the country maker's
pipeline (orders <= 3), which read ONLY the generated data and public95.json, and the comparator (reads truth).

Weather category per state and occasion: X = 2*b + j in {0: dry, 1: normal, 2: above-normal, 3: extreme}.
  border channel b: Gaussian fronts F_e ~ N(0,1) on every true border e; b_s = 1[sum_{e ni s} F_e + sigma * xi_s > 0].
  junction channel j: per occasion a random state-disjoint set of junctions is activated (greedy in random order, each with
  probability pi_act); in an active junction with states s_1..s_m (random order), j_1..j_{m-1} are uniform and
  j_m = j_1 xor ... xor j_{m-1} xor Z, Z ~ Bernoulli(eps); all other j are uniform.
Border offsets: potentials x*_s ~ N(0,1); every pair (s,t) has a measured offset x*_s - x*_t + N(0, tau^2); K borders
(held out) carry an added tamper Delta.
"""
import json, os, itertools
import numpy as np
from scipy.stats import chi2
HERE = os.path.dirname(os.path.abspath(__file__))

def load_public():
    return json.load(open(os.path.join(HERE, "public95.json")))

# ============================================================== generator (truth-aware)
def generate(seed, N, sigma, pi_act, eps, tau, K_tamper, Delta):
    truth = json.load(open(os.path.join(HERE, "truth95.json")))
    pub = load_public(); S = pub["states"]; idx = {s: i for i, s in enumerate(S)}; n = len(S)
    rng = np.random.default_rng(seed)
    E = [(idx[a], idx[b]) for a, b in truth["adjacency"]]
    J = [[idx[s] for s in j] for j in truth["tripoints"] + truth["quadripoints"]]
    inc = np.zeros((n, len(E)))
    for k, (a, b) in enumerate(E):
        inc[a, k] = inc[b, k] = 1
    F = rng.standard_normal((N, len(E)))
    bbit = ((F @ inc.T + sigma * rng.standard_normal((N, n))) > 0).astype(int)
    jbit = rng.integers(0, 2, size=(N, n))
    active_count = np.zeros(len(J))
    for t in range(N):
        used = np.zeros(n, bool)
        for k in rng.permutation(len(J)):
            if rng.random() < pi_act and not used[J[k]].any():
                used[J[k]] = True; active_count[k] += 1
                members = list(rng.permutation(J[k]))
                bits = rng.integers(0, 2, size=len(members) - 1)
                z = int(rng.random() < eps)
                for m, bt in zip(members[:-1], bits):
                    jbit[t, m] = bt
                jbit[t, members[-1]] = (int(bits.sum()) + z) % 2
    X = 2 * bbit + jbit
    pot = rng.standard_normal(n)
    off = pot[:, None] - pot[None, :] + tau * rng.standard_normal((n, n))
    off = (off - off.T) / 2 * np.sqrt(2)            # antisymmetric, noise sd tau on each pair
    tamper = [E[k] for k in rng.choice(len(E), size=K_tamper, replace=False)]
    for a, b in tamper:
        off[a, b] += Delta; off[b, a] -= Delta
    data = {"X": X, "offsets": off}
    hidden = {"tampered": tamper, "activation_rate": active_count / N}
    return data, hidden

# ============================================================== helpers (no truth)
def pair_tables(X):
    N, n = X.shape
    T = {}
    for a, b in itertools.combinations(range(n), 2):
        T[(a, b)] = np.bincount(4 * X[:, a] + X[:, b], minlength=16).reshape(4, 4)
    return T

def dependence_effect_stat(tab):
    """N * ||E||^2_Fisher for the empirical kernel: equals Pearson's X^2 (df 9)."""
    N = tab.sum(); p = tab / N; pa = p.sum(1, keepdims=True); pb = p.sum(0, keepdims=True); e = pa * pb
    m = e > 0
    return N * (((p - e) ** 2)[m] / e[m]).sum()

def bh(pvals, q):
    """Benjamini-Hochberg: return boolean rejections."""
    p = np.asarray(pvals); m = len(p); order = np.argsort(p)
    thresh = q * (np.arange(1, m + 1)) / m
    below = p[order] <= thresh
    k = np.max(np.nonzero(below)[0]) + 1 if below.any() else 0
    rej = np.zeros(m, bool); rej[order[:k]] = True
    return rej

def ipf_no3(tab, it=300):
    """fit the no-three-way-interaction log-linear model to a 4x4x4 table by iterative proportional fitting"""
    fit = np.full(tab.shape, tab.sum() / tab.size, dtype=float)
    m01, m02, m12 = tab.sum(2), tab.sum(1), tab.sum(0)
    for _ in range(it):
        fit *= (m01 / np.maximum(fit.sum(2), 1e-300))[:, :, None]
        fit *= (m02 / np.maximum(fit.sum(1), 1e-300))[:, None, :]
        fit *= (m12 / np.maximum(fit.sum(0), 1e-300))[None, :, :]
    return fit

def g2_three_way(X, tri):
    a, b, c = tri
    tab = np.bincount(16 * X[:, a] + 4 * X[:, b] + X[:, c], minlength=64).reshape(4, 4, 4).astype(float)
    fit = ipf_no3(tab)
    m = tab > 0
    return 2 * (tab[m] * np.log(tab[m] / fit[m])).sum()

# ============================================================== decision maker: orders <= 2
def dm_pipeline(data, q=0.05):
    X = data["X"]; n = X.shape[1]
    T = pair_tables(X)
    pairs = list(T); stats = np.array([dependence_effect_stat(T[k]) for k in pairs])
    pv = chi2.sf(stats, 9)
    rej = bh(pv, q)
    edges = [pairs[i] for i in range(len(pairs)) if rej[i]]
    # topological completion (planarity prior): candidate junctions = triangles of the inferred graph
    nb = {i: set() for i in range(n)}
    for a, b in edges:
        nb[a].add(b); nb[b].add(a)
    tri = sorted({tuple(sorted((a, b, c))) for a, b in edges for c in nb[a] & nb[b]})
    # matching: least-squares potentials on the inferred graph from the measured offsets; residual = cycle-space component
    off = data["offsets"]
    D = np.zeros((len(edges), n)); y = np.zeros(len(edges))
    for k, (a, b) in enumerate(edges):
        D[k, a], D[k, b] = 1, -1; y[k] = off[a, b]
    x, *_ = np.linalg.lstsq(D, y, rcond=None)
    r = y - D @ x
    # standardized residuals: r = (I - P) y, Var(r_k) = tau^2 (I - P)_kk; tau estimated from the residual sum of squares
    P = D @ np.linalg.pinv(D)
    lev = 1 - np.diag(P)
    # robust scale (tampered borders must not inflate it): 1.4826 * median |r_k| / sqrt(lev_k) over edges in some cycle
    inc = lev > 1e-9
    tau_hat = 1.4826 * np.median(np.abs(r[inc]) / np.sqrt(lev[inc])) if inc.any() else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(lev > 1e-9, r / (tau_hat * np.sqrt(lev)), 0.0)
    return {"edges": edges, "pvals": dict(zip(pairs, pv)), "triangles": tri, "residual_z": dict(zip(edges, z)),
            "leverage": dict(zip(edges, lev)), "tau_hat": tau_hat}

# ============================================================== country maker: orders <= 3
def cm_pipeline(data, dm, q=0.05):
    X = data["X"]
    cand = dm["triangles"]           # the country maker also sees order 2, so it tests the triangles of the order-2 graph
    stats = np.array([g2_three_way(X, t) for t in cand])
    pv = chi2.sf(stats, 27)
    rej = bh(pv, q) if len(cand) else np.zeros(0, bool)
    return {"junctions": [cand[i] for i in range(len(cand)) if rej[i]], "pvals": dict(zip(cand, pv))}

def _resid(edges, off, n):
    D = np.zeros((len(edges), n)); y = np.zeros(len(edges))
    for k, (a, b) in enumerate(edges):
        D[k, a], D[k, b] = 1, -1; y[k] = off[a, b]
    P = D @ np.linalg.pinv(D); r = y - P @ y; lev = 1 - np.diag(P)
    return r, lev

def flag_tamper(dm, zcrit, data=None, max_flags=None):
    """least-absolute-deviation (L1) fit of potentials on the decision maker's graph (an LP); sparse tampering leaves large
    residuals on the tampered borders and small ones elsewhere. Flag |residual| > zcrit * robust scale, where the scale is
    1.4826 * median |residual| over borders that lie on a cycle of the graph. Bridges (leverage 0) can never be flagged:
    their residual is identically 0 (prop:offsetobs)."""
    from scipy.optimize import linprog
    off = data["offsets"]; n = off.shape[0]; edges = list(dm["edges"]); m = len(edges)
    # variables: x (n, free), s+ (m), s- (m); minimize sum s+ + s-; constraint x_a - x_b + s+ - s- = y
    A = np.zeros((m, n + 2 * m)); y = np.zeros(m)
    for k, (a, b2) in enumerate(edges):
        A[k, a], A[k, b2] = 1, -1; A[k, n + k] = 1; A[k, n + m + k] = -1; y[k] = off[a, b2]
    c = np.r_[np.zeros(n), np.ones(2 * m)]
    bounds = [(None, None)] * n + [(0, None)] * (2 * m)
    res = linprog(c, A_eq=A, b_eq=y, bounds=bounds, method="highs")
    x = res.x[:n]; r = np.array([y[k] - (x[a] - x[b2]) for k, (a, b2) in enumerate(edges)])
    lev = np.array([dm["leverage"][tuple(e)] for e in edges])
    on_cycle = lev > 1e-9
    nz = on_cycle & (np.abs(r) > 1e-9)          # an L1 fit is a vertex solution: about n-1 residuals are exactly 0
    scale = 1.4826 * np.median(np.abs(r[nz])) if nz.any() else np.nan
    return [edges[k] for k in range(m) if on_cycle[k] and abs(r[k]) > zcrit * scale]

# ============================================================== comparator (reads truth)
def compare(dm, cm, hidden, tamper_flags):
    truth = json.load(open(os.path.join(HERE, "truth95.json"))); pub = load_public()
    idx = {s: i for i, s in enumerate(pub["states"])}
    Etrue = {tuple(sorted((idx[a], idx[b]))) for a, b in truth["adjacency"]}
    Jtrue = {tuple(sorted(idx[s] for s in j)) for j in truth["tripoints"]}
    quad = {tuple(sorted(idx[s] for s in j)) for j in truth["quadripoints"]}
    pc = {tuple(sorted((idx[a], idx[b]))) for a, b in truth["point_contacts"]}
    bridges = {tuple(sorted((idx[a], idx[b]))) for a, b in truth["bridges"]}
    Edm = set(map(tuple, map(sorted, dm["edges"]))); Tdm = set(dm["triangles"]); Jcm = set(cm["junctions"])
    tam = {tuple(sorted(e)) for e in hidden["tampered"]}; fl = {tuple(sorted(e)) for e in tamper_flags}
    def pr(found, true):
        tp = len(found & true)
        return {"tp": tp, "found": len(found), "true": len(true), "recall": tp / max(len(true), 1),
                "fdp": (len(found) - tp) / max(len(found), 1)}
    return {"edges_dm": pr(Edm, Etrue), "point_contacts_called_edges": sorted(pc & Edm),
            "junctions_dm_topological": pr(Tdm, Jtrue), "junctions_cm_data": pr(Jcm, Jtrue),
            "quadripoint_triples_called_by_cm": sorted(t for t in Jcm if any(set(t) <= set(qd) for qd in quad)),
            "tamper": pr(fl, tam), "tampered_bridges": sorted(tam & bridges),
            "tampered_detectable": sorted(tam - bridges)}

# ============================================================== stage D: wedge up, contraction down, through the real hierarchy
UB = np.array([-1, -1, 1, 1]) / 2.0     # "wetter" lever (border bit up)
UJ = np.array([-1, 1, -1, 1]) / 2.0     # junction-bit lever
def _ext(vecs):
    out = {(): 1.0}
    for v in vecs:
        new = {}
        for I, a in out.items():
            for i, c in enumerate(v):
                if c == 0 or i in I:
                    continue
                K = I + (i,); sgn = (-1) ** sum(1 for x in I if x > i)
                key = tuple(sorted(K)); new[key] = new.get(key, 0) + sgn * a * c
        out = new
    return out
def _add(*As):
    o = {}
    for A in As:
        for k, v in A.items():
            o[k] = o.get(k, 0) + v
    return o
def _ip(u, v, p):
    return float(np.sum(u * v / p))
def _ip2(A, B, p):
    g = lambda a, b: (1 / p[a]) if a == b else 0
    return sum(x * y * (g(I[0], J[0]) * g(I[1], J[1]) - g(I[0], J[1]) * g(I[1], J[0])) for I, x in A.items() for J, y in B.items())
def _interior(c, A, p):
    out = np.zeros(len(p))
    for (a, b), x in A.items():
        out[b] += x * c[a] / p[a]; out[a] -= x * c[b] / p[b]
    return out
def _kernel(src, dst, alpha=0.5):
    T = np.bincount(4 * src + dst, minlength=16).reshape(4, 4) + alpha
    return T / T.sum(1, keepdims=True), np.bincount(src, minlength=4) / len(src)
def _minnorm(K, p_src, target):
    m = K.shape[0]
    C = np.vstack([K.T, np.ones((1, m))]); d = np.r_[target, 0.0]; Dp = np.diag(p_src)
    return Dp @ C.T @ np.linalg.pinv(C @ Dp @ C.T) @ d

def hierarchy_stage(data, order_cap, n_perm=200, seed=0):
    """centres: division D_d = 2*maj(b) + maj(j) over its states; country C = 2*maj_states(b) + maj_states(j).
    Branch effects at the country: a_d = u_d K_d with lever u_d = cos(phi_d) UB + sin(phi_d) UJ, phi_d = 2 pi d / 9
    (public division order). Weights w_I = product of division sizes. Aggregates up to order_cap, each with a permutation
    p-value (occasions shuffled independently per division). For order_cap >= 2: the order-2 requirement R = 2 A^(2) is
    allocated down by the rescaled contraction (prop:contractround), minimal-norm right inverses (prop:bayesadj) and a
    minimal-norm split to the states, then rebuilt upward; returns the relative round-trip error."""
    pub = load_public(); S = pub["states"]; X = data["X"]; N = X.shape[0]
    divs = sorted(set(pub["division"].values())); members = {d: [i for i, s in enumerate(S) if pub["division"][s] == d] for d in divs}
    b, j = X // 2, X % 2
    def maj(M):
        return (M.mean(1) > 0.5).astype(int)
    D = {d: 2 * maj(b[:, members[d]]) + maj(j[:, members[d]]) for d in divs}
    C = 2 * maj(b) + maj(j)
    pC = np.bincount(C, minlength=4) / N + 1e-12
    size = {d: len(members[d]) for d in divs}
    lever = {d: np.cos(2 * np.pi * k / 9) * UB + np.sin(2 * np.pi * k / 9) * UJ for k, d in enumerate(divs)}
    def aggregates(Dmap):
        a = {d: lever[d] @ _kernel(Dmap[d], C)[0] for d in divs}
        out = {1: _add(*[{(i,): size[d] * a[d][i] for i in range(4)} for d in divs])}
        for k in range(2, order_cap + 1):
            out[k] = _add(*[{key: v * np.prod([size[d] for d in I]) for key, v in _ext([a[d] for d in I]).items()}
                            for I in itertools.combinations(divs, k)])
        return out, a
    obs, arr = aggregates(D)
    norm = lambda A: np.sqrt(sum(v * v for v in A.values()))
    rng = np.random.default_rng(seed); null = {k: [] for k in obs}
    for _ in range(n_perm):
        Dp = {d: D[d][rng.permutation(N)] for d in divs}
        o, _ = aggregates(Dp)
        for k in o:
            null[k].append(norm(o[k]))
    pval = {k: (1 + sum(x >= norm(obs[k]) for x in null[k])) / (1 + n_perm) for k in obs}
    result = {"norms": {k: norm(obs[k]) for k in obs}, "pvals": pval}
    if order_cap >= 2:
        A2 = {k: v for k, v in obs[2].items()}
        R = {k: 2 * v for k, v in A2.items()}
        # contexts and the rescaled contraction (decomposable in dim T_C = 3)
        W = {(d1, d2): size[d1] * size[d2] for d1, d2 in itertools.combinations(divs, 2)}
        ctx = {}
        for i, d in enumerate(divs):
            c = np.zeros(4)
            for e in divs[i + 1:]:
                c += W[(d, e)] * arr[e]
            for e in divs[:i]:
                c -= W[(e, d)] * arr[e]
            ctx[d] = c
        ah = {d: _interior(ctx[d], R, pC) for d in divs}
        A_ah = _add(*[{k: W[(d1, d2)] * v for k, v in _ext([ah[d1], ah[d2]]).items()} for d1, d2 in itertools.combinations(divs, 2)])
        kappa = _ip2(A_ah, R, pC) / _ip2(R, R, pC)
        result["kappa"] = kappa
        if kappa > 0:
            ah = {d: ah[d] / np.sqrt(kappa) for d in divs}
            rebuilt = {}
            for d in divs:
                Kd, pD = _kernel(D[d], C)
                v = _minnorm(Kd, pD + 1e-12, ah[d])                     # division change with v K_d = a_hat_d
                # split among the states (order-1 average): sum_s (1/|d|) u_s K_s = v
                Ks = [_kernel(X[:, s], D[d]) for s in members[d]]
                M = np.hstack([K.T / size[d] for K, _ in Ks]); m = len(Ks)
                Cc = np.vstack([M, np.kron(np.eye(m), np.ones((1, 4)))])
                Dp = np.diag(np.concatenate([ps + 1e-12 for _, ps in Ks]))
                u = Dp @ Cc.T @ np.linalg.pinv(Cc @ Dp @ Cc.T) @ np.r_[v, np.zeros(m)]
                v_back = M @ u
                rebuilt[d] = v_back @ Kd
            R_back = _add(*[{k: W[(d1, d2)] * v for k, v in _ext([rebuilt[d1], rebuilt[d2]]).items()} for d1, d2 in itertools.combinations(divs, 2)])
            err = np.sqrt(sum((R_back.get(k, 0) - R.get(k, 0)) ** 2 for k in set(R) | set(R_back))) / max(norm(R), 1e-300)
            result["round_trip_rel_error"] = err
    return result
