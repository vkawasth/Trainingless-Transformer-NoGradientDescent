"""Synthetic worked example (no real data): withheld soil-lead data, two agents, one decision maker. Weekly 2x3 tables
(rows: burn site, control site; columns: soil lead low / elevated / high), 12 weeks, 10 samples per site per week.
Public: per-site sample counts and the pooled weekly column histogram (published in aggregate). Agent A holds weeks 1-9 and discloses
weeks 1-2; agent B holds weeks 9-12 and discloses all four; weeks 3-8 are withheld (docstring corrected 2026-11-25). Decision quantities on the whole period:
h1 = P(high | burn), h2 = P(elevated or high | burn); act ('block') if h1 >= THETA1 or h2 >= THETA2."""
import numpy as np, itertools
from scipy.optimize import linprog
SEED, K, NB, NC = 20261125, 12, 10, 14
THETA1, THETA2 = 0.25, 0.55
rng = np.random.default_rng(SEED)
def week_probs(w):
    pb_high = 0.04 + 0.06 * w; pb_el = 0.25; pc_high, pc_el = 0.05, 0.25                 # lead accumulates at the burn site
    return np.array([[1 - pb_el - pb_high, pb_el, pb_high], [1 - pc_el - pc_high, pc_el, pc_high]])
TABLES = np.array([np.vstack([rng.multinomial(NB, week_probs(w)[0]), rng.multinomial(NC, week_probs(w)[1])]) for w in range(K)])
A_HOLDS, A_DISC = list(range(0, 9)), [0, 1]; B_HOLDS, B_DISC = list(range(8, 12)), [8, 9, 10, 11]
COLTOT = TABLES.sum(axis=(0, 1)); N_B, N_C = NB * K, NC * K
TRUE_H = (TABLES[:, 0, 2].sum() / N_B, TABLES[:, 0, 1:].sum() / N_B)
def residual(disclosed):
    D = TABLES[list(disclosed)].sum(0) if disclosed else np.zeros((2, 3), int)
    rr = np.array([N_B, N_C]) - D.sum(1); rc = COLTOT - D.sum(0); return D, rr, rc
def polygon(disclosed):
    """residual 2x3 fibre in (x01, x02) coordinates (burn-elevated, burn-high); vertices (continuous)"""
    D, rr, rc = residual(disclosed)
    # constraints a.x <= b on x = (x01, x02):   x00 = rr0 - x01 - x02 >= 0 ; y0 = rc0 - x00 >= 0 ; y1 = rc1 - x01 >= 0 ; y2 = rc2 - x02 >= 0 ; x >= 0
    A = np.array([[1, 1], [-1, -1], [1, 0], [0, 1], [-1, 0], [0, -1]], float); b = np.array([rr[0], rc[0] - rr[0], rc[1], rc[2], 0, 0], float)
    V = []
    for i, j in itertools.combinations(range(len(A)), 2):
        M = A[[i, j]]
        if abs(np.linalg.det(M)) < 1e-12: continue
        x = np.linalg.solve(M, b[[i, j]])
        if np.all(A @ x <= b + 1e-9): V.append(x)
    V = np.unique(np.round(np.array(V), 9), axis=0); c = V.mean(0); V = V[np.argsort(np.arctan2(V[:, 1] - c[1], V[:, 0] - c[0]))]
    return D, rr, rc, V
def hmap(D, x):                                                                          # (x01, x02) -> (h1, h2)
    return np.array([(D[0, 2] + x[1]) / N_B, (D[0, 1] + D[0, 2] + x[0] + x[1]) / N_B])
def region(disclosed):
    D, rr, rc, V = polygon(disclosed); return np.array([hmap(D, v) for v in V])
def selectors(disclosed):
    D, rr, rc, V = polygon(disclosed); n = rr.sum()
    ind = np.outer(rr, rc) / n if n > 0 else np.zeros((2, 3))                            # maximum entropy (independence) on the residual
    # leximin on the residual fibre: maximise the smallest cell, fix, repeat (LP)
    Aeq = np.zeros((5, 6)); beq = np.r_[rr, rc]
    for i in range(2):
        for j in range(3): Aeq[i, 3 * i + j] = 1; Aeq[2 + j, 3 * i + j] = 1
    fixed = {}; x = None
    for _ in range(6):
        free = [k for k in range(6) if k not in fixed]
        c = np.zeros(7); c[6] = -1; Aub = []; bub = []
        for k in free: row = np.zeros(7); row[k] = -1; row[6] = 1; Aub.append(row); bub.append(0)
        Aeq2 = np.c_[Aeq, np.zeros(5)]; bounds = [(fixed.get(k, 0), fixed.get(k, None)) if k in fixed else (0, None) for k in range(6)] + [(None, None)]
        r = linprog(c, A_ub=np.array(Aub), b_ub=bub, A_eq=Aeq2, b_eq=beq, bounds=bounds, method="highs"); t = r.x[6]; x = r.x[:6]
        for k in free:                                                                    # cells that cannot exceed t are fixed at t
            c2 = np.zeros(7); c2[k] = -1; Aub2 = [row for row in Aub]; r2 = linprog(c2, A_ub=np.array(Aub2), b_ub=bub, A_eq=Aeq2, b_eq=beq, bounds=bounds[:6] + [(t - 1e-9, None)], method="highs")
            if -r2.fun <= t + 1e-7: fixed[k] = t
        if len(fixed) == 6: break
    lex = np.array([fixed.get(k, x[k]) for k in range(6)]).reshape(2, 3)
    return {"maxent": hmap(D, (ind[0, 1], ind[0, 2])), "leximin": hmap(D, (lex[0, 1], lex[0, 2]))}
def band_h1(disclosed):
    R = region(disclosed); return R[:, 0].min(), R[:, 0].max()
def decide(R):
    blk = (R[:, 0] >= THETA1) | (R[:, 1] >= THETA2)
    return "block (identified)" if blk.all() and np.all(R[:, 0] >= THETA1) | np.all(R[:, 1] >= THETA2) else ("proceed (identified)" if (~blk).all() else "open")
if __name__ == "__main__":
    print("true h =", np.round(TRUE_H, 3), "thresholds", THETA1, THETA2)
    for nm, dis in (("A only", A_DISC), ("B only", B_DISC), ("combined", sorted(set(A_DISC) | set(B_DISC))), ("everything", list(range(K)))):
        R = region(dis); s = selectors(dis); print(f"{nm:10s} h1 band [{R[:,0].min():.3f}, {R[:,0].max():.3f}]  h2 band [{R[:,1].min():.3f}, {R[:,1].max():.3f}]  vertices {len(R)}  maxent {np.round(s['maxent'],3)} leximin {np.round(s['leximin'],3)}  -> {decide(R)}")
