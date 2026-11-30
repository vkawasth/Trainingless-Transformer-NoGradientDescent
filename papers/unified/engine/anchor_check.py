"""EXPLORATORY: with an honest duplicate report on the masked pair, is CF exactly TV(masked table, honest table)?"""
import itertools, numpy as np
from expD_cal import joint, pair, anti, mix, linprog
rng = np.random.default_rng(9322); diffs = []; tvs = []
for m in (0.1, 0.25, 0.5, 0.75, 1.0):
    for _ in range(100):
        J = joint(4); H = pair(J, 2, 0); T = mix(H, anti(H), m)
        ctx = [((0, 1), pair(J, 0, 1)), ((1, 2), pair(J, 1, 2)), ((2, 0), T), ((2, 0), H)]
        G = list(itertools.product((0, 1), repeat=3)); A = []; b = []
        for (a, bb), Tab in ctx:
            for (x, y), p in Tab.items(): A.append([1.0 if (g[a] == x and g[bb] == y) else 0.0 for g in G]); b.append(p)
        cf = 1 + linprog(-np.ones(len(G)), A_ub=A, b_ub=b, bounds=(0, None), method="highs").fun
        tv = 0.5 * sum(abs(T[k] - H[k]) for k in T); diffs.append(cf - tv); tvs.append(tv)
print(f"CF - TV over 500 cases: min {min(diffs):.2e}, max {max(diffs):.2e}; TV range {min(tvs):.3f}-{max(tvs):.3f}")
