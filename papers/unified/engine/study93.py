"""Study 93 (PREREG93.md, frozen 2026-11-26): verification against colluding sources. Synthetic only.
Author: Vinay K Awasthi, Johns Hopkins University. Implements PREREG93.md exactly; no discretion beyond it.
Usage: python3 study93.py SEED NINST OUTPREFIX   (registered: 9301 500 reg; smoke: 9399 3 smoke)"""
import sys, json, itertools, numpy as np
from math import comb
from scipy.optimize import linprog
S_, K_ = 4, 8
STATES = np.array(list(itertools.product((0, 1), repeat=K_)))
def instance(seed):
    rng = np.random.default_rng(seed)
    rec = []
    for _ in range(K_):
        r = int(rng.integers(1, 4)); rec.append(frozenset(int(v) for v in rng.choice(S_, size=r, replace=False)))
    cost = [int(c) for c in rng.integers(1, 4, size=K_)]
    while True:
        w = rng.uniform(0, 1, K_); tau = rng.uniform(0, w.sum()); D = (STATES @ w >= tau).astype(int)
        if D.min() != D.max(): break
    xt = STATES[int(rng.integers(0, len(STATES)))]
    return rec, cost, D, xt
def liesets(rec, D, xt, s):
    yt = D[int("".join(map(str, xt)), 2)]
    L = set()
    for Q in itertools.combinations(range(S_), s):
        Qs = set(Q)
        for idx in np.where(D != yt)[0]:
            diff = frozenset(int(i) for i in np.where(STATES[idx] != xt)[0])
            if all(rec[i] <= Qs for i in diff): L.add(diff)
    return [F for F in L if not any(G < F for G in L)]
def audits(cost, B):
    return [frozenset(T) for r in range(K_ + 1) for T in itertools.combinations(range(K_), r) if sum(cost[i] for i in T) <= B]
def value(cost, L, B, want_marginals=False):
    if not L: return 1.0, None, True
    A = audits(cost, B); nA = len(A)
    hit = np.array([[1.0 if (T & F) else 0.0 for T in A] for F in L])
    c = np.zeros(nA + 1); c[-1] = -1
    Aub = np.hstack([-hit, np.ones((len(L), 1))]); Aeq = np.zeros((1, nA + 1)); Aeq[0, :nA] = 1
    r = linprog(c, A_ub=Aub, b_ub=np.zeros(len(L)), A_eq=Aeq, b_eq=[1], bounds=[(0, None)] * nA + [(None, None)], method="highs")
    ok = r.status == 0; V = float(r.x[-1]) if ok else float("nan")
    marg = None
    if want_marginals and ok:
        cc = np.array([sum(cost[i] for i in T) for T in A], float)
        r2 = linprog(cc, A_ub=-hit, b_ub=-(V - 1e-9) * np.ones(len(L)), A_eq=np.ones((1, nA)), b_eq=[1], bounds=[(0, None)] * nA, method="highs")
        ok = ok and r2.status == 0
        if r2.status == 0: marg = [float(sum(p for p, T in zip(r2.x, A) if i in T)) for i in range(K_)]
    return min(max(V, 0.0), 1.0), marg, ok
def run(seed0, n):
    out = []
    for i in range(n):
        rec, cost, D, xt = instance(seed0 * 1000 + i)
        red = [len(r) for r in rec]
        row = {"i": i, "red": red, "cost": cost, "V": {}, "gate_lp": True}
        Ls = {s: liesets(rec, D, xt, s) for s in (1, 2, 3)}
        for s in (1, 2, 3):
            for B in (2, 3, 4, 5, 6, 7):
                V, marg, ok = value(cost, Ls[s], B, want_marginals=(s == 2 and B in (2, 4, 6)))
                row["V"][f"{s},{B}"] = V; row["gate_lp"] &= ok
                if marg is not None: row.setdefault("marg", {})[str(B)] = marg
        # P1 target facet and recorder
        cand = sorted({j for F in Ls[2] for j in F}, key=lambda j: (red[j], cost[j], j))
        cand = [j for j in cand if red[j] < S_]
        row["p1"] = {}
        if cand:
            j = cand[0]; src = min(set(range(S_)) - set(rec[j])); rec2 = list(rec); rec2[j] = rec[j] | {src}
            L2 = liesets(rec2, D, xt, 2)
            for B in (2, 4, 6):
                V2, _, ok = value(cost, L2, B); row["p1"][str(B)] = V2; row["gate_lp"] &= ok
            row["p1_facet"] = j
        V = row["V"]
        row["gate_mono"] = all(V[f"1,{B}"] >= V[f"2,{B}"] - 1e-9 >= V[f"3,{B}"] - 2e-9 for B in (2, 4, 6)) and \
                           all(V[f"{s},2"] <= V[f"{s},4"] + 1e-9 <= V[f"{s},6"] + 2e-9 for s in (1, 2, 3))
        out.append(row)
    return out
def verdicts(rows):
    lines = []; good = [r for r in rows if r["gate_lp"] and r["gate_mono"]]
    bad = len(rows) - len(good); lines.append(f"instances {len(rows)}; gate failures {bad} ({100 * bad / max(1, len(rows)):.1f}%)")
    if bad > 0.05 * len(rows):
        lines.append("STUDY INCONCLUSIVE: more than 5% gate failures"); return lines, {}
    res = {}
    pop1 = [(r, B) for r in good for B in (2, 4, 6) if 1e-9 < r["V"][f"2,{B}"] < 1 - 1e-9 and str(B) in r["p1"]]
    win1 = sum(1 for r, B in pop1 if (r["p1"][str(B)] - r["V"][f"2,{B}"]) > (r["V"][f"2,{B + 1}"] - r["V"][f"2,{B}"]) + 1e-9)
    if len(pop1) < 30: res["S93P1"] = "INCONCLUSIVE"
    else: res["S93P1"] = "PASS" if win1 >= 0.6 * len(pop1) else "FAIL"
    lines.append(f"P1: population {len(pop1)}; recorder beats budget in {win1} ({100 * win1 / max(1, len(pop1)):.1f}%; threshold 60%) -> {res['S93P1']}")
    pop2 = []
    for r in good:
        n1 = sum(1 for v in r["red"] if v == 1)
        if n1 == 0 or n1 == K_: continue
        for B in (2, 4, 6):
            if r["V"][f"2,{B}"] > 1e-9 and r.get("marg", {}).get(str(B)) is not None:
                m = r["marg"][str(B)]; tot = sum(m)
                if tot > 1e-12: pop2.append((sum(m[i] for i in range(K_) if r["red"][i] == 1) / tot, n1 / K_))
    win2 = sum(1 for sh, base in pop2 if sh > base + 1e-12)
    if len(pop2) < 30: res["S93P2"] = "INCONCLUSIVE"
    else: res["S93P2"] = "PASS" if win2 >= 0.7 * len(pop2) else "FAIL"
    lines.append(f"P2: population {len(pop2)}; share above baseline in {win2} ({100 * win2 / max(1, len(pop2)):.1f}%; threshold 70%) -> {res['S93P2']}")
    Z = {s: sum(1 for r in good if r["V"][f"{s},4"] < 1e-9) / len(good) for s in (1, 2)}
    res["S93P3"] = "PASS" if Z[2] - Z[1] >= 0.15 else "FAIL"
    lines.append(f"P3: Z(1) = {Z[1]:.3f}, Z(2) = {Z[2]:.3f}, difference {Z[2] - Z[1]:.3f} (threshold 0.15) -> {res['S93P3']}")
    return lines, res
if __name__ == "__main__":
    seed, n, pre = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    rows = run(seed, n); json.dump(rows, open(f"{pre}_rows.json", "w"))
    if pre == "smoke":
        print(f"smoke: {len(rows)} instances ran; gates", [(r["gate_lp"], r["gate_mono"]) for r in rows])
    else:
        lines, res = verdicts(rows)
        with open("verdicts93.log", "w") as f:
            for l in lines: print(l); f.write(l + "\n")
            for k, v in res.items(): f.write(f"{k} {v}\n")
