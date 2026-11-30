"""Study 94 (PREREG94.md, frozen 2026-11-26): redundancy above the coalition size. Synthetic only.
Author: Vinay K Awasthi, Johns Hopkins University. Reuses the frozen Study 93 generator and LP (study93.py, imported unchanged).
Usage: python3 study94.py SEED NINST OUTPREFIX   (registered: 9401 1000 reg; smoke: 9499 3 smoke)"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "study93_collusion"))
from study93 import instance, liesets, value, S_, K_
BUDGETS = (1, 2, 3)
def run(seed0, n):
    rows = []
    for i in range(n):
        rec, cost, D, xt = instance(seed0 * 1000 + i)
        red = [len(r) for r in rec]; row = {"i": i, "red": red, "cost": cost, "V": {}, "gate_lp": True}
        Ls = {s: liesets(rec, D, xt, s) for s in (1, 2, 3)}
        for s in (1, 2, 3):
            for B in (1, 2, 3, 4):
                V, _, ok = value(cost, Ls[s], B); row["V"][f"{s},{B}"] = V; row["gate_lp"] &= ok
        L2 = Ls[2]; cnt = {j: sum(1 for F in L2 if j in F) for j in range(K_)}
        cand = [j for j in range(K_) if cnt[j] > 0 and red[j] <= 2]
        row["lift"] = {}
        if cand:
            j = sorted(cand, key=lambda j: (-cnt[j], cost[j], j))[0]
            rec2 = list(rec); add = sorted(set(range(S_)) - set(rec[j]))
            new = set(rec[j])
            for src in add:
                if len(new) >= 3: break
                new.add(src)
            rec2[j] = frozenset(new)
            Lnew = liesets(rec2, D, xt, 2)
            row["target"] = j; row["forced"] = all(j in F for F in L2)
            for B in BUDGETS:
                V2, _, ok = value(cost, Lnew, B); row["lift"][str(B)] = V2; row["gate_lp"] &= ok
        V = row["V"]
        g1 = all(V[f"1,{B}"] >= V[f"2,{B}"] - 1e-9 and V[f"2,{B}"] >= V[f"3,{B}"] - 1e-9 for B in (1, 2, 3, 4)) and \
             all(V[f"{s},{B}"] <= V[f"{s},{B + 1}"] + 1e-9 for s in (1, 2, 3) for B in (1, 2, 3))
        g3 = all(row["lift"][str(B)] >= V[f"2,{B}"] - 1e-9 for B in BUDGETS) if row["lift"] else True
        row["gate_mono"] = g1; row["gate_lift"] = g3
        rows.append(row)
    return rows
def verdicts(rows):
    L = []; good = [r for r in rows if r["gate_lp"] and r["gate_mono"] and r["gate_lift"]]
    bad = len(rows) - len(good); L.append(f"instances {len(rows)}; gate failures {bad} ({100 * bad / len(rows):.1f}%)")
    if bad > 0.05 * len(rows): L.append("STUDY INCONCLUSIVE"); return L, {}
    res = {}
    allpairs = [(r, B) for r in good for B in BUDGETS if 1e-9 < r["V"][f"2,{B}"] < 1 - 1e-9 and r["lift"]]
    forced = [(r, B) for r, B in allpairs if r["forced"]]; pop = [(r, B) for r, B in allpairs if not r["forced"]]
    L.append(f"pairs with 0 < V(2,B) < 1 and a target: {len(allpairs)}; forced wins excluded (F3): {len(forced)}; population {len(pop)}")
    drec = [r["lift"][str(B)] - r["V"][f"2,{B}"] for r, B in pop]; dbud = [r["V"][f"2,{B + 1}"] - r["V"][f"2,{B}"] for r, B in pop]
    w1 = sum(1 for a, b in zip(drec, dbud) if a > b + 1e-9); w2 = sum(1 for a in drec if a >= 0.25)
    for key, w, th in (("S94Q1", w1, 0.6), ("S94Q2", w2, 0.5)):
        res[key] = "INCONCLUSIVE" if len(pop) < 30 else ("PASS" if w >= th * len(pop) else "FAIL")
    L.append(f"Q1: lift beats one budget unit in {w1}/{len(pop)} ({100 * w1 / max(1, len(pop)):.1f}%; threshold 60%) -> {res['S94Q1']}")
    L.append(f"Q2: lift raises V by >= 0.25 in {w2}/{len(pop)} ({100 * w2 / max(1, len(pop)):.1f}%; threshold 50%) -> {res['S94Q2']}")
    Z = {s: sum(1 for r in good if r["V"][f"{s},1"] < 1e-9) / len(good) for s in (1, 2)}
    res["S94Q3"] = "PASS" if Z[2] - Z[1] >= 0.03 else "FAIL"
    L.append(f"Q3: Z(1) = {Z[1]:.4f}, Z(2) = {Z[2]:.4f}, difference {Z[2] - Z[1]:.4f} (threshold 0.03) -> {res['S94Q3']}")
    return L, res
if __name__ == "__main__":
    seed, n, pre = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    rows = run(seed, n); json.dump(rows, open(f"{pre}_rows.json", "w"))
    if pre == "smoke": print("smoke:", len(rows), "instances; gates", [(r["gate_lp"], r["gate_mono"], r["gate_lift"]) for r in rows])
    else:
        lines, res = verdicts(rows)
        with open("verdicts94.log", "w") as f:
            for l in lines: print(l); f.write(l + "\n")
            for k, v in res.items(): f.write(f"{k} {v}\n")
