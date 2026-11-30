"""Verification against an informed fabricator, and the credal version of explanation grading (2026-11-26). Synthetic, stylised.
Author: Vinay K Awasthi, Johns Hopkins University. Check prefixes VF and KC (grep 2026-11-26: unused). Builds on explain_audit.py
and explain_cases.py. A fabricator knows the verification policy (not its random draw) and chooses which records to falsify.
 VF1 (exact LP)  Uniform sampling is minimax-optimal when any m of K facets may be falsified: the game value (escape probability)
     equals C(K-m,k)/C(K,k) for every K <= 7, 1 <= m, k < K.
 VF2  Independent checks at rates q_i with expected cost sum c_i q_i <= B: for m = 1 equal rates q = min(1, B / sum c_i) are optimal
     (the least-checked facet is at most the cost-weighted mean); for m >= 2 they are not (costs (1,1,100), m = 2, B = 51: equal rates
     give escape 1/4, checking both cheap facets always gives 0). A review suggested equal rates for every m; this is the counterexample. Exact-budget policies over subsets form a finite matrix game, solved by LP.
 VF3 (exact)  Cut condition: if the target decision can be reached from the truth by changing only unverifiable facets, detection is 0
     at every budget; otherwise checking all verifiable facets detects every such fabrication.
 VF4 (exact LP)  Procurement case, the agency defending 'genuine failure' when the truth is another account: every minimal lie-set
     contains the independent re-test of A, so the guarantee is 0 below its cost and 1 from it on; cheap records only catch some worlds.
 VF5 (exact LP)  Access case, the employee defending another account when the truth is a knowing violation: guaranteed detection by
     budget; and when the true MFA log is empty the compromised-account story needs no lie at all (undetectable).
 KC1 (exact)  Credal contravariance on 2x2 tables (N = 20): disclosures I <= I' give C_I' <= C_I; the explanations admissible given
     the decision shrink; the information states at which a decision is identified form an up-set, so a visible decision made by
     identification reveals an up-set of what was disclosed.
 KC2 (exact)  Honest disclosures glue and leave a correctly made decision possible; a fabricated cell count consistent with true
     margins passes every margin check (cut condition in credal form).
 KC3 (exact)  Content and robustness of an explanation on a table: the band of the decision quantity under the public disclosures
     against under the explanation, and the number of records that must move to flip the decision.
Development run 1 (kept: verify_audit_output_dev1.txt) passed but kept only globally minimal lie-sets in VF4; a fabricator can
only use the lie-sets of its own world, so minimality is now per world (the guaranteed values are unchanged).
Usage: python3 verify_audit.py  (writes verify_audit_output.txt)"""
import os, itertools, random
from math import comb, prod
import numpy as np
from scipy.optimize import linprog
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = open(os.path.join(HERE, "verify_audit_output.txt"), "w")
def say(*a):
    s = " ".join(str(v) for v in a); print(s, flush=True); OUT.write(s + "\n")
def game(policies, liesets):
    """max over distributions on policies (sets) of min over lie-sets of P(policy meets lie-set). Returns value, distribution."""
    P, L = len(policies), len(liesets)
    if L == 0: return 1.0, None
    c = np.zeros(P + 1); c[-1] = -1
    A = np.zeros((L, P + 1)); A[:, -1] = 1
    for j, F in enumerate(liesets):
        for i, T in enumerate(policies): A[j, i] = -1.0 if (set(T) & set(F)) else 0.0
    Aeq = np.zeros((1, P + 1)); Aeq[0, :P] = 1
    r = linprog(c, A_ub=A, b_ub=np.zeros(L), A_eq=Aeq, b_eq=[1], bounds=[(0, None)] * P + [(None, None)], method="highs")
    return r.x[-1], r.x[:P]
# ---------------------------------------------------------------- VF1
worst = 0.0; cases = 0
for K in range(2, 8):
    for m in range(1, K):
        for k in range(1, K):
            pols = list(itertools.combinations(range(K), k)); lies = list(itertools.combinations(range(K), m))
            v, _ = game(pols, lies); esc = 1 - v; exact = comb(K - m, k) / comb(K, k); worst = max(worst, abs(esc - exact)); cases += 1
bound_ok = all(comb(K - m, k) / comb(K, k) <= (1 - k / K) ** m + 1e-15 <= np.exp(-m * k / K) + 2e-15
               for K in range(2, 200) for m in range(1, K) for k in range(1, K) if K <= 60 or (m < 5 and k < 50))
def kmin(K, m, delta): return next(k for k in range(0, K + 1) if comb(K - m, k) / comb(K, k) <= delta)
thr = {(K, m): (kmin(K, m, 0.05), int(np.ceil(K / m * np.log(20)))) for K, m in ((100, 1), (100, 5), (100, 20), (1000, 10))}
say(f"VF1: {cases} games (K <= 7): max |escape - C(K-m,k)/C(K,k)| = {worst:.2e}; C(K-m,k)/C(K,k) <= (1-k/K)^m <= exp(-mk/K) on all tested (K,m,k): {bound_ok}")
say(f"VF1: exact smallest k with escape <= 0.05 vs planning rule (K/m) ln 20, for (K, m): {thr}")
ok1 = worst < 1e-9 and bound_ok and all(a <= b for a, b in thr.values())
say(("PASS" if ok1 else "FAIL"), "VF1: against a fabricator free to choose any m of K facets, uniform k-subset checking is minimax-optimal; escape = C(K-m,k)/C(K,k)")
# ---------------------------------------------------------------- VF2
rng = random.Random(20261126); ok2a = True
for _ in range(20000):
    K = rng.randint(2, 6); c = [rng.uniform(0.1, 10) for _ in range(K)]; B = rng.uniform(0, sum(c))
    w = [rng.random() for _ in range(K)]; q = [min(1, wi * B / sum(ci * wi for ci, wi in zip(c, w))) for wi in w]
    if sum(ci * qi for ci, qi in zip(c, q)) <= B + 1e-12: ok2a &= min(q) <= B / sum(c) + 1e-12
cst = [1, 1, 100]; qbar = 0.5; Bud = qbar * sum(cst)
esc_eq = (1 - qbar) ** 2
def esc(q, m=2): return max(prod(1 - q[i] for i in F) for F in itertools.combinations(range(3), m))
best = None
for q1 in np.linspace(0, 1, 201):
    q3 = (Bud - 2 * q1) / 100
    if 0 <= q3 <= 1:
        e = esc([q1, q1, q3]); best = min(best, (e, q1, q3)) if best else (e, q1, q3)
say(f"VF2: m = 1, 20000 random policies: least-checked rate <= B / sum c always: {ok2a}")
say(f"VF2: m = 2, costs (1,1,100), budget {Bud}: equal rates 0.5 give escape {esc_eq:.4f}; best (q,q,q3) on a grid: escape {best[0]:.4f} at q = {best[1]:.3f}, q3 = {best[2]:.4f}")
ok2 = ok2a and best[0] < esc_eq - 0.05
say(("PASS" if ok2 else "FAIL"), "VF2: with one lie needed, equal check rates are optimal whatever the costs; with two or more, equal rates are not optimal")
# ---------------------------------------------------------------- VF3 cut condition
ok3 = True; n0 = n1 = 0
for _ in range(400):
    K = rng.randint(2, 4); X = list(itertools.product(*[range(2)] * K)); D = {x: rng.randint(0, 1) for x in X}
    xt = rng.choice(X); y2 = 1 - D[xt]; ver = set(rng.sample(range(K), rng.randint(0, K)))
    targets = [z for z in X if D[z] == y2]
    if not targets: continue
    lies = [tuple(sorted(i for i in ver if z[i] != xt[i])) for z in targets]
    pols = [T for r in range(len(ver) + 1) for T in itertools.combinations(sorted(ver), r)]
    free = any(len(F) == 0 for F in lies)
    v_full, _ = game([tuple(sorted(ver))], lies)
    if free: ok3 &= v_full == 0; n0 += 1
    else: ok3 &= abs(v_full - 1) < 1e-12; n1 += 1
say(f"VF3: 400 random instances: {n0} with a route through unverifiable facets only (detection 0 even checking everything), {n1} without (checking all verifiable facets detects)")
say(("PASS" if ok3 else "FAIL"), "VF3: verification can bound fabrication only if every route to the target decision crosses a verifiable facet")
# ---------------------------------------------------------------- VF4 procurement
FP = {"tA": [1, 0], "tB": [1, 0], "tC": [1, 0], "crit": ["v1", "v2"], "apply": ["consistent", "against A"], "pref": ["none", "B"]}
XP = [dict(zip(FP, v)) for v in itertools.product(*FP.values())]
def marks(x):
    mA = x["tA"] if x["crit"] == "v1" else 0
    if x["apply"] == "against A": mA = 0
    return {"A": mA, "B": x["tB"], "C": x["tC"]}
def winner(x):
    m = marks(x)
    return "B" if (x["pref"] == "B" and m["B"]) else next((b for b in "ABC" if m[b]), "none")
H = {"H1": {"tA": [0], "crit": ["v1"], "apply": ["consistent"], "pref": ["none"]},
     "H2": {"tA": [1], "crit": ["v1"], "apply": ["against A"], "pref": ["none"]},
     "H3": {"tA": [1], "crit": ["v2"], "apply": ["consistent"], "pref": ["none"]},
     "H4": {"tA": [1], "crit": ["v1"], "apply": ["consistent"], "pref": ["B"]}}
inH = lambda x, h: all(x[k] in v for k, v in H[h].items())
REC = {"A sheet": (lambda x: marks(x)["A"], 1), "criteria log": (lambda x: x["crit"], 1), "re-test A": (lambda x: x["tA"], 5),
       "B sheet": (lambda x: marks(x)["B"], 1), "communications": (lambda x: x["pref"], 3)}
names = list(REC)
def liesets_for(truths, claim):
    L = set()
    for xt in truths:
        for z in XP:
            if inH(z, claim) and winner(z) == winner(xt):
                L.add(tuple(sorted(r for r in names if REC[r][0](z) != REC[r][0](xt))))
    return L
def minimal_per_truth(truths, claim):
    out = set()
    for xt in truths:
        L = liesets_for([xt], claim); out |= {F for F in L if not any(set(G) < set(F) for G in L)}   # per true world
    return sorted(out)
truths = [x for x in XP if winner(x) == "B" and any(inH(x, h) for h in ("H2", "H3", "H4"))]
minimal = minimal_per_truth(truths, "H1")
say(f"VF4 procurement: truths in H2-H4 with B winning: {len(truths)}; minimal lie-sets (per true world) for defending H1: {minimal}")
res4 = {}
for Bud in (1, 2, 3, 4, 5, 6):
    pols = [T for r in range(len(names) + 1) for T in itertools.combinations(names, r) if sum(REC[t][1] for t in T) <= Bud]
    v, dist = game(pols, minimal); res4[Bud] = round(float(v), 6) + 0.0
per_world = {}
for h in ("H2", "H3", "H4"):
    lw = minimal_per_truth([x for x in truths if inH(x, h)], "H1")
    per_world[h] = {Bud: round(float(game([T for r in range(len(names) + 1) for T in itertools.combinations(names, r) if sum(REC[t][1] for t in T) <= Bud], lw)[0]), 6) + 0.0 for Bud in (1, 3, 5)}
say(f"VF4: guaranteed detection by budget (costs: sheets 1, criteria log 1, communications 3, re-test 5): {res4}")
say(f"VF4: detection by budget if the truth is known to lie in one world: {per_world}")
ok4 = all("re-test A" in F for F in minimal) and ("re-test A",) in minimal and all(res4[b] < 1e-9 for b in (1, 2, 3, 4)) and abs(res4[5] - 1) < 1e-9 and per_world["H2"][3] < 1e-9 and per_world["H3"][1] > 0.99
say(("PASS" if ok4 else "FAIL"), "VF4: defending 'genuine failure' requires falsifying the re-test of A in every world; detection is 0 below its cost and 1 from it on; cheap records catch changed criteria but never inconsistent application")
# ---------------------------------------------------------------- VF5 access revocation
FC = {"actor": ["employee", "attacker"], "device": ["own", "foreign"], "mfa": ["employee", "attacker", "none"],
      "instr": ["none", "on file before", "produced after"], "perm": ["correct", "changed in error"]}
def possible(x):
    if x["actor"] == "employee" and (x["device"] != "own" or x["mfa"] == "attacker"): return False
    if x["actor"] == "attacker" and x["mfa"] == "employee": return False
    return True
XC = [x for x in (dict(zip(FC, v)) for v in itertools.product(*FC.values())) if possible(x)]
revoke = lambda x: x["instr"] != "on file before"
HC = {"H2": {"actor": ["employee"], "instr": ["on file before", "produced after"], "perm": ["correct"]},
      "H3": {"actor": ["attacker"]}, "H4": {"actor": ["employee"], "perm": ["changed in error"]}}
RECC = {"device log": ("device", 1), "MFA log": ("mfa", 1), "instruction record": ("instr", 2), "admin change log": ("perm", 2)}
rn = list(RECC)
def lies_c(xt):
    L = set()
    for h, cl in HC.items():
        for z in XC:
            if all(z[k] in v for k, v in cl.items()) and revoke(z):
                L.add(tuple(sorted(r for r in rn if z[RECC[r][0]] != xt[RECC[r][0]])))
    return [F for F in L if not any(set(G) < set(F) for G in L)]
xt = {"actor": "employee", "device": "own", "mfa": "employee", "instr": "none", "perm": "correct"}
Lc = lies_c(xt)
res5 = {Bud: 0.0 + round(float(game([T for r in range(len(rn) + 1) for T in itertools.combinations(rn, r) if sum(RECC[t][1] for t in T) <= Bud], Lc)[0]), 6) for Bud in range(0, 6)}
xt2 = dict(xt, mfa="none"); Lc2 = lies_c(xt2)
say(f"VF5 access: truth = knowing violation, MFA approved by the employee; minimal lie-sets of the alternative accounts: {sorted(Lc)}")
say(f"VF5: guaranteed detection by budget (device and MFA logs 1, instruction record and admin log 2): {res5}")
say(f"VF5: same truth but no MFA prompt: minimal lie-sets {sorted(Lc2)}")
ok5 = sorted(Lc) == sorted([("MFA log",), ("instruction record",), ("admin change log",)]) and abs(res5[5] - 1) < 1e-9 and res5[1] < 1e-9 and () in Lc2
say(("PASS" if ok5 else "FAIL"), "VF5: each alternative account needs one lie on a different log; detection rises with budget to 1 at cost 5; with no MFA prompt the compromised-account story needs no lie and no budget detects it")
# ---------------------------------------------------------------- KC credal: 2x2 tables, N = 20
N = 20; TAB = [(a, b, c, N - a - b - c) for a in range(N + 1) for b in range(N + 1 - a) for c in range(N + 1 - a - b)]
STAT = {"r1": lambda t: t[0] + t[1], "c1": lambda t: t[0] + t[2], "n11": lambda t: t[0], "n21": lambda t: t[2]}
def RD(t):
    r1 = t[0] + t[1]; r2 = N - r1
    return None if r1 == 0 or r2 == 0 else t[0] / r1 - t[2] / r2
theta = 0.2
def C(I, truth): return [t for t in TAB if all(STAT[s](t) == STAT[s](truth) for s in I)]
def identified_adopt(I, truth):
    vals = [RD(t) for t in C(I, truth)]
    return all(v is not None and v >= theta for v in vals)
okK1 = True; subsets = [I for r in range(5) for I in itertools.combinations(STAT, r)]
for _ in range(60):
    truth = rng.choice([t for t in TAB if RD(t) is not None])
    for I in subsets:
        for J in subsets:
            if set(I) <= set(J):
                cI, cJ = set(C(I, truth)), set(C(J, truth))
                okK1 &= cJ <= cI
                okK1 &= (not identified_adopt(I, truth)) or identified_adopt(J, truth)      # up-set
say(f"KC1: 60 random true tables x all pairs of disclosure sets from (r1, c1, n11, n21): credal sets shrink and identification is upward closed: {okK1}")
say(("PASS" if okK1 else "FAIL"), "KC1: disclosure -> credal set is order-reversing; the states at which a decision is identified form an up-set, so a visible decision reveals an up-set of disclosures")
truth = (5, 5, 6, 4)                                   # r1 = 10, c1 = 11, n11 = 5: RD = 0.5 - 0.6 = -0.1 (adoption not warranted)
pub = ("r1", "c1")
band = lambda S: (min(RD(t) for t in S if RD(t) is not None), max(RD(t) for t in S if RD(t) is not None))
Cpub = C(pub, truth); claim = (8, 2, 3, 7)            # the explanation claims n11 = 8 with the same margins
Cclaim = [t for t in Cpub if t[0] == 8]
honest_glue = bool(C(("r1", "c1", "n11", "n21"), truth))
passes = all(STAT[s](claim) == STAT[s](truth) for s in pub)
okK2 = honest_glue and passes and RD(claim) >= theta and RD(truth) < theta
say(f"KC2: truth n = {truth} (RD {RD(truth):+.2f}); fabricated n = {claim} (RD {RD(claim):+.2f}) has the true margins: passes every margin check {passes}")
say(("PASS" if okK2 else "FAIL"), "KC2: a fabricated cell count consistent with the true margins passes every margin check; only verifying the cell (or a statistic that moves with it) can detect it")
bp, bc = band(Cpub), band(Cclaim)
need = min(abs(t[0] - claim[0]) for t in Cpub if RD(t) is not None and RD(t) < theta)
okK3 = abs(bp[0] + 0.9) < 1e-12 and abs(bp[1] - 0.9) < 1e-12 and abs(bc[0] - 0.5) < 1e-12 and need == 2
say(f"KC3: band of RD under the public margins [{bp[0]:+.2f}, {bp[1]:+.2f}]; under the explanation [{bc[0]:+.2f}, {bc[1]:+.2f}]; records that must move to flip 'adopt': {need}")
say(("PASS" if okK3 else "FAIL"), "KC3: on a table, an explanation's content is the shrinkage of the decision band and its robustness the number of records between it and the threshold (here: band 1.8 -> a point at +0.5, two records)")
say("RESULT", "PASS" if all([ok1, ok2, ok3, ok4, ok5, okK1, okK2, okK3]) else "FAIL")
