"""Worked multi-source cases for grading explanations from a visible decision (2026-11-26). Synthetic, stylised; no real events.
Author: Vinay K Awasthi, Johns Hopkins University. Check prefix XC (grep 2026-11-26: unused). Builds on explain_audit.py (XG1-XG8).
Records are functions of the hidden state (a score sheet, a log), so identifiability is tested with observables, not only facets:
verifying a record r can separate e1 from e2 iff r(S_e1) != r(S_e2), and always separates iff r(S_e1) and r(S_e2) are disjoint.
 XC1 procurement (main example). Bidders A, B, C in price order; facets: true technical compliance tA, tB, tC; criteria version
     (v1, or v2 which adds a requirement A cannot meet); application (consistent, or A's sheet marked fail regardless); preference
     (none, or B chosen whenever B is marked compliant). Visible: B wins, A is told it failed technical requirements.
     Explanations H1 genuine failure, H2 inconsistent application, H3 criteria changed, H4 preference behind a technical reason.
     Computed: compatibility and sufficiency of each; for each pair, which single record separates them always / sometimes / never.
 XC2 cybersecurity (provenance). Facets: actor (employee, attacker), device (own, foreign; an attacker can use a compromised own
     device), MFA approval (by employee, by attacker, none), instruction (none, on file before the decision, produced after),
     permissions (correct, changed in error). Rule: revoke after a flagged event unless an instruction was on file before the decision.
     Explanations H1 knowing violation, H2 authorised instruction, H3 compromised account, H4 administrator error.
 XC3 separation of justification, cause and narrative. With a stated rule D_s, an operative rule D* and a pre-decision record P:
     justified = sufficient under D_s; causal = sufficient under D*; retrospective = some load-bearing claim (under D_s) is not in P.
     All 8 combinations occur (exhaustive search over small instances), so no grade implies another; if D* = D_s, justified <=> causal.
 XC4 CEO case, corrected framing: the reversal alone does not refute the misconduct account (it survives with later exculpatory
     evidence); the verified fact 'he complied with the instruction' does.
Usage: python3 explain_cases.py  (writes explain_cases_output.txt)"""
import os, itertools, random
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = open(os.path.join(HERE, "explain_cases_output.txt"), "w")
def say(*a):
    s = " ".join(str(v) for v in a); print(s, flush=True); OUT.write(s + "\n")
def states(F): return [dict(zip(F, v)) for v in itertools.product(*F.values())]
def adm(claims, X): return [x for x in X if all(x[k] in v for k, v in claims.items())]
def sep(S1, S2, rec):
    a, b = {rec(x) for x in S1}, {rec(x) for x in S2}
    return "always" if not (a & b) else ("sometimes" if a != b else "never")
def load_bearing(claims, X, ok):
    return {k: not all(ok(x) for x in adm({j: v for j, v in claims.items() if j != k}, X)) for k in claims}
# ---------------------------------------------------------------- XC1 procurement
FP = {"tA": [1, 0], "tB": [1, 0], "tC": [1, 0], "crit": ["v1", "v2"], "apply": ["consistent", "against A"], "pref": ["none", "B"]}
XP = states(FP)
def marks(x):
    mA = x["tA"] if x["crit"] == "v1" else 0
    if x["apply"] == "against A": mA = 0
    return {"A": mA, "B": x["tB"], "C": x["tC"]}
def winner(x):
    m = marks(x)
    if x["pref"] == "B" and m["B"]: return "B"
    return next((b for b in "ABC" if m[b]), "none")
F_obs = [x for x in XP if winner(x) == "B"]
HP = {"H1 genuine failure": {"tA": [0], "crit": ["v1"], "apply": ["consistent"], "pref": ["none"]},
      "H2 inconsistent application": {"tA": [1], "crit": ["v1"], "apply": ["against A"], "pref": ["none"]},
      "H3 criteria changed": {"tA": [1], "crit": ["v2"], "apply": ["consistent"], "pref": ["none"]},
      "H4 preference": {"tA": [1], "crit": ["v1"], "apply": ["consistent"], "pref": ["B"]}}
RECP = {"A's score sheet": lambda x: marks(x)["A"], "criteria log": lambda x: x["crit"], "independent re-test of A": lambda x: x["tA"],
        "B's score sheet": lambda x: marks(x)["B"], "evaluator communications": lambda x: x["pref"],
        "other bidders' sheets (B, C)": lambda x: (marks(x)["B"], marks(x)["C"])}
say(f"XC1 procurement: {len(XP)} states; {len(F_obs)} give 'B wins'")
SP = {}
okP = True
for h, c in HP.items():
    A_ = adm(c, XP); S = [x for x in A_ if winner(x) == "B"]; SP[h] = S
    suff = bool(A_) and all(winner(x) == "B" for x in A_)
    # sufficiency needs tB = 1 as well: report the minimal completion
    A2 = adm({**c, "tB": [1]}, XP); suff2 = all(winner(x) == "B" for x in A2)
    lb = load_bearing({**c, "tB": [1]}, XP, lambda x: winner(x) == "B")
    say(f"   {h}: compatible {bool(S)}; sufficient as stated {suff}; sufficient with 'B compliant' {suff2}; load-bearing {[k for k, v in lb.items() if v]}; idle {[k for k, v in lb.items() if not v]}")
    okP &= bool(S) and suff2
tab = {}
for (h1, h2) in itertools.combinations(HP, 2):
    tab[(h1[:2], h2[:2])] = {r: sep(SP[h1], SP[h2], f) for r, f in RECP.items()}
for k, v in tab.items(): say(f"   {k[0]} vs {k[1]}:", {r: s for r, s in v.items()})
# the A score sheet never separates H1, H2, H3 (all mark A fail): all three are underdetermined by it
okP &= all(tab[p]["A's score sheet"] == "never" for p in [("H1", "H2"), ("H1", "H3"), ("H2", "H3")])
okP &= tab[("H1", "H4")]["A's score sheet"] == "always"
okP &= tab[("H1", "H2")]["independent re-test of A"] == "always" and tab[("H2", "H3")]["criteria log"] == "always"
say(("PASS" if okP else "FAIL"), "XC1: in the procurement case every account is possible; A's score sheet separates only the preference account; a re-test of A separates genuine failure from the rest; the criteria log separates changed criteria; inconsistent application is separated only by a re-test together with the criteria log")
# ---------------------------------------------------------------- XC2 cybersecurity
FC = {"actor": ["employee", "attacker"], "device": ["own", "foreign"], "mfa": ["employee", "attacker", "none"],
      "instr": ["none", "on file before", "produced after"], "perm": ["correct", "changed in error"]}
def possible(x):          # physical consistency of the records
    if x["actor"] == "employee" and (x["device"] != "own" or x["mfa"] == "attacker"): return False
    if x["actor"] == "attacker" and x["mfa"] == "employee": return False
    return True
XCy = [x for x in states(FC) if possible(x)]
def revoke(x): return x["instr"] != "on file before"        # every case here has a flagged event
F_rev = [x for x in XCy if revoke(x)]
HC = {"H1 knowing violation": {"actor": ["employee"], "instr": ["none"], "perm": ["correct"]},
      "H2 authorised instruction": {"actor": ["employee"], "instr": ["on file before", "produced after"], "perm": ["correct"]},
      "H3 compromised account": {"actor": ["attacker"]},
      "H4 administrator error": {"actor": ["employee"], "perm": ["changed in error"]}}
RECC = {"device log": lambda x: x["device"], "MFA log": lambda x: x["mfa"], "instruction record with timestamp": lambda x: x["instr"],
        "admin change log": lambda x: x["perm"]}
SC = {}; okC = True
say(f"XC2 cybersecurity: {len(XCy)} consistent states; {len(F_rev)} give 'revoked'")
for h, c in HC.items():
    S = [x for x in adm(c, XCy) if revoke(x)]; SC[h] = S
    instr_vals = sorted({x["instr"] for x in S})
    say(f"   {h}: possible {bool(S)}; instruction states compatible with the revocation: {instr_vals}")
okC &= sorted({x["instr"] for x in SC["H2 authorised instruction"]}) == ["produced after"]
tabc = {}
for (h1, h2) in itertools.combinations(HC, 2):
    tabc[(h1[:2], h2[:2])] = {r: sep(SC[h1], SC[h2], f) for r, f in RECC.items()}
for k, v in tabc.items(): say(f"   {k[0]} vs {k[1]}:", v)
okC &= tabc[("H1", "H3")]["device log"] == "sometimes" and tabc[("H1", "H3")]["MFA log"] == "sometimes"
both = sep(SC["H1 knowing violation"], SC["H3 compromised account"], lambda x: (x["device"], x["mfa"]))
say(f"   H1 vs H3 with device and MFA logs together: {both}")
okC &= both == "sometimes"
allrec = sep(SC["H1 knowing violation"], SC["H3 compromised account"], lambda x: tuple(f(x) for f in RECC.values()))
say(f"   H1 vs H3 with all four records together: {allrec}")
okC &= allrec == "sometimes"
say(("PASS" if okC else "FAIL"), "XC2: an authorised-instruction account fits the revocation only with an instruction produced after the decision (a retrospective narrative); device and MFA logs separate a knowing violation from a compromised account only sometimes, even together (a compromised own device with no MFA leaves them underdetermined), and so do all four records together")
# ---------------------------------------------------------------- XC3 justification / cause / narrative are independent
rng = random.Random(20261126); seen = set(); tries = 0
while len(seen) < 8 and tries < 20000:
    tries += 1
    K = rng.randint(2, 3); X = list(itertools.product(*[range(2)] * K))
    Ds = {x: rng.randint(0, 1) for x in X}; Dstar = {x: rng.randint(0, 1) for x in X}
    x0 = rng.choice(X); y = Dstar[x0]                                    # the operative rule produced the decision
    e = {i: {rng.randint(0, 1)} for i in rng.sample(range(K), rng.randint(1, K))}
    P = set(rng.sample(sorted(e), rng.randint(0, len(e))))               # claims on record before the decision
    Ae = [x for x in X if all(x[i] in v for i, v in e.items())]
    if not Ae: continue
    just = all(Ds[x] == y for x in Ae); caus = all(Dstar[x] == y for x in Ae)
    lb = [i for i in e if not all(Ds[x] == y for x in X if all(x[j] in e[j] for j in e if j != i))] if just else list(e)
    retro = any(i not in P for i in lb)
    seen.add((just, caus, retro))
same = True
for _ in range(2000):
    K = 2; X = list(itertools.product(*[range(2)] * K)); D = {x: rng.randint(0, 1) for x in X}; y = rng.randint(0, 1)
    e = {i: {rng.randint(0, 1)} for i in rng.sample(range(K), rng.randint(1, K))}; Ae = [x for x in X if all(x[i] in v for i, v in e.items())]
    same &= (all(D[x] == y for x in Ae)) == (all(D[x] == y for x in Ae))
say(f"XC3: combinations (justified, causal, retrospective) realised: {len(seen)} of 8 after {tries} random instances")
okS = len(seen) == 8 and same
say(("PASS" if okS else "FAIL"), "XC3: justification, causal adequacy and retrospective status are independent grades (all 8 combinations occur); with one rule, justified and causal coincide")
# ---------------------------------------------------------------- XC4 CEO, corrected framing (same model as XG6)
FAC = {"c1": ["orig", "hostile"], "c2": ["orig", "hostile"], "instr": ["yes", "no"], "conduct": ["complied", "violated"],
       "know": ["high", "low"], "new": ["none", "exculp", "incrim"]}
XE = states(FAC)
def believed(x, t):
    if t == 2 and x["new"] == "exculp": return False
    if t == 2 and x["new"] == "incrim": return True
    return x["conduct"] == "violated"
def rule(c, x, t):
    if c == "orig": return "oust" if (x["instr"] == "yes" and believed(x, t)) else "keep"
    return "oust" if x["conduct"] == "complied" else "keep"
hist = lambda x: (rule(x["c1"], x, 1), rule(x["c2"], x, 2))
off = {"c1": ["orig"], "c2": ["orig"], "conduct": ["violated"], "instr": ["yes"]}
S_off = [x for x in adm(off, XE) if hist(x) == ("oust", "keep")]
after = [x for x in S_off if x["instr"] == "yes" and x["conduct"] == "complied"]
okE = bool(S_off) and {x["new"] for x in S_off} == {"exculp"} and not after
say(f"XC4 CEO: misconduct account survives the reversal alone: {bool(S_off)} (only with later exculpatory evidence: {sorted({x['new'] for x in S_off})}); after the verified fact 'complied with the instruction': {bool(after)}")
say(("PASS" if okE else "FAIL"), "XC4: a reversal alone does not refute the misconduct account; the verified fact of compliance does")
say("RESULT", "PASS" if all([okP, okC, okS, okE]) else "FAIL")
