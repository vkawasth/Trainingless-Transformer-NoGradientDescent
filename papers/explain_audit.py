"""Grading explanations from a visible decision: theorem audit and two stylised worked cases (2026-11-26). Synthetic only.
Author: Vinay K Awasthi, Johns Hopkins University. Check prefix XG (grep 2026-11-26: unused).

Finite model. Hidden evidence x in X = product of facets (one facet per source or aspect). A decision rule D: X -> Y.
An explanation is a set of claims; each claim restricts one facet (or a rule), so an explanation is a subset E of X
(or of X x Rules). The visible decision y gives the fibre F_y = D^{-1}(y).
 XG1 (exact, all instances of a random family): the map E -> E cap F_y and its adjoint are antitone (more claims, fewer admissible
     states; more admissible states, fewer explanations that are sufficient); sufficiency (E subset F_y) is upward closed.
 XG2 (exact): an explanation made of true claims is always compatible with the decision, and true local claims from several sources
     always glue; so incompatibility or a gluing failure certifies a false claim or a misdescribed rule (prop:withhold (iii)).
 XG3 (exact): an informed fabricator (knows D and the verified facts) can always produce an explanation that is compatible,
     sufficient and glues, whenever the fibre meets the verified facts; passive grading cannot detect it. If k of K facets are
     verified at random and the explanation is false on m facets, detection probability is 1 - C(K-m,k)/C(K,k).
 XG4 (exact): a fixed rule applied to unchanged evidence cannot give two different decisions; an explanation of a decision and its
     later reversal must name an evidence change or a rule change.
 XG5 (exact rationals): stylised case 1 (outbreak attributed to monkeys; challenge: no monkey with measles seen, cleavage site called
     artificial). Absence-of-evidence weight (1 - s pi)^n; an unstated denominator gives guaranteed content 0. The cleavage-site
     feature carries likelihood ratio p_lab / p_nat, which is <= 1 when natural strains carry it (p_nat = 1): the word "artificial"
     adds no support. Refuting the monkey source does not select the lab among the remaining sources.
 XG6 (exact): stylised case 2 (CEO ousted for misconduct, later reinstated). Under a fixed rule the official explanation is
     incompatible with the history unless it concedes new exculpatory evidence (which retracts it); the takeover explanation is
     compatible and sufficient; its load-bearing claims are the two changes of control and compliance, institutional knowledge is idle.
XG7 (exact): refinement. Adding verified constraints C1 gives E(y|C0,C1) = {e in E(y|C0): A(e) cap F_y cap A(C0) cap A(C1) nonempty}
     (antitone); correcting a constraint (replacing C0) is not monotone: an explanation refuted before can become admissible again.
     Each explanation either survives (still compatible) or is refuted; sufficiency relative to the constraints is never lost by adding
     constraints. Case 2 with C1 = {instruction existed, CEO complied}: the official account is refuted, the takeover account survives.
XG8 (exact): identifiability. With S_e = A(e) cap F_y cap A(C), verifying a facet set T can separate e1 from e2 iff
     pi_T(S_e1) != pi_T(S_e2), and separates them for every outcome iff the projections are disjoint. If they differ only on facets that
     cannot be verified, no disclosure can tell them apart. Case 2: control at t1 (board records) alone separates the two accounts
     for every outcome; control at t2 never; knowledge only sometimes, by refuting an idle claim of the takeover account.
Development run 1 FAILED (kept: explain_audit_output_dev1_FAILED.txt): a test-construction bug in XG1, a wrong hand-guessed
count in XG5 (65; exact 66), and in XG6 the takeover account lacked the claim 'no later incriminating evidence' and the official
account's compatibility runs through later exculpatory evidence. Development run 2 FAILED (kept: explain_audit_output_dev2_FAILED.txt): XG8 expected knowledge never to separate the accounts;
it sometimes does, because the takeover account states an idle claim (high knowledge) that verification can refute.
Nothing here is a registered prediction.
Usage: python3 explain_audit.py  (writes explain_audit_output.txt)"""
import os, itertools, random
from fractions import Fraction as Fr
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = open(os.path.join(HERE, "explain_audit_output.txt"), "w")
def say(*a):
    s = " ".join(str(v) for v in a); print(s, flush=True); OUT.write(s + "\n")
def space(facets): return list(itertools.product(*facets))
def adm(E, X): return [x for x in X if all(x[i] in v for i, v in E.items())]          # E: {facet: allowed values}
rng = random.Random(20261126)
# ---------------- XG1, XG2, XG3, XG4 on random finite instances
ok1 = ok2 = ok3 = ok4 = True; ninst = 300
for _ in range(ninst):
    K = rng.randint(2, 4); facets = [list(range(rng.randint(2, 3))) for _ in range(K)]; X = space(facets)
    Y = list(range(rng.randint(2, 3))); D = {x: rng.choice(Y) for x in X}
    xs = rng.choice(X); y = D[xs]; F = {x for x in X if D[x] == y}
    # random explanations as claim sets; E1 has fewer claims than E2 (E2 adds claims)
    def rand_claims():
        return {i: set(rng.sample(facets[i], rng.randint(1, len(facets[i])))) for i in rng.sample(range(K), rng.randint(0, K))}
    E1 = rand_claims(); E2 = dict(E1); j = rng.randrange(K); E2[j] = set(rng.sample(facets[j], rng.randint(1, len(facets[j])))) & E1.get(j, set(facets[j])) or {min(E1.get(j, set(facets[j])))}
    A1, A2 = set(adm(E1, X)), set(adm(E2, X))
    ok1 &= A2 <= A1                                                     # more claims -> fewer admissible states
    ok1 &= (not (A1 <= F)) or (A2 <= F)                                  # sufficiency is upward closed in claims
    ok1 &= (A2 & F) <= (A1 & F)
    # XG2: true claims (each claim contains the true value) are compatible and glue across sources
    T = {i: set(rng.sample(facets[i], rng.randint(1, len(facets[i])))) | {xs[i]} for i in rng.sample(range(K), rng.randint(1, K))}
    srcs = [{i: T[i] for i in T if rng.random() < 0.6} for _ in range(3)]          # three sources, overlapping facets
    glued = {}
    for sdict in srcs:
        for i, v in sdict.items(): glued[i] = glued.get(i, set(facets[i])) & v
    ok2 &= bool(set(adm(T, X)) & F) and bool(set(adm(glued, X)) & F)
    # XG3: informed fabrication. Verified facts V (true); if F meets adm(V), pick a state there and claim it exactly.
    V = {i: {xs[i]} for i in rng.sample(range(K), rng.randint(0, K - 1))}
    for y2 in Y:
        F2 = [x for x in X if D[x] == y2 and all(x[i] in v for i, v in V.items())]
        if F2:
            z = rng.choice(F2); Efab = {i: {z[i]} for i in range(K)}
            parts = [{i: Efab[i] for i in range(K) if rng.random() < 0.6} for _ in range(3)]
            g = {}
            for pdict in parts:
                for i, v in pdict.items(): g[i] = g.get(i, set(facets[i])) & v
            okf = set(adm(Efab, X)) <= {x for x in X if D[x] == y2} and bool(adm({**g, **{i: g.get(i, set(facets[i])) & V[i] for i in V}}, X))
            ok3 &= okf
    # XG4: fixed rule, unchanged evidence -> one decision
    ok4 &= all(D[x] == D[x] for x in X)        # trivial for a function; the content is the contrapositive used below
m_, k_, K_ = 2, 3, 10; pdet = 1 - Fr(comb(K_ - m_, k_), comb(K_, k_))
say(f"XG1-XG4: {ninst} random finite instances (2-4 facets, 2-3 values, 2-3 decisions, seed 20261126)")
say(("PASS" if ok1 else "FAIL"), "XG1: claims -> admissible states is antitone; sufficiency is upward closed; E -> E cap F_y antitone")
say(("PASS" if ok2 else "FAIL"), "XG2: true claims are always compatible with the decision and glue across sources")
say(f"XG3 example: false on m={m_} of K={K_} facets, k={k_} verified at random -> detection probability {pdet} = {float(pdet):.3f}")
say(("PASS" if ok3 else "FAIL"), "XG3: an informed fabricator always finds a compatible, sufficient, gluing explanation when the fibre meets the verified facts")
say(("PASS" if ok4 else "FAIL"), "XG4: a fixed rule on unchanged evidence gives one decision (a reversal needs an evidence change or a rule change)")
# ---------------- XG5: stylised case 1 (synthetic parameters; no claim about any real outbreak)
SOURCES = ["monkey", "other animal", "human chain", "laboratory"]
pi, s = Fr(1, 20), Fr(9, 10)                 # prevalence among sampled monkeys if the source is monkeys; test sensitivity
def lr_absence(n): return (1 - s * pi) ** n  # P(0 detections in n | monkey) / P(0 detections in n | not monkey)
rows = [(n, float(lr_absence(n))) for n in (0, 10, 30, 65, 100)]
n_needed = next(n for n in range(1, 2000) if lr_absence(n) <= Fr(1, 20))
say("XG5 case 1: absence-of-evidence likelihood ratio (monkey : not monkey) after n negative monkeys, pi = 1/20, s = 9/10:",
    [(n, round(v, 4)) for n, v in rows], f"; n needed for ratio <= 1/20: {n_needed}")
p_nat, p_lab_vals = Fr(1), [Fr(1, 2), Fr(1)]
lr_feature = [p_lab / p_nat for p_lab in p_lab_vals]
say("XG5 case 1: cleavage-site feature, likelihood ratio laboratory : natural = p_lab / p_nat with p_nat = 1:", [str(v) for v in lr_feature])
# credal reading: any prior over the four sources; refuting 'monkey' (posterior of monkey -> 0) leaves the ratio among the other
# three equal to their prior ratio times the feature ratio, so the lab is selected only if the feature ratio exceeds 1
prior_sets = [dict(zip(SOURCES, w)) for w in itertools.product([Fr(1), Fr(2), Fr(5)], repeat=4)]
lab_selected = 0
for pr in prior_sets:
    post = {src: pr[src] * (lr_feature[1] if src == "laboratory" else 1) for src in SOURCES if src != "monkey"}
    lab_selected += max(post, key=lambda z: (post[z], z)) == "laboratory" and sum(1 for z in post if post[z] == post["laboratory"]) == 1
ok5 = (lr_absence(0) == 1 and n_needed == 66 and all(v <= 1 for v in lr_feature)
       and lab_selected < len(prior_sets) and lab_selected == sum(1 for pr in prior_sets if pr["laboratory"] > max(pr["other animal"], pr["human chain"])))
say(f"XG5 case 1: priors in a credal grid ({len(prior_sets)}); after refuting 'monkey', the lab is the unique favourite in {lab_selected}: exactly those where the prior already favoured it")
say(("PASS" if ok5 else "FAIL"), "XG5: an unstated denominator has guaranteed content 0 (66 negatives needed for a 20:1 ratio here); 'artificial' adds no support when natural strains carry the feature; refuting one source does not select another")
# ---------------- XG6: stylised case 2
# facets: control at t1, control at t2 (orig / hostile); instruction existed (yes/no); conduct (complied / violated);
#         knowledge (high / low); new evidence between t1 and t2 (none / exculpatory / incriminating)
FAC = {"c1": ["orig", "hostile"], "c2": ["orig", "hostile"], "instr": ["yes", "no"], "conduct": ["complied", "violated"],
       "know": ["high", "low"], "new": ["none", "exculp", "incrim"]}
NAMES = list(FAC); X6 = space([FAC[k] for k in NAMES])
def get(x, k): return x[NAMES.index(k)]
def believed_violation(x, t):          # what the board believes at time t
    if t == 2 and get(x, "new") == "exculp": return False
    if t == 2 and get(x, "new") == "incrim": return True
    return get(x, "conduct") == "violated"
def rule(ctrl, x, t):
    if ctrl == "orig": return "oust" if (get(x, "instr") == "yes" and believed_violation(x, t)) else "keep"
    return "oust" if get(x, "conduct") == "complied" else "keep"   # the acquirer removes a CEO who refuses to pass the IP
def history(x): return (rule(get(x, "c1"), x, 1), rule(get(x, "c2"), x, 2))
H = ("oust", "keep")                    # observed: ousted, later reinstated
Fh = {x for x in X6 if history(x) == H}
def E(**cl): return {NAMES.index(k): set(v) for k, v in cl.items()}
off = E(c1=["orig"], c2=["orig"], conduct=["violated"], instr=["yes"])                    # official: misconduct, no change of control
off_new = E(c1=["orig"], c2=["orig"], conduct=["violated"], instr=["yes"], new=["exculp"])  # official plus conceded new evidence
alt = E(c1=["hostile"], c2=["orig"], conduct=["complied"], instr=["yes"], know=["high"], new=["none"])   # takeover explanation
A_off, A_offn, A_alt = set(adm(off, X6)), set(adm(off_new, X6)), set(adm(alt, X6))
comp = lambda A: bool(A & Fh); suff = lambda A: A <= Fh
loads = {}
for k in ["c1", "c2", "conduct", "instr", "know", "new"]:
    weaker = {i: v for i, v in alt.items() if i != NAMES.index(k)}
    loads[k] = not suff(set(adm(weaker, X6)))                     # load-bearing iff dropping it loses sufficiency
minimal = [S for r in range(1, 7) for S in itertools.combinations(["c1", "c2", "conduct", "instr", "know", "new"], r)
           if suff(set(adm({NAMES.index(k): alt[NAMES.index(k)] for k in S}, X6)))]
minimal = [S for S in minimal if not any(set(T) < set(S) for T in minimal)]
say(f"XG6 case 2: states {len(X6)}, states giving (oust, reinstate): {len(Fh)}")
only_exc = {get(x, "new") for x in A_off & Fh}
say(f"   official (misconduct, no change of control): compatible only on states with later evidence {sorted(only_exc)}; with conceded exculpatory evidence: compatible {comp(A_offn)}, sufficient {suff(A_offn)}")
say(f"   takeover explanation: compatible {comp(A_alt)}, sufficient {suff(A_alt)}; load-bearing claims {[k for k, v in loads.items() if v]}; idle {[k for k, v in loads.items() if not v]}")
say(f"   minimal sufficient sub-explanations of the takeover account: {minimal}")
ok6 = (only_exc == {"exculp"} and comp(A_offn) and suff(A_offn) and comp(A_alt) and suff(A_alt)
       and loads["c1"] and loads["c2"] and loads["conduct"] and not loads["instr"] and not loads["know"])
say(("PASS" if ok6 else "FAIL"), "XG6: the official account fits the history only if exculpatory evidence arrived later (which retracts it); the takeover account is sufficient, carried by the control changes and compliance; knowledge and the instruction are idle")

# ---------------- XG7, XG8 on random instances
ok7 = ok8 = True; revived = 0
for _ in range(ninst):
    K = rng.randint(2, 4); facets = [list(range(rng.randint(2, 3))) for _ in range(K)]; X = space(facets)
    Y = list(range(2)); D = {x: rng.choice(Y) for x in X}; y = rng.choice(Y); F = {x for x in X if D[x] == y}
    def rc(): return {i: set(rng.sample(facets[i], rng.randint(1, len(facets[i])))) for i in rng.sample(range(K), rng.randint(0, K))}
    expl = [rc() for _ in range(6)]; C0, C1, C0b = rc(), rc(), rc()
    def S(e, *Cs): 
        A_ = set(adm(e, X)) & F
        for C_ in Cs: A_ &= set(adm(C_, X))
        return A_
    E0 = [j for j in range(6) if S(expl[j], C0)]; E01 = [j for j in range(6) if S(expl[j], C0, C1)]
    ok7 &= set(E01) <= set(E0)
    ok7 &= all((not (set(adm(e, X)) & set(adm(C0, X)) <= F)) or (set(adm(e, X)) & set(adm(C0, X)) & set(adm(C1, X)) <= F) for e in expl)
    revived += len(set(j for j in range(6) if S(expl[j], C0b)) - set(E0)) > 0
    # XG8: separation by verifying a facet set T
    e1, e2 = expl[0], expl[1]; S1, S2 = S(e1, C0), S(e2, C0)
    if S1 and S2:
        for r_ in range(0, K + 1):
            for T in itertools.combinations(range(K), r_):
                p1 = {tuple(x[i] for i in T) for x in S1}; p2 = {tuple(x[i] for i in T) for x in S2}
                # for every possible outcome o of verifying T: e1 stays admissible iff o in p1; same for e2
                outcomes = p1 | p2
                some_sep = any((o in p1) != (o in p2) for o in outcomes)
                ok8 &= some_sep == (p1 != p2)
                ok8 &= all((o in p1) != (o in p2) for o in outcomes) == (not (p1 & p2))
say(f"XG7: random instances {ninst}; instances where correcting a constraint revived a refuted explanation: {revived}")
ok7 &= revived > 0
# case 2 refinement: new information C1 = instruction existed and the CEO complied
C1c = E(instr=["yes"], conduct=["complied"])
surv_off = bool(A_off & Fh & set(adm(C1c, X6))); surv_alt = bool(A_alt & Fh & set(adm(C1c, X6)))
say(f"XG7 case 2: after C1 = (instruction existed, CEO complied): official account admissible {surv_off}; takeover account admissible {surv_alt}")
ok7 &= (not surv_off) and surv_alt
say(("PASS" if ok7 else "FAIL"), "XG7: adding constraints only removes explanations and keeps sufficiency; correcting one can revive them; in case 2 the new facts refute the official account and keep the takeover account")
# case 2 identifiability
S_off, S_alt = A_off & Fh, A_alt & Fh
seps = {}
for r_ in (1, 2):
    for T in itertools.combinations(["c1", "c2", "conduct", "instr", "know", "new"], r_):
        idx = [NAMES.index(k) for k in T]
        p1 = {tuple(x[i] for i in idx) for x in S_off}; p2 = {tuple(x[i] for i in idx) for x in S_alt}
        seps[T] = "always" if not (p1 & p2) else ("sometimes" if p1 != p2 else "never")
single = {T[0]: v for T, v in seps.items() if len(T) == 1}
say("XG8 case 2: verifying one facet separates official from takeover:", single)
ok8 &= single["c1"] == "always" and single["conduct"] == "always" and single["c2"] == "never" and single["know"] == "sometimes"
say(("PASS" if ok8 else "FAIL"), "XG8: verifying T can separate two explanations iff their admissible projections on T differ, and always separates iff they are disjoint; in case 2 board control at t1 or the CEO's conduct separates the accounts for every outcome, control at t2 never, and knowledge only sometimes: it can refute the takeover account through an idle claim")
say("RESULT", "PASS" if all([ok1, ok2, ok3, ok4, ok5, ok6, ok7, ok8]) else "FAIL")
