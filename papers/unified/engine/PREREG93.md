# PREREG93 -- Study 93: verification against colluding sources. FROZEN 2026-11-26 (SHA-256 in FROZEN.txt) before any code
# for this study was written and before any instance was generated. Authorised by the author ("freeze and run 93").
Author: Vinay K Awasthi, Johns Hopkins University. Synthetic only. Verdict check ids: S93P1, S93P2, S93P3 (grep 2026-11-26: prefix
S93 unused). Origin: PREREG93_DRAFT.md (kept). Predictions and thresholds are those of the draft, unchanged; this version only
fixes the details the draft left open, so that the implementation has no discretion.

## Theorem audit (forced; NOT registered)
F1. A larger coalition has every strategy of a smaller one: V(s, B) is non-increasing in s and non-decreasing in B.
F2. A lie on a facet that some honest source also records produces a gluing failure (prop:truthglue (i)), detected at zero cost.
    If every fabrication must change a facet recorded by more than s sources, V(s, 0) = 1.
F3. With s = 1 and redundancy 1 everywhere the game is the single-source structured game (prop:verifycut).
These are checked on every instance as sanity gates (G1: F1 monotonicity; G2: LP status optimal). A gate failure is reported and
the instance is excluded from every verdict; if more than 5% of instances fail a gate, the study is INCONCLUSIVE.

## Model
Instance generator (numpy default_rng(seed + instance index)):
 - S = 4 sources, K = 8 binary facets; hidden state x in {0,1}^8.
 - Recording: for each facet, redundancy r uniform on {1,2,3}, then r distinct sources uniformly at random.
 - Cost of auditing a facet: uniform on {1,2,3}.
 - Decision: weights w_i ~ U(0,1), threshold tau ~ U(0, sum w); D(x) = 1 iff w.x >= tau. Truth x* uniform on {0,1}^8.
   If D is constant on {0,1}^8 the instance is redrawn (next draw of the same generator).
 - The fabricator defends the opposite decision: it claims a state z with D(z) != D(x*). The lie-set of z is the set of facets
   where z differs from x*. A coalition Q of s sources can make such a claim without a gluing failure iff every facet in the lie-set
   is recorded only by sources in Q. Feasible lie-sets for (Q, s): those of claims satisfying this; the fabricator chooses Q (any of
   the C(4, s) coalitions) and a feasible lie-set.
 - Verifier: a mixed strategy over audit sets (subsets of facets with total cost <= B). Payoff: detection = 1 if the audit meets
   the lie-set. V(s, B) = max over mixed audits of min over (Q, feasible lie-set) of the detection probability (LP, scipy HiGHS);
   V = 1 if no coalition of size s has a feasible lie-set.
 - Audit marginals for P2: among optimal audits, the one of minimum expected cost (second LP with min detection >= V - 1e-9);
   P(facet i audited) is the total probability of audit sets containing i.
Ensemble: 500 instances, seed 9301 (instance i uses seed 9301 * 1000 + i), s in {1, 2, 3}, B in {2, 4, 6}.

## Registered predictions (thresholds fixed; never changed)
P1 (redundancy beats audit at the margin). Population: pairs (instance, B), B in {2, 4, 6}, with 0 < V(2, B) < 1.
   Target facet: among facets that occur in some minimal feasible lie-set for s = 2, the one with the smallest redundancy
   (ties: lowest audit cost, then lowest index) that is recorded by fewer than 4 sources; the added recorder is the lowest-index
   source not already recording it. If no such facet exists the pair is excluded.
   Delta_rec = V(2, B) after adding the recorder minus V(2, B); Delta_bud = V(2, B + 1) - V(2, B).
   PASS iff Delta_rec > Delta_bud + 1e-9 in at least 60% of the population; otherwise FAIL.
P2 (audits concentrate where redundancy is low). Population: pairs (instance, B), B in {2, 4, 6}, with V(2, B) > 0, at least one
   redundancy-1 facet and at least one facet of higher redundancy. Share = sum over redundancy-1 facets of P(audited) / sum over
   all facets of P(audited). PASS iff Share > (number of redundancy-1 facets / 8) in at least 70% of the population; else FAIL.
P3 (collusion threshold). Z(s) = fraction of instances with V(s, 4) < 1e-9. PASS iff Z(2) - Z(1) >= 0.15; otherwise FAIL.
Each prediction PASSES or FAILS on its threshold. If a population has fewer than 30 members the prediction is INCONCLUSIVE.
No secondary analysis enters a verdict.

## Order of runs
Freeze this file; write the code (study93.py); record its SHA-256 in FROZEN.txt before the registered run; smoke test on seed 9399
with 3 instances (crash check only, reported, not analysed); registered run on seed 9301; verdicts to verdicts93.log.
Failures are recorded and kept. Thresholds and seeds are never changed. Amendments, if any, come before any rerun.
