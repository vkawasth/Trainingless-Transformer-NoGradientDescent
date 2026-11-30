# PREREG94 -- Study 94: redundancy above the coalition size. FROZEN 2026-11-26 (SHA-256 in FROZEN.txt) before any code for this
# study was written and before any instance was generated. Authorised by the author ("go").
Author: Vinay K Awasthi, Johns Hopkins University. Synthetic only. Verdict ids S94Q1, S94Q2, S94Q3 (grep 2026-11-26: prefix unused).
Motivation (stated openly): Study 93's post hoc analysis suggested that a recorder helps mainly when it lifts a facet's redundancy
above the coalition size. Study 94 tests that on a fresh seed with a design checked for pinned quantities.

## Theorem audit (forced; NOT registered)
F1. Adding recorders only removes feasible lie-sets, so V cannot decrease (gate G3: Delta_rec >= -1e-9).
F2. A facet recorded by more than s sources cannot be falsified by an s-coalition.
F3. If the target facet lies in every minimal feasible lie-set, lifting its redundancy above s gives V = 1 (a forced win).
    Such pairs are excluded from the registered populations and reported separately.
F4. V non-increasing in s, non-decreasing in B (gate G1). LP status optimal (gate G2).
Pinning check (the gap found in Study 93): budgets B in {1, 2, 3} against audit costs in {1, 2, 3}, so a lie on facets costing more
than B is undetectable and zero detection is possible at B = 1 and B = 2; no registered quantity is fixed by the parameters.
Gate rule: an instance failing a gate is excluded from every verdict; if more than 5% fail, the study is INCONCLUSIVE.

## Model
Identical generator to Study 93 (PREREG93.md, frozen), reused for comparability: S = 4 sources, K = 8 binary facets, redundancy
uniform {1,2,3} with uniformly chosen recorders, audit costs uniform {1,2,3}, decision D(x) = 1 iff w.x >= tau (w ~ U(0,1),
tau ~ U(0, sum w), redrawn if constant), truth uniform; the fabricator defends the opposite decision; a coalition of s sources can
falsify a facet without a gluing failure iff it holds every recorder of that facet; the verifier mixes over audit sets of total
cost <= B; V = LP value (1 if no feasible lie-set). Ensemble: 1000 instances, instance i seeded with 9401 * 1000 + i.
Coalition size for Q1 and Q2: s = 2. Budgets: B in {1, 2, 3}.

## Intervention (Q1, Q2)
Target facet: among facets occurring in some minimal feasible lie-set for s = 2, the one occurring in the largest number of them
(ties: lowest audit cost, then lowest index), restricted to facets with redundancy <= 2. Lift: add the lowest-index sources not
already recording it until its redundancy is 3 (= s + 1). Delta_rec = V after the lift minus V. Delta_bud = V(2, B + 1) - V(2, B).
Population for Q1, Q2: pairs (instance, B), B in {1, 2, 3}, with 0 < V(2, B) < 1, a target facet, and the target NOT in every
minimal feasible lie-set (F3 excluded).

## Registered predictions (thresholds fixed; never changed)
Q1. Delta_rec > Delta_bud + 1e-9 in at least 60% of the population.
Q2. Delta_rec >= 0.25 in at least 50% of the population.
Q3. Z(s) = fraction of instances with V(s, 1) < 1e-9. Z(2) - Z(1) >= 0.03.
A population below 30 gives INCONCLUSIVE for that prediction. No secondary analysis enters a verdict.

## Order of runs
Freeze this file; write study94.py; record its SHA-256 before the registered run; smoke test seed 9499 with 3 instances (crash check
only); registered run seed 9401; verdicts to verdicts94.log. Failures recorded and kept; thresholds and seeds never changed.
