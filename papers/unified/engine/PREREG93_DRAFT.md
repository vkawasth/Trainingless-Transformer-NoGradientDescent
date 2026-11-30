# PREREG93 (DRAFT, NOT FROZEN, NOT RUN) -- Study 93: verification against colluding sources
Author: Vinay K Awasthi, Johns Hopkins University. Synthetic only. Drafted 2026-11-26. Freezing (SHA-256 in FROZEN.txt) and any run
require the author's explicit authorisation. Check prefix to be reserved at freezing (grep then).

## Theorem audit (done before drafting; these are NOT registered, they are forced)
F1. A larger coalition has every strategy of a smaller one, so the guaranteed detection value V(s, B) is non-increasing in the
    coalition size s and non-decreasing in the budget B.
F2. A lie on a facet that some honest source also records produces a gluing failure (prop:truthglue (i)): it is detected at zero
    audit cost. So if every facet a fabrication must change is recorded by more than s sources, V(s, 0) = 1.
F3. With s = 1 and redundancy 1 everywhere, the game is the single-source game of prop:verifycut and the structured LP.
What is not forced: how audit budget and recording redundancy trade off when coalitions are partial. That is what is registered.

## Model (fixed before any run)
Sources S = 4; facets K = 8; each facet is recorded by a random non-empty set of sources (redundancy 1-3, uniform);
facet costs uniform on {1,2,3}; hidden binary state; decision rule a random threshold of a random positive weighting of facets;
the true state gives decision y; the fabricator defends the opposite decision. A coalition of s sources can falsify a facet
without a gluing failure only if it holds every source recording that facet. Verifier: mixed audit over facet subsets within
budget B (exact LP). Fabricator: best coalition of size s and best feasible lie-set given that coalition.
Ensemble: 500 instances from a seeded generator (seed fixed at freezing), s in {1, 2, 3}, B in {2, 4, 6}.

## Registered predictions (draft wording; thresholds fixed at freezing and never changed)
P1 (redundancy beats audit at the margin). Over instances with 0 < V(s,B) < 1, adding one recording source to the cheapest-to-cover
   load-bearing facet raises V more than adding one unit of budget, in at least 60% of instances, for s = 2.
P2 (audits concentrate where redundancy is low). In the minimax audit (ties broken by minimal total cost, then lexicographically),
   the share of audit probability mass on redundancy-1 facets exceeds their share of facets in at least 70% of instances, s = 2.
P3 (collusion threshold). The fraction of instances with V(s, B=4) = 0 rises from s = 1 to s = 2 by at least 0.15.
Decision rule: each prediction PASSES or FAILS on its stated threshold; no secondary analyses enter a verdict.

## Not run until authorised. Failures recorded and kept; thresholds never changed; amendments before any rerun.
