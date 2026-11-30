# Study 95 — End-to-end tiling test: what a decision maker (order <= 2) and a country maker (order <= 3) can see of a held-out tiling

Registered 2026-11-27, before the registered data were generated. Author: Vinay K Awasthi, Johns Hopkins University (vawasth1@jh.edu).

## Data policy
The geography is a real tiling: the contiguous United States (48 states and DC; us-atlas 3.0.1 `states-10m.json`, U.S. Census
cartographic boundaries). All probabilities, effects, offsets and decisions are synthetic, from a seeded generator (`core95.py`).
No observational data are used.

## Held out
`truth95.json` (sha256 in FROZEN.txt): the 107 borders, the 57 tripoints, the quadripoint (Four Corners), the point contacts
(AZ-CO, NM-UT), the bridge (ME-NH). It is read only by the generator and the comparator. The decision maker (DM) and the country
maker (CM) read only the generated weather categories, the measured offsets, and `public95.json` (state list and the Census
division hierarchy H). The lateral interfaces I (borders) are hidden.

## Generator (core95.generate), registered parameters
N = 4000 occasions; sigma = 1.0; pi_act = 0.6; eps = 0.2; tau = 0.3; K_tamper = 4; Delta = 2.0; **registered seed 950095**.
Weather X = 2b + j: border bit b from Gaussian fronts on true borders; junction bit j from parity couplings at randomly
activated, state-disjoint junctions (tripoints and the quadripoint). Offsets for every pair: potential difference + N(0, tau^2);
K_tamper borders (held out) carry +Delta.

## Theorem audit (run before registration; audit95.py, TJ1-TJ4 PASS) — forced facts, NOT predictions
- F1 (TJ1, TJ2): in the population, order-2 Walsh signal exists exactly on borders; order-3 exactly on tripoints; the quadripoint
  is pure order 4 (invisible at order 3); point contacts carry no order-2 signal.
- F2 (TJ3): on this map the triangles of the border graph are exactly the 57 tripoints; the quadripoint is a 4-cycle (no triangle).
  So an order-2 observer who knows the map is planar can complete the tripoints topologically.
- F3 (TJ4): ME-NH is the only bridge; a tamper there has zero obstruction and cannot be detected by any offset method.
- F4: the rescaled contraction round trip is exact when kappa > 0 (prop:contractround, thm:hiercoh).
- F5: with 9 routes and non-uniform weights the order-3 aggregate is not determined by orders 1-2 (prop:wedgehide).

## Pipelines (core95; frozen)
- DM (orders <= 2): Pearson X^2 of every pair (= N times the squared Fisher norm of the dependence effect), df 9, BH q = 0.05
  -> border graph G_DM. Topological completion: triangles of G_DM = DM's junctions. Matching: L1 fit of potentials on G_DM from
  the offsets; flag |residual| > 3.0 x robust scale (1.4826 x median of nonzero residuals on borders lying on a cycle).
  Hierarchy: aggregates A^(1), A^(2) at the country (divisions as branches, levers at angles 2 pi d/9, weights = products of
  division sizes), permutation p-values (200 permutations, seed 0); allocation of R = 2 A^(2) down to the states by the
  rescaled contraction and minimal-norm right inverses; rebuilt upward.
- CM (orders <= 3): as DM, plus the no-three-way-interaction G^2 test (IPF, df 27) on the triangles of its order-2 graph,
  BH q = 0.05 -> CM's junctions; plus A^(3) with its permutation p-value.

## Pinning check (Study 93 lesson)
Pilot (seeds 9001-9008, pilot95_output.txt): edge recall 0.935-0.981 and FDP 0.019-0.064; DM topological junction recall
0.789-0.947, FDP 0-0.043; CM junction recall 0.702-0.860, FDP 0; tamper recall 0.5-1.0, FDP 0-0.5; point contacts never called.
P1 (recall part) and P2 are near-pinned by the design: they are CALIBRATION CHECKS of the pipeline, not evidence. P3-P6 are
genuinely uncertain at the registered settings. P7's significance parts are expected to pass; the round trip is forced (F4).

## Predictions (single registered run; each judged PASS/FAIL separately; thresholds are not changed after the run)
- P1 (calibration) DM borders: recall >= 0.90 and FDP <= 0.10.
- P2 (calibration) DM calls neither point contact (AZ-CO, NM-UT) a border.
- P3 DM topological junctions (triangles of G_DM) vs the 57 tripoints: recall >= 0.75 and FDP <= 0.10.
- P4 CM data junctions vs the 57 tripoints: recall >= 0.60 and FDP <= 0.10.
- P5 DM topological recall >= CM data recall.
- P6 Tampering: recall >= 0.50 and FDP <= 0.50 against the K = 4 tampered borders; if ME-NH is tampered it is not flagged (F3).
- P7 Hierarchy: DM's A^(2) and CM's A^(3) both have permutation p <= 0.05; round-trip relative error of the DM allocation <= 1e-8.
- Also reported (forced, not predictions): the quadripoint is missed by both (no 3-subset called by CM; not a triangle of G_DM
  unless P2 fails).

## Procedure
Freeze this file, run95.py, core95.py, audit95.py, geo95.py, truth95.json, public95.json and states-10m.json with SHA-256
(FROZEN.txt) before running run95.py once. Any change after that is an amendment, recorded before any rerun; failures are kept.
