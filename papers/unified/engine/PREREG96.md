# Study 96 — Fisher-metric tripoints on a real tiling: the ideal country, the emergent country, and the two views of it

Registered 2026-11-27, before the registered data were generated. Author: Vinay K Awasthi, Johns Hopkins University (vawasth1@jh.edu).

## Data policy
Real public geography only: the 57 tripoints of the contiguous United States from Study 95's held-out `truth95.json`
(us-atlas 3.0.1, U.S. Census cartographic boundaries). The Four Corners quadripoint is excluded (it is not a tripoint) and
reported. All probabilities, effects, planes and decisions are synthetic, from a seeded generator (`core96.py`). No
observational data are used.

## Model (core96.py; frozen)
- Each tripoint v is a 4-state junction cell with law p_v ~ Dirichlet(20,20,20,20); its tangent space T_v has dimension 3 and
  carries the Fisher metric g = diag(1/p_v). Each state has a 4-state law p_i ~ Dirichlet(20,...).
- Each incident state i influences the cell through a rank-2 dependence effect whose image is its plane S_{i,v} in T_v:
  P(Y_v | x_1, x_2, x_3) = p_v + kappa_v sum_i (f1_i(x_i) s1_i + f2_i(x_i) s2_i), (s1_i, s2_i) Fisher-orthonormal in S_{i,v},
  f mean-zero, unit-variance, uncorrelated under p_i; kappa_v = rho * kmax_v with kmax_v the plane-independent positivity bound.
- Ideal country (country maker's plan): every junction closed along the best common line of the states' preferred planes.
- Emergent country (held out): the true planes after the rounds below. Round 0: every state uses its preferred plane (seeded,
  uniform). Country maker (CM; sees the cell and all three states, i.e. order 3): estimates each plane by Fisher-weighted PCA of
  the pairwise (state, cell) table, computes the normalized Fisher volume |n1^n2^n3| of the three unit Fisher normals, and calls
  the junction open if it exceeds tau. For a junction called open it broadcasts the best common line (smallest eigenvector of
  sum n_i n_i'); a broadcast line is never changed. Each state complies with probability c per round (for all its broadcast
  junctions): its plane becomes the plane containing the line closest to its current plane. Two rounds; the CM observes again
  after each (fresh samples).
- Decision maker (DM; order 2, border function only): sees that each of its borders works (two distinct planes in T_v always
  meet in a line), has no three-way closure test, so its view is "every junction closes".
- Registered parameters: N = 300000 cell samples per junction per observation; rho = 0.9; tau = 0.10;
  c in {0, 0.3, 0.6, 0.9, 1}; **registered seed 960096** (the same country for every c).

## Theorem audit (audit96.py, FW1-FW6 PASS, run before registration) — forced facts, NOT predictions
- F1 (FW1) dim(S1 cap S2 cap S3) = 3 - rank(n1,n2,n3); closure iff n1^n2^n3 = 0; S1 cap S2 cap S3 = l12 cap l13 (meet of meets),
  so any one state that held both its border geometries could decide closure. That is why the DM is given border function only.
- F2 (FW2) lines-first model: l12^l13^l23 = -2 d1^d2^d3; rank only 1 or 3 (not used as the generator; it closes all-or-nothing).
- F3 (FW3) planes through a common line close; with perfect detection the closure probability is c^3 after one broadcast
  (0, 0.027, 0.216, 0.729, 1) and (1-(1-c)^2)^3 after two (0, 0.1327, 0.5927, 0.9703, 1) at c = 0, 0.3, 0.6, 0.9, 1. The
  FW3 message first printed 0.1255 and 0.6815 for the two-round values (a hand-typed error in the message text; the check
  itself is symbolic and was unaffected); corrected before registration, the old output kept as audit96_output_dev2_msg.txt.
- F4 (FW4) Fisher-minimal coherent allocation z* = G^{-1}A'(AG^{-1}A')^+ b (used for the cost interpretation only).
- F5 (FW5) closure is metric-free; the normalized volume is Fisher.
- F6 (FW6) expected closure fraction = mean_v[d0_v (1-(1-c)^2)^3 + d1_v c^3] given the CM's first-broadcast record; a junction the
  CM never broadcasts never closes. Hence: the DM's error equals the open fraction (forced); at c = 1 every junction still open
  after round 2 is a CM blind spot (forced); at c = 0 nothing closes (forced).

## Pinning check (Study 93 lesson)
Design pilot: seeds 6001-6004 (pilot96.py; pilot96_output_part1.txt and pilot96_output.txt). Two earlier pilot runs at
N = 2000 (rho 0.5 and 0.9, Dirichlet(5) laws) showed specificity 0.03-0.16 (estimation noise swamped closure); their output was
printed, not saved; this is recorded here. Calibrated pilot: specificity 0.975-1.000, round-0 sensitivity about 0.86, blind
junctions' round-0 true volume max 0.104, closure 0.833 and 0.890 at c = 0.9, 1 (forecasts 0.970, 1), CM final error below DM
error at c <= 0.6 in all four seeds, median ideal-line angle 1.7-2.3 deg.
P1 and P2 are near-pinned by the calibration: CALIBRATION CHECKS, not evidence. P4 at c = 1 is forced as soon as one junction is
blind (expected); at c = 0.9 it is near-pinned. P3, P5 and P6 are the substantive predictions; P5 is uncertain at c = 0.6
because compliance is shared by each state's junctions (pilot DM error 0.175-0.754 at c = 0.6).

## Predictions (single registered run; each judged separately; thresholds not changed after the run)
- P1 (calibration) CM specificity, pooled over rounds 1-2 and all c, >= 0.90.
- P2 (calibration) CM round-0 sensitivity >= 0.75.
- P3 Blind spots are near-closed: every junction never broadcast (c = 1 run) has round-0 true normalized volume <= 2 tau = 0.20.
- P4 Closure after round 2 is strictly below the perfect-detection forecast at c = 0.9 and at c = 1.
- P5 The CM's view is closer to the emergent country than the DM's (fewer misclassified junctions after round 2) at c = 0, 0.3, 0.6.
- P6 Ideal vs emergent: among junctions closed after round 2, the median Fisher angle between the broadcast line and the ideal
  line is <= 5 degrees, at each c in {0.3, 0.6, 0.9, 1}.
- Reported, not predicted: CM vs DM error at c = 0.9 and 1; the detection-conditioned forecast vs observed closure; Fisher cost
  (sum of largest principal angles moved) and volume reduction per unit cost; the quadripoint is excluded.

## Procedure
Freeze this file, core96.py, run96.py, audit96.py, pilot96.py, their outputs and truth95.json with SHA-256 (FROZEN.txt) before
running run96.py once. Any change after that is an amendment recorded before any rerun; failures are kept. `run96.py --dry`
(seed 6001, N = 5000, files *_dry) was used only to check that the code runs; its verdicts are meaningless at that N.
