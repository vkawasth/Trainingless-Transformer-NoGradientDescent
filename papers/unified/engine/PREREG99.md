# Study 99 — The face-labeling sign, decided on the P2 mirror

Registered 2026-11-27, before any P2 thimble was transported. Author: Vinay K Awasthi, Johns Hopkins University (vawasth1@jh.edu).

## Why
Study 98 matched the dP6 thimbles to the sheaves kappa(F_i) only after exchanging the two big faces of T^2 (post hoc). Any map
exchanging the faces is -1 times a hexagon symmetry, which on dP6 is the Cremona involution, the very ambiguity Study 69 resolved.
So the swap is either a convention (Arg vs M_R/M, the op/dual of GPS) or a real conflict with Study 69's identification. Study 97's
P2 calibration fixed only the relative sign sigma of open and closed polytopes, not the absolute orientation. P2's fan is not
centrally symmetric, so its thimbles decide the absolute convention, independently of dP6.

## Setup (geom99.py, transport99.py; frozen)
W = a1 x + a2 y + a3/(xy), a = (1, 1.3, 0.7) (positive, generic); exponents = the P2 rays of Study 97's calibration; s0 = 480 e^{0.3 i}
(as in Studies 75 and 98); straight vanishing paths; transport = Study 75's method re-implemented for a general W. Positions 1..3
by increasing arg(v - s0), the Study 45 convention under which dP6 thimble i -> F_i with Hom(F_i, F_j) != 0 for i < j.
Degree maps: the Study 98 method (core98.torus_degree), 80 x 80 grid, deep faces = >= 0.5 rad from the three lines <v_k, theta> = 0.3.

## Audit (audit99.py, SG1-SG4 PASS before registration)
SG1 exact critical points; SG2 the stalk Euler characteristics of kappa(O(k)) on the two faces (Study 97 model, sigma = -1);
SG3 ordered sequences decide (identity(a) is never swap(b)), while unordered multisets cannot (identity(a) = swap(-2-a); dev run 1 of
the audit used multisets and is kept, superseded); SG4 deep samples exist.

## Registered checks (stage 1 transports and saves loops only; stage 2 evaluates once)
- S1 (calibration) loops on the fibre (residual < 1e-6) with Arg winding (0, 0).
- S2 (calibration) each thimble's degree is constant on the deep interior of each big face.
- S3 the ordered |degree| sequence (up to cyclic rotation, which preserves helices) equals that of (O(a), O(a+1), O(a+2)) for some a
  under exactly one labeling; that labeling is the result (identity or swap).

## Interpretation fixed in advance
- identity: Arg = M_R/M with no reflection. Then Study 98's post hoc swap is NOT a convention: the dP6 thimbles sit where the
  Cremona image of C' sits, in tension with Study 69's choice of (E1, E2, E3) = (D5, D4, D3); to be investigated before Study 100.
- swap: the reflection is a convention of our identification; Study 98's post hoc match is consistent with Study 69, and Study 100
  registers the swapped labeling as derived here, not inherited.
- S2 or S3 fails / no a matches: the degree method does not decide the sign on P2 either; recorded, and the sign stays open.

## Pinning check
S1 is forced if the transport is correct. S2 can fail for the reason analysed for Study 98 (pants-coamoeba lobes; P2's tropical
curve also has trivalent vertices). S3 is genuinely uncertain: either labeling, or neither, can come out.

## Procedure
Freeze this file and geom99.py, transport99.py, audit99.py, audit99_output.txt, audit99_output_dev1.txt, prediction99.json,
stage1_transport99.py, stage2_evaluate99.py (sha256 in FROZEN.txt). Run stage 1 (may be resumed; no degrees), then stage 2 once.
