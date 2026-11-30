# Study 100 — The dP6 thimbles, transported outward in stages: convergence of the degree, lobes, and the kagome lines

Registered 2026-11-27, before any vanishing cycle was transported beyond R = 480. Author: Vinay K Awasthi, Johns Hopkins University
(vawasth1@jh.edu).

## What is informed and what is blind
INFORMED (declared): the swapped face labeling (derived in Study 99); the corrected Euler characteristics (torsion objects carry the
Study 75 shift [-1], chi = +1); Study 98's degrees at R = 480 (five thimbles constant, thimble 2 not; raw signs -1, +1, +1, +1 on
thimbles 1, 2, 3, 6). With the CI3 orientation flips (LD3: thimbles 1 and 4 reversed) the R = 480 signs are already all +1, so U4 is
not blind at R = 480; it is blind only if R* > 480. BLIND: everything at R = 1500, 4800, 15000, 48000.

## Theory link (stated and proved in the paper as a lemma before evaluation)
If T_theta meets the full thimble L transversally and the end of L avoids the region swept by the stopped wrapping of T_theta, then
chi HW(T_theta, L) = +- deg_theta(Arg|L) (the Euler characteristic needs only generators and their mod-2 gradings; end avoidance
removes wrapping chords; on an open stratum stalk and costalk differ by the even shift [2]). The degree of the truncated thimble equals
that of the full thimble on any face that Arg of the outer annulus avoids; the ladder tests this.

## Method (geom100.py, ray100.py, stage_rung100.py, evaluate100.py; frozen)
Ladder R = 480 (Study 75 loops, CI3 flips), 1500, 4800, 15000, 48000 along arg s = 0.3; transport of each loop along the ray by the
horizontal lift (Study 75 method); one rung per stage, checkpointed, no degrees during transport. Degree maps as in Study 98.
The ray routine was piloted on P2 (LD4): degrees unchanged from 480 to 4800.

## Audit (audit100.py, LD1-LD4 PASS before registration)
LD1 compact-edge lines = kagome circles at pi (they cross both deep faces); LD2 prediction (lower, upper) = (0,1), (0,1), (0,1),
(0,0), (0,0), (1,0); LD3 orientation flips; LD4 P2 pilot.

## Registered checks (evaluate once after all rungs)
- U1 (calibration) every loop on its fibre (residual < 1e-6), Arg winding (0,0), every rung.
- U2 convergence: R* = the first rung at which all six degrees are constant on the deep faces AND unchanged at the next rung exists
  (so R* <= 15000).
- U3 at R*, |degree| (lower, upper) equals the prediction LD2 for all six thimbles.
- U4 at R*, all nonzero degrees have one common sign (after the CI3 flips).
- U5 (registered classification, not pass/fail): lobe mass = share of Arg arc length >= 0.5 rad from the stop lines, at R = 480 and
  48000; 'shrink' = halved or better for every thimble. Row 1: shrink and U2 pass (supports the degree approximation); row 2: no
  shrink but U2 pass (pants/kagome occupancy alone is not an obstruction); row 3: no shrink and U2 fail (supports the structural
  obstruction). Also reported: the share of lobe mass within 0.1 rad of the kagome lines (does a persistent lobe sit on them?).
- If U2 fails, U3 and U4 are recorded as not evaluated (FAIL), and the wrapped-pairing comparison stays the open question.

## Procedure
Freeze this file and geom100.py, ray100.py, stage_rung100.py, evaluate100.py, audit100.py, audit100_output.txt, prediction100.json
(sha256 in FROZEN.txt). Run stages 1-4 (resumable per thimble), then evaluate100.py once. A numerical breakdown in a stage is recorded;
any fix is an amendment written before a rerun.
