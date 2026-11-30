# Study 101 — Amendment 1 (Study 101b), written 2026-11-27 after the registered evaluation's calibration X0 FAILED and before any rerun

## What failed and why (post hoc diagnosis, kept: evaluate101_console*.txt, diag in scratch)
The registered evaluation (run 1 stopped by the 50-min background limit after 4 of 6 thimbles, kept; run 2 = the unchanged script
to completion) failed the calibration X0: the mesh's |signed| counts matched Study 100's degrees on only 51% (thimble 1) and 65%
(thimble 2) of deep points. The thimble loops themselves reproduce Study 75 exactly (Hausdorff 0 to 2e-6 rad). The defect is the
mesh: every snapshot was resampled at 400 fixed labels, and on the long thimbles 1 and 2 consecutive resampled points lie up to pi
rad apart in Arg, so per-triangle lifting wraps the wrong way. X1 and X2 therefore cannot be read; the 'folds' they report are mesh
artifacts. The registered verdicts of Study 101 stand as recorded.

## Amendment (Study 101b)
1. Snapshots are stored at FULL resolution with their labels (stage101b.py). Labels are only added by refinement, so each point of a
   snapshot has the same label in the next snapshot: the thimble is parametrized by (snapshot, label) without resampling.
2. Folds are detected by the sign of the Jacobian det(d Arg/dt, d Arg/ds) at every snapshot point whose Arg lies in a deep face
   (evaluate101b.py): a fold over a deep face exists iff both signs occur there (points with |det| < 1e-9 x median excluded and
   counted). This replaces preimage counting and needs no lifting.
3. Registered checks (single evaluation, per thimble then summary):
   - Y0 (calibration) on each deep face a thimble covers, its Jacobian sign (with the CI3 flips) equals the sign of its Study 100
     degree; faces it does not cover carry degree 0.
   - Y1 no folds: one Jacobian sign over each deep face, for all six thimbles built to R = 48000.
   - Y2 hence rank HW = |degree| on the deep faces (rank lemma), and the ranks equal the stalk dimensions (0,1)x3, (0,0)x2, (1,0).
   - The thin-face diagnostic X3 of the original registration is reported from run 2 unchanged.
Thresholds and predictions are those of PREREG101.md; only the measuring instrument changes.
