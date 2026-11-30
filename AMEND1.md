# Study 91 AMEND1 (2026-11-23), registered BEFORE any check91 run and before the rerun of the walks.
Run 1 (frozen code, PREDICTION91 hashes): 4 of the 6 held-out walks stopped with "tracking failed on the detour" (path 0 L20 at
t = 8.9377; path 0 L30 at 5.2292; path 1 L30 at 7.9903; path 2 L30 at 9.825); paths 1 and 2 at L20 completed. Logs and pickles kept in
walks_run1/. No check was run on run 1.
Diagnosis (diag/diag_crash.py, diag/crash_*.txt; tracker internals only, no check quantities): the failing strands are genuine
critical points near the boundary of the torus, with some u_i + v_j ~ 6e-9 while |u|, |v| ~ 73; the cancellation exceeds double
precision (Jacobian condition ~ 1e12). Worse at L = 30, as expected for the large-L (tropical) limit.
Amendment: the tracker's arithmetic (unknowns, residuals, predictor and Newton solves) is done in extended precision (numpy
clongdouble, 64-bit mantissa, eps 1.1e-19) with a batched Gaussian elimination (lib91.solve_ld); nothing else changes: same steps,
tolerances, detours, event definitions, checks and thresholds. check91: determinants are taken after casting to complex128.
Test (diag/test_ld.py): from the two diagnosed crash points the amended tracker passes 12 further substeps.
All six walks are rerun with the amended code (including the two that completed), then check91 runs once.
The frozen run-1 library is kept as lib91_v1_frozen.py.
