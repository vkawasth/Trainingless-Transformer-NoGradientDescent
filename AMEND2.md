# Study 91 AMEND2 (2026-11-23), registered BEFORE any check91 run and before rerunning the failed walk.
Run 2 (AMEND1 code): 5 of 6 walks completed; path 0 at L = 30 stopped at t = 5.925 ("tracking failed on the detour"). Log kept in
walks_amend1_fail/. No check was run.
Diagnosis (diag/diag_crash2.py, diag/crash2_0_L30.txt; tracker internals only): six strands near the torus boundary with
min |u_i + v_j| ~ 2e-11, |x| ~ 660 and Jacobian condition ~ 1e16-1e17, beyond extended precision (eps 1.1e-19). Same phenomenon as
AMEND1, more extreme at L = 30 (dynamic range grows like e^{L * spread}).
Amendment: a strand that fails in extended precision is retracked alone in multiprecision (mpmath, 50 digits; class lib91.MPStrand:
same predictor-corrector, same step and corrector bounds, relative residual < 1e-20); the result is stored in extended precision and
the next step again tries extended precision first. Nothing else changes (events, checks, thresholds). The fallback is entered only
where the AMEND1 code fails, so the five completed walks are unchanged by it and are not rerun; path 0 at L = 30 is rerun from start.
Test (diag/test_mp.py): path 0, L = 30 passes t = 5.925 and reaches t = 6.2 (356 s).
The AMEND1 library is kept as lib91_amend1_frozen.py.

## AMEND2 erratum (registered before the next rerun)
The first AMEND2 rerun of path 0 at L = 30 crashed (ZeroDivisionError inside the multiprecision fallback; log kept as
walks_amend1_fail/run_9102_0_L30_amend2_bug.log). Cause: an implementation bug, not a change of method: the conversion from extended
precision to mpmath went through Python complex (double precision), rounding a tiny u_i + v_j to exactly 0. Fixed: conversions in
both directions now preserve all extended-precision digits (lib91._mp_vec, _mp2ld); a division by zero in the start polish returns
"not tracked" instead of raising. Nothing else changes. Path 0 at L = 30 is rerun from start.
