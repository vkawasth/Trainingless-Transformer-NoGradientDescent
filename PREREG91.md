# Study 91: the 3x4 table (cloud seeding with two seeding agents), strand level. Registered 2026-11-23 before the held-out seed 9102 is
# generated or walked. Prefix QF (grep: unused). Synthetic data only. Scope: base level (critical points and values of the mirror and
# their strands in C), the exact toric facts, and the decision band. NOT in scope: Floer theory (the fibres of W are complex 5-folds;
# our Floer pipeline needs curves), K-classes of the 96 thimbles, full enumeration of chambers.

## Setting
Rows (AgI-seeded, salt-seeded, unseeded storms), columns (no rain, below, normal, above). Weekly margins (f_k, g_k), k = 0..13, from the
frozen generator lib91.gen (log-proportion random walks). Mirror W = sum_ij a_ij y^{m_ij}, a_ij = exp(-L f_i g_j), on (C*)^6.
Exact reduction (lib91 docstring): critical points <-> (u, v) with prod_j (u_i + v_j) = exp(-L f_i), prod_i (u_i + v_j) = exp(-L g_j);
critical value = 4 sum u + 3 sum v. Margin-order walls ("ties", the Study 83 L2 definition): f_i = f_k or g_j = g_l.

## Calibration (exploratory, labelled; calib/)
C1 2x3 anchor: the reduced solver reproduces the six mirror83 critical values at the Study 83 base point (anchor23.py).
C2 3x4: monodromy finds 96 solutions (count34.py, bridge.py); tracking needed relative residuals, a corrector bound and per-path steps
   (path jumping seen and fixed in calibration); ill-conditioned roots with |u_i + v_j| ~ 1e-7 occur.
C3 calibration path (seed 9101, path 0, L = 20; walk_cal.py): 748 collisions of real critical values, 40 caustics. Every one of the
   8 ties crossed carries 10-12 collisions at the tie (within 1e-6); 659 collisions lie OFF the ties. The first caustic loop gives
   winding -3 pi with the pair exchanged and the other 94 strands fixed.
C4 2x3 with the same machinery (walk23.py, seed 8501, six paths): 16 collisions, all 16 on ties (as in Studies 83/85).
So the 2x3 statement "collision walls = margin-order walls" does not carry over to 3x4 as stated; the registered checks test the refined
picture below.

## Base point and starts
Base point: calibration point 2 of seed 9101 (lib91.base_point), solved by lib91.solve (seed 1, target 96); continued to week 0 of each
path along the complex-bent straight path (lib91.start_solutions). Walk: lib91.Walker.run, 40 substeps per week, straight steps unless a
path fails or two solutions come closer than 1e-4 (then an upper semicircle, then subdivision). Events: lib91.analyse.

## Held-out data
Seed 9102, paths 0, 1, 2 (lib91.gen(9102)), L = 20 and L = 30.

## Checks
QF1 (exact). The 12 cell exponents span Z^6 = Z^12/(rows, columns); the normalized volume of their convex hull is 96; the anticanonical
    margins (4,4,4 | 3,3,3,3) lie on no chamber wall (no sum_I f = sum_J g with I, J nonempty proper); the transportation polytope at
    those margins is simple with 96 vertices.
QF2 (solver). At the base point at L = 20 and L = 30: 96 distinct solutions (min separation > 1e-6), relative residual < 1e-10,
    min |det J| > 1e-14; the 2x3 anchor reproduces mirror83 to relative 1e-9; at week 0 of every held-out path, 96 distinct solutions.
QF3 (tie collisions are symmetric pairs). For every tie crossed by a held-out path, at L = 20 and L = 30: at least one collision lies
    within 1e-6 of the tie, and every collision within 1e-6 of a tie pairs two critical points exchanged by the transposition of the
    tied rows or columns (P_b equals P_a with those rows or columns swapped, to 1e-6 relative).
QF4 (off-tie collisions exist and depend on L). On every held-out path at L = 20 there is at least one collision farther than 1e-3 from
    every tie; at most 5% of the L = 20 off-tie collision locations have an L = 30 collision within 1e-6; every tie carries collisions
    at both L (tie collisions are L-independent).
QF5 (local braids). On each held-out path at L = 20, the first 5 caustics and the first 5 off-tie collisions with no other event within
    2e-3: a loop of radius 1e-3 around a caustic exchanges the pair with |winding of v_a - v_b| = 3 pi (+- 0.05 pi) and fixes every other
    strand; around an off-tie collision it fixes every strand and |winding| = 2 pi (+- 0.05 pi).
QF6 (decision band, exact). For q = P(above | AgI-seeded) at every integer week of the held-out paths with integer margins
    (n = 120 storms, largest-remainder rounding), the LP band over the transportation polytope equals the Frechet band
    [max(0, F1 + G4 - n), min(F1, G4)] / F1 and its optimal vertices are integral.
R7  RECORD (no pass/fail): Stokes events (s0 = R e^{0.3 i}, R = 2 max |v| along the path) at L = 20 and 30; counts of collisions and
    caustics.
Failures recorded and kept; amendments before reruns; no threshold changes.
