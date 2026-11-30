# HS3 certification — the Milnor-set sign condition and the completion of the Stein Lefschetz model

Registered 2026-11-28, before the registered run. Author: Vinay K Awasthi, Johns Hopkins University (vawasth1@jh.edu).
User decision (2026-11-28): option 1, full certification; (A) and (B) first, then (C) with a defined protocol; HS3 is not marked
proved unless all three pass; if (C) stalls, the intermediate result is reported and the standard is not weakened. No data of any kind.

## Statement to be certified
For every registered state (42 states of Studies 45-83, as loaded by study84b_lemmas/hs_l1.py), with u = log|z|, rho = |u|^2/2,
Z the radial field (ZW = sum <m,u> c_m z^m) and G = sum <m,u_perp> c_m z^m (G = 0 iff d rho ^ dW = 0, the Milnor set):

   Re(conj(W) ZW) > 0 at every point with G = 0 and |W| >= T' = 720.

T' = 0.75 T < T = 960 leaves room for smoothing the maximum in the completion lemma (below).

## Parts
- (A) V = {|u| <= 24} cap W^-1(D_960) is a Stein Lefschetz fibration in the sense of Giroux–Pardon, Def. 1.4: compact with corners;
  W holomorphic; critical points interior, nondegenerate, distinct values (HS1, HS2-pre, HS4); phi = rho - 288 strictly psh with
  the horizontal boundary a regular level; fibres transverse to it, corners included (HS2). Assembled from records, nothing new is
  computed. Cited: GP Prop. 6.2 (abstract Weinstein Lefschetz fibration, completion = completion of V).
- (B) far region |u| >= 24 (hs3_far.py): arcs of directions, two-monomial elimination with explicit error bounds, uniform over
  the coefficient box [3.73e-4, 0.899]^6 (all states at once, moduli only; phases enter nowhere). Holds for every r >= R_c,
  regardless of |W|.
- (C) core |u| <= 24 (hs3_core.py), per state: 4-D boxes in (u, theta), theta2 in [0, pi] by conjugation symmetry. Each box is
  resolved by (O) |u| > 24 on the box, (W) |W| < T', (G) G != 0, or (S) Re(conj W ZW) > 0 (mean-value enclosures, relative
  inflation 1e-10); otherwise it is bisected. Complete only if no box is unresolved at depth 40. Each state's box sequence and
  verdicts are hashed (SHA-256) so the certificate is reproducible.

## Completion lemma (written, uses (B)+(C))
psi = smoothed max(rho - c, kappa log(|W|^2/T^2) + eps (rho - c)). Where psi >= 0 and the W-branch is active, |W| >= T e^{-delta}
>= T'. There d psi is a nonnegative combination of d rho and kappa dW/W + eps d rho, which vanishes only at a Milnor point with
ZW/W real negative (HTA1). Re(conj W ZW) > 0 excludes that, so psi has no critical points on {psi >= 0}, and (C*)^2 with d^c psi
is the Liouville completion of {psi <= 0}, a corner smoothing of V. Cited: Cieliebak–Eliashberg (completion of exhausting J-convex
functions without critical points at infinity; deformation of Stein structures).

## Theorem audit (audit_hs3.py; HTA1-HTA4 PASS before registration)
HTA1 algebra (Milnor reduction, lambda = 2 ZW / r^2, completion criterion, Levi form of rho); HTA2 the far bound is sound and tight
on 6,944 actual Milnor points (state and box modes); HTA3 every core enclosure contains the sampled values on 60,000 random
boxes; HTA4 the GP Def 1.4 data are on record for all 42 states.

## Development runs (kept, not registered)
hs3_far.py at R_c = 24, 30, 40 (base state) and 24-60 (box): all arcs certified; a bound/value ratio of 0.9995 came from printing
the bound to 3 digits (fixed: full precision; the true minimum ratio is 1.0011). hs3_core.py on the base state at R_lo = 6, 8, 12,
24 with T = 960: no unresolved boxes. Low-R_c searches for (B) were stopped unfinished (not needed).

## Pinning check
After the development runs on the base state, HTR1 is forced (same code, same box) and HTR2 is very likely for the other 41 states
(the coefficients stay in a narrow range); T' = 720 is new and could fail near the critical values (|v| <= 148.4) only if Milnor
points with S <= 0 reach |W| >= 720. What could fail: a state with an unresolved box, or the time limit. HTR4 is a validation,
kept separate from the certificate as the user asked.

## Registered checks (single run, thresholds fixed)
- HTR1 (B) every arc certified at R_c = 24 in the coefficient box.
- HTR2 (C) zero unresolved boxes at every one of the 42 states (|u| <= 24, |W| >= 720).
- HTR3 (A) the GP Def 1.4 hypotheses from the records, with T' between the critical values and T.
- HTR4 (validation, not part of the certificate) root-found Milnor points of the base state with |W| >= 720 all have S > 0.

## What a pass does and does not show
A pass certifies the sign condition, hence (with the written completion lemma) that (C*)^2 is the Liouville completion of the
Stein Lefschetz model V, at all registered states. With GP Prop. 6.2 this gives an abstract Weinstein Lefschetz fibration with the
fibre and vanishing cycles of W whose completion is (C*)^2. It does not by itself identify GPS's stop W^-1(-infinity) with the
stop of that abstract model (the stop identification, written), and it says nothing about HS6 (thimbles versus cocores).

## Procedure
Freeze this file and hs3_far.py, hs3_core.py, states_hs3.py, audit_hs3.py, run_hs3.py with their outputs by SHA-256 (FROZEN.txt)
before running run_hs3.py. The run is resumable per state; interruptions by the time limit are recorded; failures are kept.
