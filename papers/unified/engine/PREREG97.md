# Study 97 — The finite cross-check of the wrapped side: the six candidate objects in a combinatorial microlocal-sheaf model

Registered 2026-11-27, before the registered computation was run. Author: Vinay K Awasthi, Johns Hopkins University (vawasth1@jh.edu).
Proposed in rem:arborealwrapped ("A finite cross-check"). No data of any kind; exact computation only.

## Question
In the GPS microlocal model of the wrapped category for the 2x3 potential (toric dP6), do the six candidate objects
C' = (O_E1(-1), O_E2(-1), O(-H), O(E3-H), O, O(H)) of Studies 69/75 (E1, E2, E3 = D5, D4, D3) have the same directed category
as the thimbles? Study 75 (CI1) computed this category on the coherent side, and Study 76's signed isomorphism Phi identifies it
with the thimble algebra. Here it is computed with no holomorphic disks and no coherent cohomology: only sheaves on a finite
cell complex of T^2.

## Model (core97.py; frozen)
- T^2 = M_R/M with the simplicial complex K_3 (grid 1/3, lines x, y, x + y constant), refining the FLTZ stratification (origin,
  three circles, two open triangles). Constructible sheaves = representations of the face poset.
- Objects: nef O(D) -> p_! C_{relint P_D}[dim P_D]; anti-nef O(-D) -> p_! C_{sigma P_D} (closed), sigma = -1;
  O_E(-1) = cone(O(-H) -> O(E - H)) for the unique nonzero map (computed, checked surjective, cone = kernel[1]).
- Ext: relative bar complex of the incidence algebra; Yoneda product: cup product (sign rule of this convention: WF2).
- Arithmetic exact over GF(32003) and GF(65521); results must agree for both primes (all structure constants are 0, +-1).
- The coherent side is NOT recomputed: the reference is the frozen Study 75 output cat75_aside.json.

## Theorem audit (audit97.py; WF1-WF3 PASS before registration; dev run 1 FAILED on a wrong expected Leibniz sign, kept)
- WF1 the bar complex gives the sheaf Ext on known sheaves (H*(T^2), skyscrapers, H_c of an open triangle) and is refinement-
  invariant (K_3 vs K_4).
- WF2 cup product: Leibniz with this convention's sign, associativity, unit.
- WF3 the dP6 fan has paired rays and covering 2-cones, so its FLTZ skeleton is the full conormal of the circle stratification:
  Sh_Lambda = sheaves constructible for that stratification; the constructibility test is validated.
- Cited, not tested: GPS (wrapped category ~ microsheaves on the skeleton); nonequivariant coherent-constructible correspondence
  (FLTZ, Treumann, Kuwagaki).

## Calibration (pilot97.py, pilot97_output.txt; not dP6)
P2 (O(-2)..O(2), 25 pairs): sigma = +1 gives 8 mismatches, sigma = -1 gives 0 -> sigma = -1 fixed. P1xP1 (7 nef/anti-nef bundles,
49 pairs): 0 mismatches for both signs (centrally symmetric). F1 with the torsion object O_E(-1) (6 objects, 36 pairs, every
degree): 0 mismatches. So the object formulas and the cone construction are calibrated before dP6 is touched.

## Pinning check
If the cited theorems hold and the formulas are right, R1-R5 are FORCED. After the calibration they are very likely to pass.
This study is a verification of a chain (thimbles = C' by Studies 75-76; C' -> sheaves by the correspondence; sheaves = wrapped by
GPS) by an independent finite computation, not a test of an uncertain hypothesis. What could fail: the formulas on dP6 (non-nef
torsion via cones, two exceptional curves at once), the implementation, or the identification of the six objects.
R1 is a calibration check.

## Registered checks (single run; thresholds fixed)
- R1 (calibration) all six objects constructible for the FLTZ stratification; the two primes agree on everything.
- R2 the graded Ext table (36 ordered pairs, every degree) equals Study 75 CI1 (cat75_aside.json "ext").
- R3 exceptional (End = k, no backward Ext) and, with the shifts [-1] on F1, F2, every directed Hom in degree 0.
- R4 composition ranks on all 16 triples with nonzero Homs equal Study 75 CI1 ("ranks"), which under Study 76's Phi are the
  thimble algebra's.
- R5 the quiver (irreducible morphisms per pair) equals Study 75 ("arrows").

## What a pass does and does not show
A pass shows that the wrapped side, computed finitely, carries the six candidate objects with the same directed category as the
thimbles, at the level of Hom dimensions, degrees, composition ranks and quiver (the level of Study 75; with formality, the level
that determines the derived category). It does not identify the thimbles geometrically with these objects inside the wrapped
category (that needs the stop-removal embedding under (H_sigma)), and it is not an explicit algebra isomorphism like Study 76's Phi.

## Procedure
Freeze this file, core97.py, audit97.py, pilot97.py, run97.py and their outputs with SHA-256 (FROZEN.txt) before running run97.py
once. Amendments are recorded before any rerun; failures are kept.
