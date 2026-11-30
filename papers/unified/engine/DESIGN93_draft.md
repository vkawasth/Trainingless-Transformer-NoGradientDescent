# STATUS 2026-11-25: NOT REGISTERED -- converted after a theorem audit (paper sec:mcg part 5, "An instructional failure").
# Experiment E vacuous (live set = {positive thimble} for real data); A2 nearly forced by construction; A3 vacuous on 2x3; A4 classical;
# B theorems (prop:subtorus, credal pushforward); C record only; D decided by thm:ncycle facets and prop:anchor (CF = TV with an anchor).
# Calibration kept as illustration (calib/). Experiment A calibration was stopped unfinished (no open question left).
# Study 93 DESIGN — DRAFT, NOT REGISTERED (v5, 2026-11-25: B and C reformulated after calibration; v4, 2026-11-25: Experiment E added; v3 Experiment D; v2, v1 2026-11-24)
# Structural transfer: what an earlier contingency model passes on to a different region (same table size) or to a finer table
# (larger size), decided by three typed operators Restrict / Extend / Prune before any expensive geometry.
# Registered separately from Study 92 so the hypotheses do not mix. Tentative prefix XT (grep 2026-11-24: unused).
# Synthetic data only. Budget target: < 2 CPU-hours. Becomes PREREG93.md after calibration on separate seeds.

## Principle
Transfer structure, not conclusions. Every old structure gets one verdict, each justified by a stated condition, never by a score:
  HONOR      the registered invariance condition holds            -> retain
  RECOMPUTE  same type, different numerical realisation           -> recalculate (e.g. wall locations, the Frechet band)
  PRUNE      a necessary condition fails                          -> discard
  NEW        no counterpart in the old model                      -> study separately
A structural verdict says nothing causal about seeding; the effect itself is a statistical question (O5).

## The base / fibre split (why most of the regional difference is invisible to W)
W uses the margins only (a_ij = exp(-L f_i g_j)). The seeding effect (odds ratios; early vs late seeding) lives in the credal fibre,
i.e. which table in the transportation polytope is the true one. So: margin geometry and the Frechet decision band can transfer
between regions with similar climatology; the effect cannot, and is tested classically (O5).

## Operators
 Signature(T): size r x c and category meanings; which margins are conditioned on; support pattern (structural zeros = a face of the
   polytope); Markov basis (all 2x2 moves for two-way tables: depends on size and support only); smooth/singular (gcd rule); number of
   critical points (normalised volume: 6, 18, 96).
 Restrict(X'): TWO different restrictions, never conflated:
   (a) face restriction: a row/column margin -> 0 (or a structural zero); the small polytope is a face, W restricted to the face is the
       small mirror; geometrically a degeneration limit (critical points split into clusters, the rest escape; cf. Study 79);
   (b) aggregation: merge categories; exact and linear on margins, NOT linear on the mirror coefficients (exp(-L f g) not additive) and
       not collapsible for odds ratios in general (Simpson).
 Extend(X, b): typed: records which margins and supports are preserved and which coordinates are new. Old walls extend to hypersurfaces;
   new walls are those involving the new row/column.
 Prune(X, X'): applies O1-O6 and returns the verdict table.
   O1 ties (exact)            symmetric collisions sit on margin ties                                   HONOR the tie structure
   O2 recurrence              events recurring at a second L / window are structural, the rest artefacts PRUNE non-recurring
   O3 local type              a small loop: sigma^3 (caustic) or pure sigma^2 (collision)                 HONOR the type
   O4 crossing sequence       order of wall crossings, timing-free; same sequence = same trajectory shape HONOR or PRUNE the path model
   O5 odds-ratio homogeneity  Breslow-Day / region x seeding x rain interaction                          HONOR or PRUNE the effect
   O6 old/new wall loops      at an old wall meeting a new wall: commuting loops -> old structure passes
                              unchanged; braid relation -> coupled                                      HONOR or RECOMPUTE locally
 Note (correction to the feedback): the LOCAL braid at an event is fixed by its type (sigma^{+-3}, sigma^{+-2}); a region cannot trace
 "sigma^-1" around a caustic. What is region-specific is the WORD along the path (the sequence of events and half-twists).

## Experiment A (same size, different regimes; 2x3, also 3x4 strands)
 Two synthetic regions sharing a climatology generator, region 2 = region 1 with (i) a time shift of k weeks and (ii) different interior
 odds ratios (early vs late seeding), plus a control pair with a different climatology. Registered predictions:
  XT-A1 Signature identical; Markov basis and table-size facts HONOR.
  XT-A2 O4: shifted pair -> same crossing sequence (timing removed); control pair -> different sequence.
  XT-A3 O2: off-tie collisions of region 1 do not recur in region 2 at matching margins beyond a registered fraction; ties do.
  XT-A4 O5 detects the odds-ratio difference at the registered sample size; the Frechet band (margins only) is RECOMPUTE, the rule HONOR.

## Experiment B (a subtable inside a larger table) — REFORMULATED in v5 after calibration (calib/cayley_cal.py, subdiv_cal.py)
 Calibration findings (recorded): the 2x3 subtable is NOT a face of the 3x4 mirror (its six exponents are affinely independent in the 3x4
 lattice, rank 5, vs rank 2 in the 2x3 mirror); the induced subdivision (heights 0 old / 1 new) has 35 cells of volumes 1, 2, 5, 16 and no
 old cell. v1-v4's cluster prediction is withdrawn. The correct relation is prop:subtorus (paper): W_big o iota = W_small + sum of new
 coefficients on an embedded subtorus.
  XT-B1 (exact) the identity of prop:subtorus at held-out coefficients and points, for the registered subtable shapes (tolerance 1e-12).
  XT-B2 (exact, statistical level) the transportation polytope of the subtable is the face {new cells = 0} of the full one; the Frechet
        band of a subtable quantity from the full table's margins contains the band from the subtable's own margins (LP, 1e-9).
  XT-B3 (exact) aggregation pushes the credal set onto the merged credal set (proportional splitting; LP on held-out margins).

## Experiment C (stacking two regions) — REDUCED in v5 to the statistical level
 Calibration finding (recorded): the stacked 4x3 table is not a Cayley configuration of its blocks (no affine function separates the
 regions: the mirror lattice quotients row indicators). Mixed-volume prediction withdrawn.
  XT-C1 RECORD Frechet bands of the stacked table vs the regional bands, and the decision each supports.

## Experiment D (a ring of sources: lift decoding) — NEW in v3, 2026-11-24/25
 A single contingency table (and a stacked table) is one context: never contextual, CF = 0 (paper: "Lift decoding, and where it applies").
 Contextuality needs several sources reporting different, overlapping variables. Synthetic ring: source A reports (seeding, rain), B
 (rain, runoff), C (runoff, seeding); a fourth source D enters with (seeding, runoff) or leaves.
  XT-D1 (exact) CF of the ring = minimal lift defect with one copy (prop:lift); with D added, one copy per independent cycle
        (prop:liftgraph, cycle rank 2).
  XT-D2 RECORD how CF changes under Extend (a source joins), Restrict (a source leaves) and when a masked source is introduced;
        whether a decision band computed from the glued part (mass 1 - CF) still identifies the decision.

## Experiment E (the thimble reading as a predictor) — NEW in v4, 2026-11-25 (moved from Study 92)
 Question: does a switch of the dominant class of thimbles warn of a decision reversal earlier than the Frechet band does?
 Setting: synthetic 2x3 histories (weekly margins), an honest source and a masked source (a registered masking rule); decision
 quantity q = P(above | seeded) vs theta; the decision maker's action at week k = the point estimate's side of theta.
 Classes: real critical points of W at week k, each giving a cell table p (u_i + v_j); class = side of theta of its q; dominant class =
 class of the real critical point with least Re v (largest support e^{-v/hbar}).
 Warnings for a reversal at week k*: (a) band warning = first week before k* at which the Frechet band for q contains theta;
 (b) thimble warning = first week before k* at which the dominant class differs from the current action.
  XT-E1 (registered prediction, direction fixed at registration after calibration) compare lead times over held-out reversals.
  XT-E2 RECORD false-alarm rates of both warnings (warnings not followed by a reversal within K weeks).
 Pre-registered studies in Part III found braid summaries added nothing; this test may fail and the failure is kept.

## Operad (stated carefully)
 Not claimed. Single-input extensions (face inclusions) compose trivially (a face of a face is a face), so a chain 2x3 -> 3x4 -> 4x5 is a
 category, not an operad. Stacking (Experiment C) is the first genuine multi-input operation; an operad requires its composition to be
 associative up to the registered equivalence and compatible with the mirror (degeneration / Cayley). Coloured by table shape; Restrict
 and Prune are partial inverses, not compositions. Open.

## Certificates used (theorems, paper Sec. 23.11 part 4)
 prop:disjoint (collision pairs orthogonal, any dimension), prop:localbraid (sigma^{2k}, sigma^3; signs forced), prop:homotopy,
 prop:tierecur; Kouchnirenko counts only off Newton-degenerate loci (3x3: 15 of 48 faces permit escapes; 2x3 and 3x4 none).

## Out of scope
 Causal claims; real data; Floer level beyond 2x3; the operad.
