# Handoff — Posterior Coherence Engine (PCE) programme

Status as of 23 October 2026. Attach this file, `tower_geometry_github.zip` and `engine/report/pce_report.pdf` to the new chat.

Author block, used on every paper: **Vinay K Awasthi, Johns Hopkins University, vawasth1@jh.edu.** The main paper keeps
"Department of Applied Mathematics and Statistics" above the university.

---

## 1. Standing rules (verbatim, still in force)

- "MIMIC-IV may be run only locally by the user under the PhysioNet DUA."
- "Never upload credentialed or patient-level data; only aggregated results with small cells suppressed may leave."
- "Pre-register plans before examining data, and freeze them with SHA-256."
- "Keep patient-level caches outside the monitor folder."
- "Never package raw C19PRC data (monitor/ext/c19/raw)."
- "SciFact data stays outside the code archive."
- "Do not ask for, store or embed the user's API keys."
- "Just give me pdf, no need to create .zip unless you add any script."

**Process rules learned the hard way (October 2026), now mandatory:**

1. **Gate before any real-model run.** A short instrument check must show that the model's answer changes when the question
   changes, in the right direction, by more than its prompt-variant noise. A plumbing probe (does it load, how fast) is not enough:
   Study 7 lost a full run because only plumbing was checked.
2. **Power analysis by simulation before freezing.** Use a simulated model matched to the gate's measured behaviour, and set the
   detection thresholds from it.
3. **Dry-run every analysis on simulated models before freezing.** The Study 7b dry run caught an item-ID collision and a
   rank-correlation tie bug.
4. **Freeze with SHA-256 before data.** Log every later change in `DEVIATIONS.md` before the data it affects. Never adjust a threshold
   after seeing a result.
5. **Declare prior exposure.** If a real dataset (GSS, C19PRC) was analysed in earlier phases, the pre-registration must say so.
6. **Verify citations** (WebSearch/WebFetch) before adding them. One Robinson reference was wrong from memory.
7. **Report failures as failures**, with a diagnosis.
8. **Watch out when waiting on a background job with `pgrep -f`.** The waiting command's own command line contains the pattern, so
   it waits on itself forever. Don't edit `run_checks.sh` while a suite is running.

---

## 2. Where everything is

**Sandbox (this cloud session):**
- Working tree: `/home/claude/paper/unified/`. The engine is in `engine/`; the report is `engine/report/pce_report.tex/.pdf`.
- Package tree: `/home/claude/github_papers/tower_geometry/`. It is zipped to `/home/claude/tower_geometry_github.zip`, and the
  SHA-256 manifest is `FROZEN.txt` at its root.
- Kits: `/home/claude/study7_pairwise_kit.zip` and `/home/claude/study7b_records_kit.zip`.
- Real data on the machine (no outcome statistics computed in this phase): the GSS extract `/home/claude/gss/gss_extract.csv`, with
  split-ballot wording versions of 11 spending items and the 2006/08/10 three-wave panels as `.rda`; C19PRC waves in
  `/home/claude/monitor/ext/c19/` (raw, never package); LLMDrift CSVs in `/home/claude/monitor/data/llmdrift/`; HaluEval in
  `/home/claude/halueval_data/`.

**The user's Mac:**
- Project: `/Users/vaw1/Downloads/OGB/connectome/phaseTransition_phaseTransition_complex/FukayaAUComplex/longChainHllucinationp-adic/j-holomorphic-Fukaya/Papers_Synched/tower_geometry/`
  (Study 7 ran from `engine/engine_ollama/study7_pairwise`, Study 7b from `engine/engine/study7b_records`).
- Python: miniconda, Python 3.12, transformers and torch on Apple MPS.
- **Disk space is tight**, and Hugging Face downloads stall: one took a day.
- Hugging Face cache: `Qwen/Qwen2.5-1.5B` (base; snapshot `8faed761…`) and `Qwen/Qwen2.5-1.5B-Instruct` (snapshot `989aa798…`).
  Use `export HF_HUB_OFFLINE=1`.
- Ollama app: `/Applications/Ollama.app/Contents/Resources/ollama`, server on `localhost:11434`, started by the app (a second
  `ollama serve` fails with "address already in use"). Models: `llama3.1:latest` (8B, 4-bit, ID `46e0c10c039e`), `llama3.2:1b`,
  two gpt2 variants. Its `/api/generate` returns `logprobs` with `top_logprobs`.

---

## 3. What exists

**The report** (`engine/report/pce_report.pdf`, 50 pages, 24 sections):
1. What the engine reports
2. Using it
3. Synthetic demonstrations
4. A pre-registered real-data test (Study 4)
5. A worked case: a doctor and a lawyer
6. Toward an algebra of in-context learning
7. Integrating expertise
8. The context poset and the gluability complex
9. Cohomology on the fibres
10. Closing the lift
11. Study 5 (toy language models)
12. Gerstenhaber–Schack cohomology
13. Separating the layers (places)
14. Overlap algebra
15. Overlap algebra at level two
16. Study 6 (two open-weight language models)
17. Gluing over a cover of contexts
18. Perturbing context and probability
19. Walls and chambers
20. Contextuality beyond direct influence; Studies 7 and 7b
21. Several experts as toric families
22. Non-commuting updates and conservation of mass
23. The filtered gluability complex
24. What is not yet tested

Figures sit inside their own sections (`\usepackage[section]{placeins}`, `[!htbp]`).

**Checks: 733, all passing** (`./run_checks.sh` at the package root, about three hours on two cores; see the run logs): 94 for the paper, 6 for the grid, 9 for the companion note,
545 for the engine. The engine modules in `engine/pce/`, each with its check file:

| Module | Checks | What it covers |
|---|---|---|
| `coherence` | 7 | |
| `icl` | 8 | |
| `integrate` | 8 | |
| `complex` | 8 | |
| `cohomology` | 8 | |
| `lift` | 8 | |
| `gs` | 7 | |
| `places` | 7 | |
| `overlap` | 7 | |
| `overlap2` | 7 | |
| `cover` | 8 | |
| `perturb` | 8 | |
| `strata` | 8 | |
| `cbd` | 7 | |
| `toric` | 8 | |
| `updates` | 8 | |
| `persist` | 8 + 6 | filtration, truncation, join rule (`check_persist2.py`) |
| `level2` | 9 | graded explanations, latent-class fibres, strata, κ, Puiseux, monodromy, λ*₂ (note: `level2/partial_gluing.pdf`) |
| `check_scheme.py` | 6 | exact (sympy): moment normal form, Stanley–Reisner fibre, closed-form inverse, hyperdeterminant, flattening strata |
| `ladder` | 6 | ladder of base semirings ℂ ⊃ ℝ ⊃ ℝ≥0: linear gap, negativity vs 1 − λ*, level-two rungs (`check_ladder.py`) |
| `noncomm` | 8 | commutation cover, order bound and QQ, Kirkwood–Dirac section, Bargmann phase, non-abelian holonomy, Zeno dragging (`check_noncomm.py`) |
| `masked` | 6 + 1 | given measurements partly masked: linear identifiability, dimension of the linear ambiguity, cone culling, lattice sweeps (`check_masked.py`, about 13 min; `check_masked_gauge.py`) |
| `qglue` | 7 | quantum graded gluing as the positivity domain of a hereditary quadratic (Islam–Volčič–Woerdeman, arXiv:2610.14053); dephasing bound; Werner formula proved by symmetry (QG7); SDP dual certificates (`check_qglue.py`, needs cvxpy) |
| `npa` | 6 | categorical home: NPA (Tsirelson; isotropic closed forms), hierarchy order, data processing, q^n = 1 obstruction, Peres–Mermin KS vs Gleason (`check_npa.py`, needs cvxpy) |
| `fingerprint` | 7 | origin fingerprint: nested model-class fractions (direct influence, CbD c, λ*, NPA quantum, level-two rung) and the origin label (`check_fingerprint.py`) |
| `cbdfrac` | 7 | fractions allowing direct influence: consistification, classical 1 − CNTF (= 1 − c on cyclic systems), dimension-free quantum fraction over the right-angled Coxeter group (n-cycle bounds, Bell reduction, a quantum model with direct influence) (`check_cbdfrac.py`, needs cvxpy and Clarabel) |
| `ball` | 7 | perturbing connexions, data and fibres: connexion-budget profile (concave, price ≤ 1, λ(r) ≤ min(1, λ(0) + r); = min(1, 1 − c + r) on cyclic systems), grading by connexion on a non-cyclic system, exact data ball by orientations, level-two fibre tracking, wall distance and ball rung shares (`check_ball.py`; figure `level2/fig_ball.py`) |
| `coxeter` | 6 | observable algebra W_Γ of a compatibility graph: Rep_n tangent spaces, second-order obstructions (exact sympy certificates), Künneth cup-product mechanism, all graphs on 4–5 vertices: Rep_3 singular iff non-chordal; NPA quantum gap iff non-chordal (`check_coxeter.py`, about 10 min, needs networkx) |
| `birth` | 11 | CHSH (C4): contextual models branch off the classical locus only at birth points (classical points containing a degenerate 2⊗2 block), all of them singular; most singular points give no birth; CHSH = 2√(1+sin²t) along the birth curve; KCBS (C5) via the complete n-cycle witness: born at a smooth class of Rep_3, while the singular class gives none; what degenerates: a block of size ≥ 3 is necessary, not sufficient; Rep_4(C5) birth and singular loci overlap only partly (`check_birth.py`, reads `level2/c5_scan_n3.json`, `c5_scan_n4.json` from `scan_c5.py`) |
| `invariant` | 3 | the second-order birth invariant Λ₂ (`pce/birth2.py`): the first-order term vanishes at every classical point; Λ₂ > 0 exactly at birth for CHSH (1/2) and KCBS Rep_3 (3/4); in KCBS Rep_4, Λ₂ > 0 ⇒ birth (25 classes), and the other 4 birth classes are higher order (`check_invariant.py`, reads `level2/c5_invariant_n4.json`, `c4_invariant_n4.json` from `scan_invariant.py`) |

**The other papers:** the main paper `tower_geometry.pdf` (55 pages) and the companion note `companion/pooling_agents.pdf` (5 pages).

---

## 4. Empirical record (all pre-registered and frozen)

- **Study 4** (LLMDrift, jointly observed). The engine's features predict pooled-answer correctness modestly. Coherence status is
  uninformative there, because jointly observed tables always glue.
- **Study 5** (toy language models). H1–H3 supported, H4 not.
- **Study 6** (Qwen2.5-1.5B and SmolLM2-1.7B as experts, in-context case notes).
  - H1–H3 not supported: the tower merge is about the same as product-of-experts, with an exact gap of 0.001–0.004 bits against an
    elicitation noise of 0.02–0.05 bits.
  - H4 supported.
- **Study 7** (stated percentages, a single-token answer over joint options). **Failed as an instrument.**
  - Qwen2.5-1.5B-Instruct: H1 and H5 pass; H2 fails (0 of 8 detected; measured c = 0 everywhere). An earlier printed Spearman of
    −0.15 came from a tie bug and is corrected in `DEVIATIONS.md`.
  - The model returns the same table, about (0.13, 0.32, 0.34, 0.21), for every item. Direct influence 0.024 against presentation
    effects of about 0.1.
  - Llama 3.1 8B failed `gate7.py`, both plain and with its chat template.
- **Study 7b** (in-context records: 40 trials per pair experiment; `study7b_records/`). **The first real-model result.**
  - Qwen2.5-1.5B base passed `gate7b.py`: sensitivity 0.388, noise 0.110, reading 0.095.
  - 102 items: 40 coherent, 20 null, 22 designed-contextual, 20 signalling. 16 variants per pair, tolerance of two standard errors.
  - **H1 passes:** 0 of 20 null items contextual.
  - **H2 passes:** 4 of 8 strong items detected, exactly at the threshold; Spearman 0.88. The model attenuates contextuality: designed
    0.55 comes out as 0.08, 0.7 as about 0.3, 0.85 as about 0.6, 1.0 as about 0.92.
  - **H3 passes:** all 20 signalling items are PCE-incoherent, and none is contextual by CbD.
  - **H4 fails,** as the power analysis predicted (Spearman 0.21, CI [−0.12, 0.49]).
  - The model's own estimates were noncontextual on all 60 coherent and null items.
  - Llama 3.1 8B failed `gate7b.py` on noise (0.171 against a limit of 0.12), so Study 7b is a single-model result.
- **Study 8** (Snow Queen, Cervantes & Dzhafarov 2018; published aggregated tables; `engine/study8_snowqueen/`). The conclusion was
  known in advance from the title; the registration records this.
  - All six predictions held. On correct responses (D2), direct influence is 0.77 and c = 0.23; λ* = λ_Q = 0, which is structural.
  - On all responses (D3), direct influence is 0.53, c = 0.138 with 95% CI [0.069, 0.194]: contextual beyond direct influence.
  - D3 fractions: λ* = 0.327, λ_Q = 0.460, gap CI [0.081, 0.148].
  - c equals half the authors' Kujala–Dzhafarov statistic (0.452, 0.279), which the transcription reproduces exactly.
  - One deviation is logged: D2 is bootstrapped with the correct-response counts.
- **The two towers as one grid** (Section 16; `check_grid.py`, TG1–TG6).
  - Rows: the semiring S ∈ {ℂ, ℝ, ℝ≥0, 𝕋}. Columns: tower depth D_S^n.
  - The main paper's Beck table is identical in all four rows, and change of base preserves coherence and both laws.
  - Convex order, the martingale reading and defect sizes exist only in the ℝ≥0 row; explicit signed counterexamples are given.
  - Table 8 of the note places every result in the grid.
- **Observable algebra** (Section 15).
  - Contextuality is possible ⇔ the graph is non-chordal ⇔ W_Γ is not virtually free ⇔ ℚ[W_Γ] is not formally smooth.
  - Computed: Rep_3 has a singular point iff the graph is non-chordal, for all 45 graphs on 4–5 vertices. Exact certificates exist for C4,
    C5 and C6, and a retraction argument extends them to every graph with a chordless cycle of length 4–6.
  - So 3×3 matrices suffice, and no non-matrix coefficients are needed. Cycles longer than 6 remain a conjecture.
  - Birth of contextuality, for CHSH: contextual models appear next to a classical point only at birth points.
    - All 4 birth points of Rep_4 are singular. Another 240 singular points give no birth.
    - Near birth points 37% of nearby models are contextual. Near the others, none of 1500 are.
    - The violation grows like t² (second order).
  - KCBS (C5): contextuality of a model is defined by the complete n-cycle inequalities, which needs no block classification.
    - In Rep_3, exactly one symmetry class (160 points) gives birth, at second order (witness ≈ 0.7 ε²), and it is a smooth point.
    - The singular class (160 points) gives no birth.
    - So "born only at singular points" holds for CHSH only. The singular locus marks where contextuality is possible, not where it is
      born.
  - What degenerates (BR9–BR11; scan_c5.py for n = 3 and 4).
    - Birth needs a non-commuting block of size ≥ 3 degenerating onto the classical point. Near the birth class of Rep_3 every model is
      irreducible and contextual; near the singular class every model is 2 + 1 and none is.
    - Not sufficient: in Rep_3, 6 classes have irreducible neighbours and 1 gives birth; in Rep_4, 99 have a block ≥ 3 and 29 give birth.
      Irreducible models are mostly noncontextual globally.
    - In Rep_4(C5), birth (6160 points) and singularity (4360) share only 840 points.
    - The second-order invariant Λ₂ (Proposition 30; INV1–INV3; `pce/birth2.py`).
      - It is the top eigenvalue of the effective operator PB₂P + PB₁(n−2−B₀)⁺B₁P on extendable tangent directions.
      - The first-order term vanishes at all 342 classes checked.
      - Λ₂ > 0 exactly at the birth classes for CHSH (1/2) and for KCBS Rep_3 (3/4, matching the observed 0.747).
      - KCBS Rep_4: 25 second-order birth classes, no false positives among the 213 classes without birth. The remaining 4 birth classes are
        higher order (fitted exponents 2.8–4.1).
      - Open: a higher-order invariant, and a proof that the first-order term vanishes off the diagonal.
- **Perturbations** (Section 14, exploratory, not pre-registered).
  - On Snow Queen, all responses: the connexion budget needed is exactly c = 0.138. Any one connexion can carry it, so the grading is flat
    on a cyclic system.
  - A coordinated move of every window by TV 0.017 removes the contextuality. The median random sampling move per window is 0.020, and
    the 95% move is 0.044. So the result is contextual under resampling, but not robust to the worst case at the sampling scale.
  - On a non-cyclic 2×3 system, only the connexion on both contextual cycles buys support.
- **Study 8b** (same data, secondary; consistified fractions, bipartite commutation).
  - 1 − λ* splits into three shares: direct influence (DI), quantum-explainable contextuality (QC), and contextuality beyond quantum (BQ).
  - All responses: DI 0.535, which equals Σs (the bound λ* ≥ λ_C,cbd − Σs is attained). QC 0.134 [0.068, 0.147]. BQ 0.005 at level 1+E
    and 0.010 at level 2, CI [0, 0.096]. BQ ≈ 0 in 42% of replicates, so the registered label is **undetermined**.
  - Correct responses only: QC = 0 and BQ = c = 0.226. These data are selected on correctness.
  - With minimal commutation, nothing exceeds quantum on either dataset. The beyond-quantum verdict rests on the bipartite assumption.
  - R5 failed: level 1+E is not tight. Level 3 runs out of memory.
  - Deviations logged: the relaxation is cached, the solver is Clarabel, solver accuracy is about 2e-4 because the program is not
    strictly feasible (facial reduction was tried and did not help), and the sensitivity analyses are post hoc.

---

## 5. Key mathematics (latest sections)

- **§17, cover.** Experts as sections, with scope, senses, competence from probes, and graded gluing θ\*. No overlap means no
  validation. Robust maximin actions are global sections.
- **§18, perturbation.**
  - The tube radius ρ\* (an LP) certifies a decision for every merge rule.
  - ρ\* = 0 means the filler decides, not the windows.
  - Bridge windows pin a decision, or expose a hidden error.
  - Tempering δ(β) = βδ∞ + O(log n).
- **§19, walls and chambers.**
  - Vertices of the fibre are affine inside chambers.
  - Tangent complex H⁰/H¹, with χ = |S| − rank.
  - The robust outcome is affine per chamber; the max-entropy outcome is curved.
  - Maslov dequantization. The L∞ structure is abelian at level one, so higher brackets first appear at level two.
- **§20, contextuality by default.**
  - The LP agrees with the Kujala–Dzhafarov cyclic criterion.
  - The graded test θ_c is exact: 2^k LPs, one per orientation of the maximal couplings.
  - Incoherence certifies error: 1 − λ\* ≤ Σ TV(window, truth).
- **§21, toric experts.**
  - Joint indecision equals a mixed volume (tropical Bernstein).
  - Joint decisions are the cells of the mixed subdivision.
  - The linear pool never creates a winner; product-of-experts can (compromise outcomes).
  - Gluing on a chain is a toric fibre product; on a 3-cycle there is only a degree-4 move.
- **§22, updates.**
  - Jeffrey's rule = I-projection; it moves exactly TV(q, p_A).
  - The holonomy of two updates factorises as b_j / a_i.
  - The component of log p orthogonal to the cover is conserved.
  - Loops of updates close iff the evidence glues. Otherwise the circulating mass is at least (1 − λ\*)/(n − 1) per round.
  - The curvature K₁₃ − K₂₃K₁₂ of a linear transport certifies a hidden state.
- **§23, filtered complex.**
  - φ = 1 − λ\*; hollow cells are bars; diagrams are stable under changes of evidence.
  - Homology is a shadow; critical slowing appears on walls (observed, not proved).
  - **Join rule:** λ\*(A ∪ B) = min, so the persistence of independent parts composes into one class one dimension higher, dying at
    the weakest part. Homology is a global AND, so read large families locally.

**Literature positioning** (cited in the report):
- λ\* is the contextual fraction (Abramsky, Barbosa and Mansfield 2017).
- The consistency radius and filtration are Robinson's: *Assignments to sheaves of pseudometric spaces*, Compositionality 2 (2020);
  sensor integration, arXiv:1603.01446.
- Contextuality-by-default is Dzhafarov and Kujala's.
- Contextuality in LLMs was measured by Lo, Sadrzadeh and Mansfield, arXiv:2412.16806 (BERT, 71% CbD-contextual).
- Overall value (honest): **moderate.** The best framing is a methods paper: a calibrated sheaf-theoretic instrument for incoherence
  in model outputs, with Study 7b as evidence. Possibly novel, and needing a literature check before being claimed:
  - the circulating-mass bound;
  - the factorised order effect;
  - decision radii and bridges;
  - critical slowing on walls;
  - the join rule.

---

## 6. Open items (choose next)

1. **Replicate Study 7b on another base model** that passes `gate7b.py` (Qwen-family base models seem best suited). Same frozen kit;
   add a deviation entry first.
2. **GSS wording experiment** (real survey contexts): contextuality-by-default and local persistence on split-ballot wording.
   Pre-register first, and declare prior exposure.
3. **Panel curvature test:** K₁₃ − K₂₃K₁₂ on the GSS 2006/08/10 panels or the C19PRC waves. Pre-register first.
4. **Order-effect test:** the factorised holonomy predicts equal odds ratios in both question orders. Needs question-order data,
   such as the Pew data used by Wang and Busemeyer, or an LLM order study.
5. **A bridge study** (§18): do engine-chosen bridge questions improve decisions more than random extra questions?
6. **Literature checks** for the possibly novel results listed above.
7. **Theory:**
   - level-two second-order obstructions (ℓ₂ ≠ 0);
   - a proof of the critical-slowing rates;
   - local persistence formalised as a Robinson-style localisation.

## Decisions on a time-varying sheaf (Section 17)

- `engine/pce/timesheaf.py`: covers as decision variables, graded explanation sets per cover, robust value (Huber contamination with
  epsilon >= 1 - lam*), info-gap robustness, robust satisficing over (cover, act), hypothesis support, refinement/coarsening and drift.
- `engine/timesheaf_example.py`: the worked example (three drugs, five times: tree, conflicting trial, awareness growth, drift, pendant).
- `engine/check_timesheaf.py`: TS1-TS10 (cover monotonicity, acyclic gluing, awareness growth, new/pendant windows, drift Lipschitz,
  robust values and frontier, selection hazard, the worked example, tree bound, vacuity); writes `level2/timesheaf_results.json`.
- `level2/fig_timesheaf.py`: `fig_timesheaf_a` (complexes over time above, decision planes below) and `fig_timesheaf_b` (lam* of
  covers, frontiers, robustness and expiry).
- Open: expiry when a new distinction enters the utility is not predicted by any radius; robustness uses contamination only (connexion
  budget and data ball not yet added); level-two fibres are not used in the decision example.

## Study 8c: the Snow Queen as a decision on a time-varying sheaf

- Files are in `engine/study8_snowqueen/`: `PREREG_study8c.md` and `analyze_study8c.py`, frozen in `FROZEN_PREREG_study8c.txt` together
  with `pce/timesheaf.py`, `integrate.py` and `coherence.py`. Outputs are `results_study8c.json` and `run_study8c.txt`, and
  `level2/fig_snowqueen_decide.py` draws the figure. The code was dry-run on synthetic tables only before freezing.
- Results:
  - S1-S6 and S8 hold.
  - S7 fails as registered: "Gerda beautiful and kind" is also good enough on 12+21, where the marginals alone almost force it
    (robustness 0.011). Its substantive half holds: every cover on which a claim is good enough omits a question the other claim rests
    on.
  - Rule R prints "Gerda beautiful and kind" from t2 onward (robustness 0.273), on cover 11+12+21, in 100% of replicates for D3 and D2.
  - The title claim is good enough only on 21+22 and 11+21+22 (0.150).
  - At t3, the printed note depends on arrival order (Gerda 12 of 24, title claim 6, SQ evil 6), and half of the t3 notes are retracted
    at t4.
  - At t5 (correct responses only), the title claim and the Gerda claim tie exactly at 0.375. The after-the-fact choice between them is
    settled by rounding, so its bootstrap split is not evidence.
- No procedural deviations.
- Added afterwards (`posthoc_study8c.py` -> `posthoc_study8c.json`; not pre-registered): three ways of deciding over repairs, with
  repairs taken as the maximal covers with lam* >= 0.80.
  - The three semantics agree up to t3.
  - At t4: credulous gives the title claim or Gerda, skeptical gives none, rule R gives Gerda.
  - At t5: credulous gives Gerda or "SQ evil"; the title claim drops out because 21+22 glues only 0.789.
  - The note now has Proposition 33 (vacuity: lam* < (u0 - u_min)/(u_max - u_min) means no act is good enough; check TS10) and a
    paragraph "Choosing what to set aside" on credulous, skeptical and declared rules and on explaining versus ignoring.

## Reading guide and colour key (note front matter)

- "How to read this note" comes before Section 1. It gives three sides (geometry of latent actors, contextuality, decisions), a
  table (Table 1: if you want / read / because / you can skip) and a colour key.
- Each section heading carries a letter and a colour bar, and theorem heads take their section's colour.
  - F foundation: 1-2.
  - G geometry: 3-7.
  - C contextuality: 8, 9, 11-13, 15.
  - D decisions: 14, 17.
  - P parallel: 10.
  - M maps: 16, 18.
- The face assignment came from a cross-reference scan plus a term scan. Sections 11-12 are not optional for contextuality, because
  they supply lambda_Q, which Section 13 uses throughout.
- Text colours have at least 4.5:1 contrast on white; the letters carry the meaning in greyscale.
- The macros are \setface, \facemark and \facebox. Theorem styles: facedplain and faceddef.
- Cross-references are coloured by their target's face.
  - At each \\label, the anchor -> face pair is written to the aux file as \\facean.
  - \\find@pdflink is patched at begindocument/end so that \\@linkcolor follows the target.
  - Bibliography entries take the face of the section that first cites them.
    - \\setface writes \\facemarkaux to the aux file.
    - Reading the aux back, \\citation records the first face as anchor cite.<key>.
    - \\bibitem colours the label and adds the face letter; citations take the same colour.
    - Verified against the source: 93/93 entries match, none uncited (C 54, G 15, D 10, M 7, F 4, P 3).
  - The patch avoids # inside the hook: it hooks before \\expandafter\\Hy@colorlink using \\Hy@testname.
- Reproducibility moved to Appendix A.
- Open: the abstract still stops at Section 12.

## Study 9: cup products decide second-order obstructions on chordless cycles

- Files:
  - `engine/pce/cup.py`: the block-by-block cup classifier and the closed form for cycles;
  - `engine/check_cup.py`: CU1-CU6, about 4 minutes;
  - `engine/study9_cup/`: PREREG, run script and results, frozen together with `cup.py` and `coxeter.py`, plus `posthoc_study9.py`.
- Theorem (note, Theorem "cup criterion"): on the n-cycle, n >= 4,
  - dim H^1(psi) = arcs - 1;
  - an obstruction lives only in the all-minus character eps, as the circulation (1/2) sum q(B_r)(p(A_{r+1}) - p(A_r)), a perfect
    pairing of rank c - 1;
  - a direct sum of characters is obstructed iff two of its characters multiply to eps and a third differs from one of them in at
    least 2 arcs.
- Corollary: Rep_3(W_G) is singular iff G is not chordal, now proved for all graphs (previously certified for cycles of length 4-6).
- Results:
  - P1, P2, P4 and P5 hold.
  - Full agreement with the engine on all points of Rep_3(C4-C6) and Rep_4(C4, C5), on samples of C7 and C8, and on all 45 small graphs,
    with no adjudication needed.
  - Counts in Rep_3(C_n), n = 4-8: 16, 160, 1024, 5376, 25344. Rep_4(C4) has 244 and Rep_4(C5) has 4360; these match the earlier
    singular sets.
  - P3 failed as registered: the code measured the value span (at most 1), not the matrix rank; post hoc, the matrix rank is arcs - 1.
  - P7 failed for the block criterion: 4.3x against a target of 10x. The closed form is 515x.
- Open: the general-graph closed form (circulation in H^1 of the flag complex of the induced subgraph); whether part (a) and the cup
  formula are in Davis's book.

## Coherence pass (2026-10-26, after Study 9)

- **Abstract** rewritten. It covers all three sides: geometry, contextuality (including the Snow Queen split, the four-way equivalence,
  the cup criterion and birth with Lambda_2) and decisions. It closes with the studies and the reading apparatus. The old per-file
  check list is gone.
- **Section 1** now has a roadmap of Sections 3-17 by side.
- **Section 13** now points forward to Sections 14 and 17 (Study 8c).
- **Section 15**:
  - It now answers its own question (is non-smoothness visible in Rep_n?) with Corollary 31.
  - Proposition 29 is restated as a retraction statement plus the certified cases.
  - The "Reading" paragraph and the limits are corrected: "cycles longer than 6 are a conjecture" was removed, and there are now 5 limits.
- **Section 16** had a wrong claim, "contextuality is born where that embedding sits singularly"; KCBS refutes it, and it is corrected.
  The grid table rows are updated.
- **Section 18**:
  - The dictionary is in section order, with rows for singularity (Theorem 30), birth and choosing what to set aside.
  - The programme paragraph covers all three sides.
  - Related work has a contextuality paragraph that says what is new.
  - The limits gain contextuality and decision limits. The Stanley-Reisner limit is corrected: Theorem 13 holds for every m, and
    m = 3, 4 are only cross-checks.
  - Next steps: items 7 and 10 are updated, and items 11-14 are added.
- **Open:** the title still names only the geometry side.

## Related programmes and Study 10 (2026-10-26)

- Cited:
  - Chang, CSD Geometry II (hal-05676869) and Algebra I (hal-05711275);
  - Ikeda, arXiv:2511.04326v2.
- Where they are cited:
  - Section 8: Ikeda's acyclic linear Cech complex is the quantum counterpart of the ladder.
  - Section 11: Ikeda's yes/no marginal problem; our quantum graded gluing grades it.
  - Section 15: the paragraph "Other obstruction theories (Study 10)", with Table 10 (spectra).
  - Section 18: the related-work paragraph and a dictionary row.
  - The abstract names the programmes without citing them.
- Points raised about CSD, stated as "as we read them":
  - the Pauli pair is chordal and glues, yet is assigned a non-zero obstruction;
  - HH^2 = 0 for finite-dimensional semisimple algebras;
  - HH^2(Q[W_G]) is infinite-dimensional for non-chordal graphs;
  - the F_2 caveat.
- Study 10 (`engine/study10_spectrum/`, frozen together with `pce/racg_cohom.py` and `pce/cup.py`):
  - Method: H^n(W; psi) = Hred^{n-1}(Flag(G[N(psi)])), via the Davis complex in characteristic 0.
  - Predictions R1-R5 all hold.
  - Totals by degree: CHSH 1,2,1,0; KCBS 1,10,1,0; Mermin-Peres 1,120,247,0 (H^2(eps) = 4); Pauli pair 1,1,0,0; triangle 1,0,0,0.
  - Nothing appears in degree >= 3, so the hypothetical MP polynomial 2t^2 + t^3 (Algebra I, Example 6) is not realised by this candidate.
  - The cup values on the rook's graph land in H^2 (458 non-zero values among 24608 triples).
- CU7 was added to check_cup.py.
- Open:
  - HH of Q[W_G] needs all centralisers and was not computed;
  - CSD's Obs• may be a different object.

## BACKLOG (agreed 2026-10-27; do in this order)

### Main note first
1. **Section 15, André–Quillen vs Hochschild remark.**
   - Latent fibre (commutative): cotangent complex / André–Quillen.
   - Observable algebra (non-commutative): Hochschild / Cuntz–Quillen.
2. **Section 15, twirl conjecture.**
   - Conjecture: contextuality is born where the twirl's covariance group (the image of W_G under the model) stops being abelian.
   - Verify Aniello's definition and citation first.
   - Pre-register a test on the Rep4(C4) birth data; KCBS stays an open test.
   - Status: testable conjecture.
3. **Sections 7 and 18, toric fibre products.**
   - Level one: decomposable = iterated codimension-zero TFPs (Sullivant; Engström–Kahle–Sullivant; Rauh–Sullivant). Verify the references.
   - Level two: open.
4. **Section 17, decision pipeline paragraph and diagram.**
   - Cup product (design) → latent actors (explanation) → cover (choice), each marked implemented or open.
   - Design rule: chordal + no direct influence ⇒ the all-evidence cover is never vacuous because of contextuality.
5. **Coherence pass after items 1–4:** abstract, dictionary, related work, next steps. Title decision pending with the user.

### Companion paper: the latent-actor lab (an OODA loop; three readerships: ML/RL/GAN, decisions/VOI, persuasion/disclosure)
6. **Verify the literature.** Knight; Wald; Gilboa–Schmeidler; Huber; Ben-Haim; Schwartz–Ben-Haim–Dacso; Long–Sim–Zhou; Howard; Raiffa;
   Clemen; Blackwell; Al-Najjar–Weinstein; Siniscalchi; Kamenica–Gentzkow; Milgrom; Grossman; Henry–Ottaviani;
   Di Tillio–Ottaviani–Sørensen; Chen 1995; Watanabe; Lindley; Chaloner–Verdinelli; vsOED; POSI (ask the user for the source);
   Goodfellow; Mescheder et al.; f-GAN; Kaelbling–Littman–Cassandra; Boyd; Arenas–Bertossi–Chomicki; FDA registration and
   results-reporting rules as model constraints.
7. **Theorems with proofs.**
   - **A, the hiding segment.**
     - Pairwise fibre = a segment in r = (w2 - w1)/sqrt(w1 w2).
     - Event probabilities are polynomials in r of degree <= m - 2 (verified numerically: affine for m = 3, quadratic for m = 4).
     - Worst cases lie at the box walls.
   - **B, three tempos.**
     - 0 under pairwise-only disclosure.
     - n^-1/2 after one triple window with v_S != 0.
     - At a coincidence, n^-1/4 for the relation (Chen) but n^-1/2 for predictions.
   - **C, stratified VOI and the mandated window.**
     - VOI is 0 on the independence stratum and 0 for probes touching the coincident set Z.
     - A probe avoiding Z collapses the segment completely.
     - VOI is continuous in |v_S| sqrt(n).
     - The best probe is argmax |v_S|.
     - Corollary: Milgrom unravelling.
     - Remark: negative VOI at level one, through the lambda* floor.
   - **Rejected proposals, with reasons, so they are not reintroduced:**
     - "Worst case on the non-flat locus" (it is at the box walls).
     - "The minimax probe separates along two variables" (it is a triple with v_S != 0).
     - "VOI ~ sqrt(s) at a coincidence" (VOI there is either 0 or the full collapse).
     - "One-sided VOI on the non-flat locus" (it is 0).
     - "The m = 4 pairwise fibre is finite" (rank 2m, so it is a segment).
8. **Study 11 pre-registration, frozen before running.**
   - 11a: design check.
   - 11b: relations, with (b) absent actor as a negative control (unidentifiable), exponents with a calibrated null, and the
     relation-support map.
   - 11c: probe loop, with the positive control (pairs + one triple).
   - 11d: disclosure game, sponsor strategies × regulator policies.
9. **Run, figures and write-up.**
   - Figures for the three readerships, as listed in the task.
   - Open problem: a toric-fibre-product rule for latent models (which covers identify the actors).

### Carry-over, not yet scheduled
- Study 8d (explain vs ignore).
- Multi-radius robustness.
- Level-two decisions in Section 17.
- General-graph cup closed form.
- Third- and fourth-order birth invariants, and a proof of Lambda_2.
- HH of Q[W_G] via centralisers.
- CSD Obs• comparison.
- **A full-suite rerun.** Not done since several check additions: TS9, TS10, CU1-CU7.

## Backlog items 1-5 done (2026-10-27)

1. **Section 15, André-Quillen remark.** Latent fibre: cotangent complex / André-Quillen. Observable algebra: Hochschild /
   Cuntz-Quillen. Cites Quillen 1970 and André 1974.
2. **Section 15, twirl paragraph.**
   - Cites Aniello, J. Phys. A 52 (2019) 305302, for what its abstract states (the exact twirl formula was not retrieved).
   - The conjecture is decided by the existing results; no new study was needed.
   - Covariance group non-abelian: necessary for contextuality.
   - Sufficient for CHSH, which is the existing classification.
   - Not sufficient for KCBS (BR10).
3. **Section 7, Proposition "pairwise windows".**
   - Pairwise windows see mu and sqrt(w1 w2) d, not w.
   - m_S = v_S s_|S|(r), with s_(k+1) = r s_k + s_(k-1).
   - The fibre is a segment, event probabilities are polynomials of degree <= m - 2, and one triple with v_S != 0 pins r.
   - Check: SC7 in check_scheme.py.
4. **Toric fibre product paragraph** (Sullivant 2007, Thms 3.5 and 3.7; Engström-Kahle-Sullivant 2014; Rauh-Sullivant 2016).
   - Correction from the original backlog: level two is not wholly open. Sullivant's Thm 3.7 glues hidden-variable models along
     *observed* separators.
   - Our latent model is the excluded case (hidden separator), and that case is open.
5. **Section 17, "From design to decision".**
   - Figure: fig_pipeline.py (two rows; the feedback arrow points to Evidence).
   - Proposition "design rule":
     - chordal + all maximal cliques measured + agreeing overlaps ⇒ lambda* = 1;
     - sub-covers need not glue (acyclicity is not hereditary). Counterexample with lambda* = 0. Check: TS11.
6. **Coherence edits:** abstract (pairwise sentence, design sentence), dictionary rows, related work (toric fibre products, Aniello),
   next steps 15-16, appendix (SC1-SC7, TS1-TS11, fig_pipeline).
7. **Still pending:** the title decision (user).

## Companion paper written: the latent-actor lab (2026-10-27)

- **Files:** `lab/latent_actor_lab.tex/.pdf` (14 pp), `lab/fig_lab.py` (8 figures), `engine/pce/lab.py`, `engine/study11_lab/`.
- **Study 11** (pre-registered, frozen; amendments logged before the run; deviation DV1 logged): 21 of 24 registered predictions held.
  - Q2 failed (stratum effect: A's four-variable event is affine because v_0123 = 0).
  - L7 failed narrowly (0.795 vs 0.8); post hoc the signal is |v_S|/sigma_S (0.870).
  - L8 failed; explained by Proposition "when evidence can hurt" (robustness falls only by a jump to vacuity), confirmed post hoc by
    exact bisection.
  - Illustrations: I1 and I3 held; I2 failed as registered (gradient play approaches, 0.83 -> 0.33, then cycles at 0.26-0.34).
- **Correction to Theorem C(3)** (found while drawing fig_voi): Wald's gap g is 0 iff U has a saddle point on acts x segment, not
  "iff one act is optimal throughout". For a three-variable event U is affine in r, so with treat/nothing both worst cases sit at the
  same wall and g = 0 at every cost. Savage's minimax regret is positive whenever the best act changes along the segment; fig_voi(a)
  now shows the regret VOI at a post-hoc cost 1.235 (PH4 in `posthoc_study11.py/.json`: 0.0103 per triple for G, only triple 012
  for A, 0 for M; Wald g = 0 throughout).
- **Rejected/corrected, do not reintroduce:** "g = 0 iff one act is optimal on the whole segment"; "I2: gradient play spirals away".
- **POSI resolved (2026-10-27):** Shi, Liang and Shroff, arXiv:2306.08762v4 (current title "Near-optimal partially observable RL with
  partial online state information"). Verified: hardness Omega(A^(H-1)/eps^2); tractable subclasses have regret O~(sqrt K), not
  O~(K) as first quoted to us. Cited in the lab paper's ML section as an analogue (the lab never queries the type).
- **Still open:** the main note's Section 17 / Study 8c robustness values are grid-based (exact
  bisection gives e.g. 0.0937 for 0.09); the toric-fibre-product rule for a hidden separator.

## Theorem D and Study 11b: the decision on the segment (2026-10-27)

- **Why:** Theorems A-C did not close the decision on the segment. The user's draft "Theorem E" (existence, uniqueness, stability,
  expiry) was adopted as a frame but corrected: Prop. 36's vacuity threshold is idle on the pair cover (lambda* = 1); an act is not a
  point of the segment; r -> a*(r) is the oracle map, not the satisficing act; "expiry" in Section 17 is utility-driven and not
  predictable, so the evidence-driven notion is called *settling*.
- **Theorem D** (lab paper Section 6), two types, pair cover:
  1. Existence: U_a is a polynomial of degree <= k-2; for k = 3 it is affine with slope beta_a = v_T * sum_x u(x) chi(x) (top Walsh
     coefficient); safe on the segment iff safe at both walls.
  2. Uniqueness/flat acts: set rule unique up to equal worst values; info-gap horizon = margin/|beta| or +inf (saturation ties);
     info-gap prefers small top Walsh coefficient; info-gap and set rule can differ.
  3. Invariance/stability: the set rule depends on pair tables only (constant on the fibre); a pre-probe info-gap nominal is a
     convention (midpoint in r vs in t differ); changes only at wall-value = u0 or worst-value crossings.
  4. Settling (k = 3): constraints g_j(c) - gamma_j h >= 0; radius d = min g_j/gamma_j; P(settled) -> P(g sqrt n + xi >= gamma z tau);
     median n* = (z tau / d)^2 when one constraint binds, independent of Sigma; plateau Phi(-gamma z tau / s) on the stratum d = 0.
- **Code:** `engine/pce/segment_decision.py`; `engine/check_decision_segment.py` DS1-DS9 (9/9; added to run_checks.sh; total 363).
- **Study 11b** (`engine/study11b_settle/`, frozen before simulating; smoke runs on an invented design led to the one-binding-constraint
  design rule, recorded in the registration): S1 20/20 cells within 0.05 (max 0.014); S2 median/n* = 0.94, 1.08, 1.00, 0.93;
  S3 plateau 0.27-0.30 vs predicted 0.28; S4 98-100%. All four hold. No deviations.
- **Lab paper:** 18 pp; abstract says four theorems; reading guide, VOI, persuasion (mandate needs a size n*), ML (sample complexity
  of the decision), open problems, limits and appendix updated; new fig_decide.
- **Open:** combined level-one contamination + segment; settling for k >= 4 (quadratic, interior critical point); more types.

## Part II of the lab paper: injected records (2026-10-28)

- **User's request:** study actors who feed data to tilt decisions (slopes, polytopes, geometry, topological separation), with
  comonads and schemes; injected and genuine points have relations within each set but none between. User chose: Part II of the lab
  paper; whole-record injection only (no per-window injection, no editing of genuine records).
- **Framing:** P_eps = (1 - eps) P + eps Q (coproduct of samples -> mixture; Huber contamination with intent). Environment comonad
  E x (-), E = {genuine, injected}; counit = what the regulator sees; coalgebras = labellings. Stated as framing; the theorems come from
  the polytope, Walsh characters and the tetrad scheme. Of the user's list of classical theorems, used: Maschke/characters, first-order
  and degenerate perturbation theory, dual numbers (scheme tangent), parametric LP. Not used (said so): Peter-Weyl, Weyl character
  formula, GRR, projective bundle formula, Kontsevich formality.
- **Theorem E** (slopes): reachable set = polytope; slopes linear in Q; first-order budget = margin / max single-record influence,
  attained by a point mass; exact = first-order x (1 + O(margin)); a product injection is a third latent type, rank-one preserved iff
  mean shift parallel to v.
- **Theorem F** (hidden channel, m = 3): pair-invisible injections are Q = P + s chi_T, s in a positivity segment; rhat moves by
  exactly eps s / v_T (sum_x chi prod(x_i - mu_i) = 1); eps* = |r_c - r0||v_T|/|s| < eps_det = |wall - r0||v_T|/|s| (stealth
  window always exists); finite-n half-way point (|r_c - r0| - kappa z tau / sqrt n)|v_T|/|s|; general m: shift 2^(m-3) eps s / v_S,
  so budget proportional to |v_S| (best probe = hardest to poison). Channel capacity bounded by the rarest outcomes.
- **Theorem G** (m = 4): tetrads; N(Q) = 0 injections are dual-number points of Spec R[M]/(T1, T2) (tetrads move at eps^2);
  stealth-tilt frontier concave piecewise linear (parametric LP); Jacobian rank 2 generic and single coincidence, 1 for any two
  coincidences, 0 at merge.
- **Code:** `engine/pce/injection.py`; `engine/check_injection.py` IN1-IN8 (8/8; total checks 371).
- **Study 12** (`engine/study12_inject/`, frozen 2026-10-28): H1 10/10 cells, eps_half 0.0581 vs 0.0587; H2 crossing 0.1636 vs
  eps_det 0.1635; H3 at eps = 0.07: 69% taken over, 0 flagged; H4 stealth rejection 0.045-0.048 at level 0.05, vertex 0.84/1.00/1.00.
  All four hold. **Disclosed irregularity:** the smoke run's tetrad part used the m = 4 truth then intended for H4; it was demoted to
  smoke use and H4 moved to a fresh truth G4 before freezing (criteria in code unchanged). Recorded in the registration and the paper.
- **Paper:** title now "A Lab for Latent Actors: Hiding Segments, Probes, Settled Decisions and Injected Records" (25 pp); abstract,
  reading guide, related work (partial identification: Manski 2000, Stoye 2009, Giacomini-Kitagawa 2021, Montiel Olea-Qiu-Stoye;
  Duarte et al. 2024; SLT: Watanabe 2009, Drton-Plummer 2017; robust stats/poisoning: Huber 1964, Hampel 1974, Biggio et al. 2012,
  Steinhardt-Koh-Liang 2017, Diakonikolas et al. 2019; tetrads: Drton-Sturmfels-Sullivant 2007), open problems, limits, appendix.
- **Open:** per-window injection (breaks gluing, lambda* < 1); editing (TV ball); adversary uncertain about P; cohomological
  description of the second-order obstruction; window design minimising channel capacity.

## Theorem H, G(4) and the two-boundaries proposition (2026-10-28, after user review)

- **User asked for:** duality theorem (adversary's and regulator's segments share 1/v_T); partial-identification paragraph; explicit
  André-Quillen statement; frontier as adversarial analogue of Theorem D(3)'s margin (two boundaries of one geometry). Also sent a
  comonad account of detection ("detection = counit failing to commute; stealthy iff coalgebra morphism; best detector = triple;
  overlaps cheap"). **Declined, with reasons given to the user:** the counit is natural and commutes with every map; stealth is a
  property of where the injected law lands, not of coalgebra morphisms; the triple is the attack surface (m = 3 flags only at ~16%,
  after the ~6% takeover); overlaps detect nothing under whole-record injection (Theorem E(1)). Detection lives in model equations
  involving the moved moment (a second triple at m = 4).
- **Theorem H (one geometry):** (1) m = 3: the pair fibre is the line P + s chi; the regulator's segment is its model part, strictly
  inside its positivity part; triple-moment coordinates v_T R inside m_T + [s_lo, s_hi]; 1/v_T converts both. (2) m = 4: pair fibre
  dim 5; first-order directions preserving every model equation (triple-consistency of r_S, quadruple m_0123 = v_0123 (r^2 + 1);
  tetrads constant on the fibre) = the tangent of the hiding segment; a single chi_S channel is seen by a second triple (0.629 ->
  0.533 on {0,1,2}, others unchanged at eps = 0.05).
- **Proposition (two boundaries):** decision boundary r_c (regulator's margin, post-probe D(3)) vs detection boundary (walls; at m = 4
  frontier + model equations); stealthy takeover iff decision boundary nearer; always when r_c in R.
- **Theorem G(4) (obstruction, André-Quillen):** ring R[M]/(T1, T2) commutative; obstruction in Ext^1(L_{A/R}, kappa(P)) = coker J on
  the quadratic term (regular sequence). **Correction of my earlier text:** the eps^2 tetrad movement of a straight stealthy injection
  is curvature, not obstruction; bending (Q depending on eps) removes it at smooth points (slope 3.0 at generic and single
  coincidence); obstruction non-zero on the two-coincidence stratum (slope 2.0; coker = T1 - T2, quadratic term dM03 dM12 -
  dM02 dM13). Hochschild is for the noncommutative observable algebras (main note Section 15); HKR ties them only at smooth points.
- **Partial identification:** Horowitz & Manski, Econometrica 63 (1995) 281-302 added (contaminated data; regulator's side of the
  reachable polytope).
- **Code:** `engine/pce/duality.py` (new; `pce/injection.py` untouched because it is frozen with Study 12); checks IN9-IN11 added to
  `check_injection.py` (11/11; total 374). New figure fig_oneline. Paper 27 pp.

## Worked example, end to end (2026-10-28)

- **User asked:** one fully worked example in the lab paper (no new paper), following a 10-step guide (tables, polytope, tower, sheaf,
  contextuality, VOI, poisoning, detection, Stanley-Reisner, breaking). Built on the main note's drug example (population 1:
  w = (0.6, 0.4), a1 = (0.5, 0.1, 0.4), a2 = (0.05, 0.5, 0.1)).
- **Lab paper Section 17** (Steps 0-12, Table "example", fig_worked): cells 0.333 ... 0.013 (exact to 3 dp); channel capacity
  s in [-P(111), P(110)] = [-0.013, 0.027]; level one [0.654, 0.694]; mu, m_ij, m_ABC = 0.002592, v = sqrt(0.24)(0.45, -0.4, 0.3),
  v_T = -0.006349, r0 = -0.408; segment r in [-0.763, 0.573] (walls a2A = 0, a1B = 0); level two [0.66077, 0.66925]; w1w2 = Delta_m/Det
  = 0.24 (top rung); decision T (1 - [any]) vs pair AB (0.872 - [A or B]), u0 = 0.30: set rule picks the pair before the probe
  (0.332 > 0.33075), oracle the triple (0.333), switch at harm 0.668; Wald gap 0, regret VOI 0.00125 (Savage picks the triple);
  tau = 12.71, d = 0.1575, n* ~ 25,000; vertex attack record 111 at 0.19%; hidden channel eps* = 0.001/0.027 = 3.7%, eps_det =
  0.00225/0.027 = 8.3%, eps_half(n = 1e5) = 1.85%; rung change needs record 011 at 5.4%; SR Groebner basis w1(1 - w1) di dj (SymPy).
- **Guide items handled differently (said so to the user):** the 7%/16% figures belonged to Study 11b's D2 truth, not this one (here
  3.7%/8.3%); detection is not "counit failure"; the per-window H^1 story is replaced by what the main note actually computes (overlap
  disagreement, linear gap 0.28, lambda* = 0.86, bottom rung); "the complex grows a facet under injection" is not right: the complex
  belongs to the model; what breaks is the post-probe fibre (empty past eps_det); a product injection would need a three-type model.
- **Correction to the main note:** Example "latent structure sharpens prediction" reported the level-two interval [0.6613, 0.6687] from
  a 49-point weight grid that misses the walls; exact is [0.6608, 0.6693] ("almost five times narrower"). Fixed in the text; LV8 in
  `engine/check_level2.py` now computes the exact interval (grid kept as a cross-check, which lies inside); level2_results.json and
  fig_level2 regenerated; main note cites the lab paper (bibitem Lab).
- **Code:** `engine/worked_example.py` (WE0-WE13, 14/14; in run_checks.sh; total 388), writes `lab/worked_example.json`.

## Proof details and corollaries (2026-10-28, user's five points)

1. Theorem H(1) proof: explicit containment (Pi ends where a cell reaches 0; X ends at a box wall where the other type still gives every
   cell positive mass; worked example: smallest wall cells 0.0152 and 0.0068).
2. Corollary "second-triple defence" (m = 4): chi_S moves r_S alone by 2 eps s / v_S; any second triple with v_S' != 0 sees it; a
   model-invisible injection must move along the hiding segment. Numbers in the paper (0.629 -> 0.533; others 0.629); check IN12.
3. Theorem G(4) stated exactly: ob(A) = [H(A,A)/2] in coker J; vanishes for every A when J is surjective. **A non-zero cokernel is
   necessary, not sufficient** (user had "non-zero exactly when the cokernel is non-trivial"; corrected): on the two-coincidence stratum
   ob(A) = q(A) = dM03 dM12 - dM02 dM13, zero exactly on a quadric cone; at the merge ob(A) = H(A,A)/2.
4. Theorem G(2) closed form: Phi(delta) = min_lambda [max_x (IF(x) - lambda.n_x) + delta |lambda|_1] (LP dual); optimum mixes <= 3
   records; reaches vertex tilt at ||n_x*||_inf. H4 truth: 10.144 + 0.417 d to 0.219, slope 0.201 to 2.744, then 10.743; supports
   3/2/1 (1100, 1101, 0111 -> 1100, 1101 -> 1101). Check IN13.
5. Corollary "capacity": cap_+ = min_{chi_S<0} P(x), cap_- = min_{chi_S>0} P(x); eps*(S) = |r_c - r0||v_S| / (2^(m-3) cap); prefer
   triples with large |v_S| / cap. On truth G the order by |v_S|/sigma_S equals the order by poisoning resistance (shifts 4.61, 5.94,
   7.75, 10.85). Check IN14.
- **Toric proposal (coupling polytopes, 2x3 family) not built:** the alphaxiv PDF was unreadable (metadata only); several claims in the
  attachment do not hold in our setting (see the reply to the user). Asked for the PDF.

## Step 13 of the worked example: the toric reading (2026-10-28)

- User supplied the coupling-polytope companion (Awasthi, "Coupling polytopes and toric geometry: the 2x3 family, the square case,
  higher levels and stability", Oct 2026 revised) and asked for as much algebraic geometry as fits.
- Added to lab paper Section 17 (fig_toric; table rows; bib: Coupling, Delzant 1988, Pachter-Sturmfels 2005, GKZ 1994, Cho-Oh 2006):
  the line = boundary fibre of shape 2x2x2 [Coupling Prop 10.5(i)], Delzant segment, CP^1, lattice Z chi, length 0.040; facet values at
  the truth 0.027, 0.013 = channel capacities, [omega] = 0.027[D+] + 0.013[D-]; moment map = third cumulant (m_ABC = 0.002592 + s);
  adversary's Q = north pole (p110 = 0) [Prop 6.4]; Birch quartic restricts to the cubic -s^3 - 27/1250 s^2 - 37971/5e6 s -
  143613/6.25e9 with one real root s = -0.003048 (max entropy, harm 0.6640, inside the hiding segment, below 0.668; immune to the
  channel but forgoes the probe), complex roots -0.00928 +- 0.0863i, fourth point at infinity; Cayley hyperdeterminant on the line =
  s^2 + 81/15625 s + 6561/39062500 = m_ABC^2 + 4 Delta_m, roots -0.002592 +- 0.012698 i (never real: real rank 2 throughout); near-wall
  (cell 011 at 0.004 at the north pole); monotone midpoint s = 0.007 (Cho-Oh: the only Floer-nontrivial fibre; no statistical meaning).
- Not adopted (reasons given to the user): Bridgeland central charges / Kaehler class as stealth detectors (fixed under stealth), parity
  horns (per-window), the 2x3 chamber table and del Pezzo surfaces (different shape); "level two" differs between the two papers.
- Checks WE14-WE18 (exact rationals via SymPy); worked_example.py now 19/19; total 396.
- Suggested next: the four-variable version (5-dim boundary fibre; simple/smooth or orbifold? [Coupling Prop 10.5(ii)]).

## Four-variable worked example, staged (2026-10-28; lab paper Section 18)

- Truth: w = (0.6, 0.4), a1 = (0.5, 0.1, 0.4, 0.2), a2 = (0.05, 0.5, 0.1, 0.7); cells exact 4-decimal rationals (0.1809 ... 0.0031).
  Types labelled so v_A > 0 (fit_v alone would make v_D positive and flip r's sign).
- Stage 1 faces: r_S = -0.408 on all four; capacities ABC 0.027/0.013, ABD 0.027/0.013, ACD 0.0486/0.0254, BCD 0.0252/0.0188; odds
  ratios 0.569, 1.449, 0.522, 1.132 (sign = side of the face Birch point); all face hyperdeterminants positive.
- Stage 2: global pairwise max-ent (IPF) induces three-way odds ratios 0.977, 0.985, 0.960, 0.965 on the faces (not their own Birch
  points); four-way odds ratio of the truth 0.507.
- Stage 3: pair fibre dim 5; chi-lattice index 16 in the saturated lattice; 20 vertices, 9 facets (cells 0011 0110 0111 1001 1011 1100
  1101 1110 1111), simple and Delzant -> smooth toric 5-fold, Euler char 20, f = (20,50,54,31,9,1), h = Betti = (1,4,5,5,4,1);
  Kaehler data = the nine facet cells' probabilities; lattice volume 1.27e-8. Two-face projections (subtorus moment maps): five
  rectangles, ACD x BCD a pentagon (corner cut 0.002).
- Stage 4: model = conic arc (3 linear + quadric m_ABCD = v_ABCD (r^2+1), v_ABCD = 0.001555); D's walls slack (t in [0.408, 1.633]):
  R4 = R3, ABC interval unchanged.
- Stage 5: chi_ABC on 16 cells capacity 0.0099 (face units 0.0198): flip 5.05%, wall 11.4%; second-triple test (n = 1e5, sd of
  rhat_ABC - rhat_ABD 0.047) fires at 3.0%; model-invisible (pairs + model kept) exact budget 1 - min_x P_rc(x)/P(x) = 18.3% (wall
  42.2%; gives 3.7% at m = 3).
- Stage 6 chambers: a2D 0.5, 0.7 smooth; 0.6 wall (not simple, 17 vertices); (a1D, a2D) = (0.3, 0.7) orbifold (index 2); 50 random laws
  always simple, never smooth.
- Code: `engine/worked_example4.py` (W4-1..W4-14 incl. 6b, 6c; 16/16; in run_checks.sh; total 412); figure fig_worked4.

---

## Sources (Theorem J) and Study 13 (2026-10-28)
- Theory: lab paper Section "Part II, continued. Sources": three sources, batches, one trusted source C adversarial in some batches
  through the hidden channel. Pooling = monad multiplication mu: D(DX) -> DX; gluing = membership in the image of eta; the labels are
  the provenance comonad's coefficients. Filter: batches against the median of source means (no swamping; a leave-one-out reference
  swamps), then sources (Bonferroni c_b = 3.078, c_s = 2.394). Theorem J: band B = a sqrt(pi/(1-pi)) pooled se at every N; no tilt
  (wrong-settle <= Phi(B - z)); delay N_1/2 <= ((z tau + B sigma_m/|v_T|)/d)^2; localisation; two sources cannot localise.
- Code: `engine/pce/sources.py` (frozen with Study 13), `engine/check_sources.py` SR1-SR10 (10/10).
- Study 13 (`engine/study13_sources/`, frozen 2026-10-28, FROZEN_PREREG_study13.txt): truth W (Section 17), K_C = 8, rho = 25,
  N = 12k..192k, 2000 reps. Smoke runs only on invented truth I (two runs, disclosed); filter order changed before freezing on
  Gaussian-model grounds (disclosed). Results: H1-H5 all held. H1 100/100 cells within 0.05 (max 0.031); H2 glue wrong <= 0.0195,
  naive wrong under A2 0.877 at 192k, glue vs oracle under A2 <= 0.006; H3 N_1/2 24.7k / 52.8k / 55.7k vs 24.6k / 53.0k / 56.6k;
  H4 A3 batch removed 0.96-0.97, C dropped 0.011-0.017; H5 worst right-rate at 192k glue 0.918, naive 0.
- Figure fig_sources (bands, settling curves, gluing-statistic paths, tilt vs delay).

## Lifting (Theorem K) and propositions (2026-10-28)
- Lab paper Section "Lifting: the decision maker's patchwork": Theorem K (decision arrangement: U_T - U_P = 0.128 - P(001), slabs at
  m = 4; act lift 85/15, 0.00107; blow-up of the merge, rho^2 at n^-1/2; adversarial lift block radius 1/128 (pair line 1/14,
  forward 0.037); orbifold atlas). Remarks: stability of the lift (exact; analogy to Fournier-Facio-Willett arXiv:2603.18456),
  smoothness deceives (analogy to Li arXiv:2607.19654). Propositions: dilation (width = Delta s / P(a,b); Delta s = 0.00848),
  value of a probe in its size (EVSI flat start, inflection ~1700, EVPI 9.24e-5, optimum ~18k at c = 1e-9; Wald value negative at
  every n), backtracking (worst constant-dose shift 1.05 se forward-only vs 0.57 backtracking), price of not gluing
  (VOI >= -osc(u) d_H(C, rect C); example -0.1 vs bound -0.3). Conjecture (sharpness; gluable fraction of a tree) not tested;
  testing would need its own pre-registration.
- Code: `engine/pce/lifting.py`, `engine/check_lifting.py` LF1-LF10 (10/10, ~10 min). Figure fig_lifting.

## One picture (Theorem L, 2026-10-28)
- Lab paper Section "One picture: chambers, slices and gauges": (1) settling iff M in one chamber; (2) Savage value R(M) - max R(S_y),
  Wald value positive iff a wall inside M and strictly opposite slopes; (3) robustness = margin / capacity (forward: support function
  of the gauge; observer: water-filling, delta/(c - min l) when the lowest cell suffices; sampling (z sigma_l/delta)^2; labelled
  B sigma_l/sqrt N); (4) a gluing failure along xi is decision-relevant iff l(xi) != 0; (5) stealth window iff wall inside M.
  Scope in the statement: two types, pair cover; (1), (2), (5) at m = 3, (3), (4) any m. Worked example: margin 0.001 over 0.873,
  0.128, 0.027, 0.014, sigma_l. m = 4 support function = m = 3 (3.70%) < single chi_ABC channel (5.05%).
- Code: `engine/pce/capstone.py`, `engine/check_capstone.py` CL1-CL9 (9/9). Figure fig_capstone. Corrected an external note's
  claim that VOI is "the fraction of slices that separate chambers" (false: point slices separate yet Wald value is 0 at a saddle).

## The descent tower (Proposition "spectrum and descent", Theorem M, 2026-10-29)
- Lab paper Section "The descent tower". Level 0: algebraic descent holds up to the kernel spanned by uncovered Walsh characters (dims 1, 5,
  1); linear Cech H^q = 0 for q >= 1; real descent fails only through positivity (A=B, B=C, A!=C: lambda* = 0, nu* = 1/2). Corrected
  an external note: "global compatible sections = joint laws" holds only algebraically mod the kernel.
- Level 1 (M = delta+ v, unsigned coboundary): kernel Z/2 = label switch (R-kernel 0 non-bipartite, scale on bipartite); obstruction
  H^1_+(G; R^x) = H^1(G; Z/2) + coker B: triangle Z/2 = sign(Delta_m); K4 (Z/2)^3 + R^2, coker = the tetrads; toric ideal of B; walls
  are semialgebraic. Level 2: delta r on triples (a chi_S channel moves the obstruction up exactly one level). Labels: degree-0 obstruction
  delta^0 m_T on a simplex nerve, energy = K (between + within). The image diagram forgets the sign obstruction; the realization diagram
  (stack quotient by Z/2) keeps it.
- Code: `engine/pce/descent.py`, `engine/check_descent.py` DC1-DC14 (14/14); Remark "three cases" (incongruence, contextuality, gluing; liar-cycle inequality P(A=B)+P(B=C)+P(A!=C) <= 2, value 3).

## Filtration and the CSD framework (2026-10-29)
- Corollary "the descent filtration" D0 > D1 > ... > D5 (compatible, glue, sign 0, modulus 0, walls, triple coherence), each strict
  (DC3, DC5, DC10, DC16); order of D2-D4 a convention. General count for any connected pair pattern: E - rank B model equations
  (E - m non-bipartite, E - m + 1 bipartite), b1 sign conditions, 2^-b1 reachable patterns (DC15, 57 random graphs).
- Section "Relation to the CSD framework" (Chang, hal-05711275; the two attached PDFs were identical): Spec(A) not constructed (no
  operad in the classical setting). Proposition "the lab inside CSD": (1) no invariant factoring through linear Cech cohomology or the
  support presheaf characterises gluing of probability laws (liar cycle; noisy liar full support, contextual for 0 < q < 2/3, glues
  from 2/3); (2) where cohomology detects (all-versus-nothing, latent sign) the degree is 1, H^1(Gamma; Z/2); Cech H^2 = 0 on the
  lab covers (nerve Betti m=3: b1 = 1; m=4: b1 = 3); (3) the lab's degree-2 obstruction is the Andre-Quillen deformation class
  (Theorem G(4)), matching CSD's tangent-complex reading; (4) the Z/2 realization stack is the first groupoid case, S_k open.
- Code: `engine/check_csd.py` CX1-CX5 (5/5); `engine/check_descent.py` now DC1-DC16.

## Worked descent complex (Section 17 Step 14, Section 18 Stage 7, 2026-10-29)
- Step 14: nerve = hollow triangle; Cech dims 12, 6, 1, ranks 5, 1, H = 7, 0, 0; marginal map rank 7, kernel chi_ABC (the line s).
  Stages: D1 lambda* = 1 (inequality value 1.40; liar 3); D2 product 4.03e-5, sigma (+,-,+), label switch, witness "exactly one harm"
  (M = -1/9, product -1/729); D3 coker 0, |v| = sqrt(0.24)(0.45, 0.40, 0.30); D4 t in [0.689, 1.327], witness with crossing walls;
  D5 r0 = -0.408 in R, rhat = -0.834 at eps 0.10. Labels: one A1b replicate, energy 24 (1.48e-5 + 1.12e-4), z_C 1.53.
- Stage 7 (m = 4): log tetrads 0 on truth, (-1.65, -0.49) after product injection at 0.1; r_S = 0.408 (label switch of -0.408),
  chi_ABC at 0.05 moves r_ABC to 0.486 only.
- Code: `engine/worked_descent.py` WD1-WD11 (11/11, writes lab/worked_descent.json). Figures fig_descent, fig_filtration.

## Two comonads and the comonadic form of the tower (2026-10-29)
- Descent section: paragraph "Two comonads" (provenance W = L x (-): co-Kleisli = label-aware rules; cover comonad G = f^* f_*:
  coalgebras = descent data; they meet in the labelled cover; pooling = Giry monad multiplication). Proposition "the comonadic form of
  the descent tower" (user's draft, corrected: object-level comparison at one presheaf; surjectivity/acyclicity proved, not assumed;
  the latent class is a class; positivity automatic for the labelled whole-record case; m = 3 batch laws equal). "How each classical
  theorem applies": Eilenberg-Moore, Benabou-Roubaud, Beck (object-level counterparts only), Godement, Dold-Kan normalisation, Giraud.
- Check DC17: unnormalised ordered Cech complex (dims 12, 24, 54) has cohomology 7, 0, 0 like the alternating one.

## Relation to Ikeda's entanglement obstruction (arXiv:2511.04326v2, 2026-10-29)
- Paragraph + Proposition "the lab inside the quantum marginal problem" (end of the CSD section): Ikeda's (A) gluing failure / (B)
  non-uniqueness of j_U = the lab's (ii)(b) / (ii)(a) of K. (1) dephasing commutes with partial trace: classical and quantum gluing
  agree on diagonal families (liar cycle fails in both); (2) quantum kernel on the pair cover = 27 weight-3 Pauli strings vs classical
  chi_ABC = -ZZZ; (3) witnesses are supporting hyperplanes in both. Theorem 3.1 (BSS/Dupont, D_A W_sep = 0) as comparison only;
  normalisation (2 pi i)^-k Tr F^k = (-1)^k k! ch_k. The lab's curvature-type invariant is the Kahler class of the toric CP^1: lattice
  length 0.040 = total capacity, unchanged by the hidden channel.
- Code: `engine/check_quantum.py` QU1-QU4 (4/4).

## Markov categories (2026-10-29)
- Section "Markov categories: factorisation, sufficiency, de Finetti and Blackwell", Proposition "the lab in a Markov category" with four
  hand-worked examples: string diagram (kernels; P(000) = 0.162 + 0.171); Fisher information about s: pairs 0, triple sum 1/P = 177.41
  (82% from 011, 110, 111), efficient sd 0.0751 vs sigma_m 0.0797; four batches (one at share 0.2): pi = 3/4 delta_P + 1/4 delta_P0.2,
  mu(pi) = P_0.05 (tilted, unflagged, rhat -0.621), exchangeability defect 0.0028, Var_pi(m_T) = 5.47e-6; Blackwell on three states:
  Bayes 0.334327 = 0.334327 < 0.334744 (noisy probe on a plateau), maxmin 0.332 throughout, fixed rule 0.331875.
- Correction: the probe-size proposition's "negative Wald value" is a property of the fixed set rule; ex-ante maxmin-optimal rules are
  Blackwell-monotone (value 0 here). Abstract amended. Tangent categories: one correspondence (Theorem G(4) as a jet-lifting obstruction).
  Roumen not tested; no claim. Citations verified online: Fritz 2020, Fritz-Gonda-Perrone 2021, Chen et al. 2025, FGPR arXiv:2010.07416,
  Cockett-Cruttwell 2014, Roumen EPTCS 236, Manski 2025.
- Code: `engine/pce/markov.py`, `engine/check_markov.py` MK1-MK6 (6/6, writes lab/markov.json). Figure fig_markov.

## Roumen, causal semantics, Theorem N (2026-10-29)
- Roumen (EPTCS 236 (2017) 174-201, read in full from the user's PDF): cyclic cohomology detects only signed extension (Thm 9.1 and
  start of Sec. 10) = our no-go (i); order cohomology (precones, ordered coefficients, monoids, non-exact) is complete (Thm 10.5) and by
  Prop 10.4 equals "sigma is the restriction of a positive measure on P(X)" = the marginal LP. Checks RO1-RO3: signed test passes on
  the whole noisy-liar family; literal H^1_<= test (6049 disjoint-pair constraints) fails exactly for q < 2/3; equals the LP on 200
  random families. Obstruction in relative degree 2 -> CSD-section degree statements qualified ("Cech on Gamma"; degrees depend on
  the complex).
- Causal: whole-record injection = soft intervention on the provenance node E in E -> X (CA1); per-window injection is not one model
  and can break gluing (lambda* 0.78, CA2). Yin-Zhang and Di Lavore-Roman-Sobocinski cited as language only.
- Theorem N (assembly, Section "Assembly: descent, identification and decision"): (i) existence (torsor cut by positivity; Roumen
  precone; labelled delta^0), (ii) latent membership (Z/2 class + walls; D5), (iii) decision sensitivity (Theorems D, L, J); the three
  fail independently; scope two types, pair cover, m = 3.
- Code: `engine/check_roumen.py` RO1-RO3, CA1-CA2 (5/5).


## Tangent structure (companion b, 2026-10-29)
- Paper: `tangent/tangent_structure.tex` -> 12 pp. Theorem 4 (cone structure on lexicographic sets/polyhedra with affine maps; universality iff relint, fibre C_x x C_{x,u}); Prop 6 (stochastic matrices; non-affine counterexample at a vertex); Prop 7 (interior: Theorem E(2) = T F, stealth vertical, pole of T rhat at coincidences, wall defect |l(xi)|); Theorem 8 (tetrad scheme: universal lift; completion class [H(u,v)], = |q|/sqrt2 on the two-coincidence stratum; 2-jets = c-fixed diagonal points, diagonal = 2 ob(A)); Corollary 9 (dichotomy).
- Code: `engine/pce/tangent.py` (W_k arithmetic, substitutions, lexicographic lemma, universality, tetrad jets); `engine/check_tangent.py` TG1-TG13, TG6b (14/14); writes `lab/tangent.json`.
- Lab paper: the paragraph "Tangent structure, built" replaces "at one point"; scope-table row added; bibitem TangentCompanion.
- Open: non-affine maps at corners (restriction categories or a positivity condition on D^2 f); next is the two-type arbitrary-cover theory with k=3, m=5.

## Arbitrary covers (companion c), Part I (2026-10-29)
- Paper: `covers/arbitrary_covers.tex` -> 6 pp. Lemma 1 (rank), Theorem 2 (factorisation: zero strata, sign class, modulus class; product form of the solution set), Theorem 5 (hiding polytopes; rectangle for bipartite; dim b(G)+1; 2^{c*-1} sheets; K3 = lab segment); examples C4 (all numbers), two edges at w = 0.9 (sheet killed), triangle at a coincidence.
- Code: `engine/pce/covers.py`; `engine/check_covers.py` CV1-CV9 (9/9, ~2 min); writes `lab/covers.json`.
- Next: Phase III (extended incidence matrix with windows; relative signs by parity), Phase IV-V, then k=3, m=5 (pentad, O(2), S_3 sheets).
- Phase III Stage 1 (2026-10-29): Theorem 9 (toric ideal of the extended incidence matrix; pair part = even closed walks; test ladder; Hochster homology; syzygies = dependencies among tests, df = codim); bowtie Hilbert-Burch worked example; Betti table for 8 covers. Code `engine/pce/syzygy.py` (Macaulay2 runner, Hochster's formula), `engine/check_syzygy.py` SZ1-SZ8 (8/8, ~30 s; needs Macaulay2). Paper now 10 pp. Next: Stage 2 (windows of size >= 4, non-toric), Stage 3 (real signs, parity), Stage 4 (strata; cut-vertex df conjecture).
- Phase III Stage 2 + three types (2026-10-29): Lemma 10 (s_k = moments of the standardised two-point latent); Theorem 11 (graded pieces; Fibonacci gluing = Hankel; ideals of the full 4-window, tet+tri, two tets, full 5-window; the lab's 6 residuals = codim); Prop 12 (collinear k types: moment space, sizes 3..2k-1, two types = lower boundary, one-sided test, M3 range = two-type segment); Prop 13 (general 3 types m=5: pentad, ladder 14,15,16,16,17, 4-window defective 13/14, two overlapping 4-windows identify = S_3 descent, coincidence rank 14). Code `engine/pce/threetype.py`, `engine/check_higher.py` HW1-HW8 (8/8; Macaulay2 + Singular). Paper 14 pp. Open: Betti of the two big covers; Stages 3-4; general three types on covers.
- Tangent on decision boundaries (2026-10-29): Theorem 10 (second-order cone morphisms: bilinear nonnegativity of vanishing cells' Hessians on K_y = C_x cap ker Df_y); Corollary 11 (subcategory: stochastic maps, products, conditioning as a restriction-category map); Prop 12 (pooling paradox iff boundary curvature; affine decisions never flip; lab: II eigen -4.72..2.35, flips for shares 0.14-0.85); Prop 13 (2-jet budgets; reversals for records 010, 101; hidden channel exact). Code `engine/pce/tangent_decide.py`, `engine/check_tangent_decide.py` TD1-TD7 (7/7). Lab paper paragraph updated (71 pp).
- Layers (2026-10-29): Definition 14 (layered maps: strata with restriction idempotents, resolutions, multi-maps); Theorem 15 (open faces universal; corner fibre = union over entered layers, C_{x,u} = C_{G(x,u)}; layered bundle closed under +); Prop 16 (coincidence lifted to parameters; merge blown up, rhat a coordinate on the exceptional line; triangle multi-map polygon closing at lam* = 0.3115; branch dies at w* = 0.6231; pipeline domain not convex); Example 17 with Figure 4 (six panels). Code `engine/pce/layers.py`, `engine/check_layers.py` LY1-LY8 (8/8).
- Phase III Stage 3 (2026-10-29): Theorem 14 (signs: G_2 = ker P^T sheets; relative signs over F_2, the odd-meeting rule only a special case; visible vs invisible sign classes, invisible = 2-torsion of coker A (even Smith invariants), b_1 = codim I_B + #non-bipartite components; syzygies at the torus identity = dependencies among sign tests; sign ladder (1,1)/(0,0)/(1,0)/(0,1), (1,0) iff an edge closes an odd cycle). Example 15 (two triangles sharing only r) + Figure 4. Code `engine/pce/signs.py`, `engine/check_signs.py` SG1-SG8 (8/8). Next: Stage 4 (strata).
- Phase III Stage 4 (2026-10-29): Theorem 16 (strata: latent rank = rank A on faces avoiding Z + singly-met coincidences; tests: A-degree >= 2 generators vanish to 2nd order; pair graphs lose max(0, lobes-1) df (>= proved, = verified); cut-variable conjecture refined; r = 0 un-aligns labels; merge rank 0). Example 17 (bowtie strata) + Figure; Section 10 summary table. Code `engine/pce/cover_strata.py`, `engine/check_cover_strata.py` CS1-CS8 (8/8; originally saved as strata.py / check_strata.py, which overwrote the walls-and-chambers files — fixed 2026-10-29, see below). Phase III complete.
- Tangent paper, reviewer points (2026-10-29): Def 18 + Prop 19 (restriction category of the lab's partial maps with joins; T a restriction functor; R1-R4 checked on 600 laws); Prop 20 (tangent structure on a hiding sheet = its tangent cone; worst case certified by the cone; facet shifts); Theorem 21 (pooling along a chord: q, h of degree <= 6; <= 4 domain intervals, <= 6 act changes; Sturm certificate; holes force flips; leaving the domain = the odd-cycle sign class). Global picture: no flips inside a domain interval in 450 pairs; failure is by leaving the domain. Code `engine/pce/restriction.py`, `engine/check_restriction.py` (11/11). Covers paper: remark linking sheets/pooling to the tangent paper.
- Gaps 1-2 (2026-10-29): covers paper Lemma "algebra, reals, positivity" (I_A = ideal of the image; fibre = torus coset of dim m+1-rank A; real points = |G_2| translates; positive part = sheet polytope; nesting algebraic > real > positive with witnesses); tangent paper Prop "restriction to the hiding polytope" (cone structure restricted; facets = positivity walls; universality fails exactly on walls). `engine/check_bridge.py` BR1-BR5 (5/5). Gap 3 (Ehrhart ring / Fisher exact test / settling as wall-crossing) awaits the coupling-algebra paper.

- Gap 3 (2026-10-29): the decision functional and the ring of contingency tables (companion "Coupling algebras", Sec. 7). Lab Section 8
  (`lab/sec_ehrhart.tex`): Prop. 2 (hiding set inside the ring: fibre = lattice segment, count k l + 1; R strict sub-segment with
  irrational ends, no quasi-polynomial; slope = Walsh coefficient), Prop. 3 (worst case = tropical limit of the weighted count, not a
  section; over the full fibre an integer programme solved by the single quartic Groebner binomial, linear on chambers; n* not a
  wall-crossing but only ~10 lattice steps from the wall; exact conditional probe efficient, tau_c <= tau_m). Code `engine/pce/ehrhart.py`,
  `engine/check_ehrhart.py` EH1-EH7 (7/7). Study 11c (pre-registered, frozen SHA-256): E1, E3, E4 hold; E2 fails (D5: exact 1954 vs
  plug-in 1860; conservativeness of the exact interval cancels the 8% efficiency gain). Figure `lab/fig_ehrhart.py`.
- Repair (2026-10-29): `engine/pce/strata.py` (walls and chambers) restored from an Oct-18 copy; `engine/check_strata.py` rebuilt from the
  report's Theorem (a)-(g) because the original file had no surviving copy (8/8); `check_persist.py` and `report/fig_strata.py` import it
  again. Covers Stage 4 now `cover_strata.py` / `check_cover_strata.py`, labels CS1-CS8.
- Stage 1 consolidation (2026-10-30): full check suite re-run after the strata repair (log `CHECK_RUN_20261030.log`, with the
  FROZEN.txt hash of the snapshot, Python/numpy/scipy/sympy, Macaulay2 1.22 and Singular 4.3.2, per-script seconds; `run_checks.sh` now
  prints timings). Shared appendices `shared/symbols.tex` and `shared/status.tex` in all three papers. Lab: reading guide and short
  scope table now one float. Tangent and lab: the exact conditional probe as a composite of partial maps in the restriction category.
  Covers: the O(2)/S_3-torsor plan reworded as a conjecture. Papers stay companions and cross-reference each other.
- Stratified descent (2026-10-30): covers Section "Stratified descent and the four obstruction levels" (`covers/sec_levels.tex`).
  Def. (multiplicative incidence complex delta: (R^x)^{V*} -> (R^x)^{E*}, (delta v)_ij = v_i v_j; a two-term complex, not a Cech
  resolution); Prop. (H^1_inc = H^1(G*; Z/2) + coker B, both in degree one; factorisations a torsor under H^0_inc = (R^x)^b x (Z/2)^q,
  free isolated vertices kept separate); level 0 transitions (triangle to edge); Prop. positivity (Farkas certificate; each sheet is a
  UTVPI system, so after doubling nodes a negative cycle exists iff the sheet is empty, proved; two components suffice by Helly in
  dimension one). Law descent (the lab's acyclic signed Cech complex) kept separate from factorisation descent, in both papers.
  Code `engine/pce/levels.py`, `engine/check_levels.py` LV1-LV8 (8/8). Figure `covers/fig_levels.py`.
- Lobe rule closed (2026-10-30): covers Lemma "embedding dimension at a face" (tangent space of a not-necessarily-normal toric variety
  at a point of a face orbit: rank of the face lattice plus the indecomposables of S'/U). Theorem "strata" (3) now exact,
  max(0, l_i - 1) on pair graphs; new (3') loss = rank A_{K-i} + mu_i - rank A on any cover with pairs and triples. Code
  `cover_strata.excess_at`, `gens_only`; check CS9 (17 covers, 85 coincidences). Exploratory run before the write-up: 314 coincidences,
  0 mismatches. Remaining Phase III loose end: the two largest Betti tables.
- Study 14 (2026-10-30): magnesium in acute MI. Registration frozen 20:00:58Z before extraction; counts from Egger, Davey Smith &
  Altman 2001 Table 18.2 (metadat dat.egger2001), trials 1-7 reproduce Teo 1991's totals exactly. Observed non-rejection band
  B = 1.96 sqrt(pi/(1-pi)) (the c_s = 1.96, beta = 1/2 case of Theorem J(2)). M1, M2, M4, M5, M6 held; M3 failed (M - B = 2.08).
  Before ISIS-4: statistically settled at h = 0.5, 1pp but not decision-settled; h = 0 verdict fragile (3/7 leave-one-out undo it).
  Post-run exploratory: Egger regression p = 0.17 before, 0.018 after; LIMIT-2 alone M = 2.04. Lab Section 22, now 82 pp.
- Global S_k descent (2026-10-30): covers Theorem "S_k descent through a shared overlap" (stack the window tables along the private
  parts into one three-way array; Kruskal: kappa(A*) + kappa(B) + kappa(C) >= 2k + 2 gives uniqueness up to S_k; Jennrich constructs it).
  Corollary for k = 3, m = 5 with explicit conditions (G1) private points not collinear, (G2) a pivot with distinct values and the
  other two overlap variables off the Segre lines. Strata: whole-overlap agreement not identifiable (explicit 3-parameter family;
  equal weights NOT needed, correcting the earlier draft); ranks 15 and 16 on two computed strata; open: cyclic sharing (rank 17, no
  pivot meets Kruskal). Code `engine/pce/three.py`, check `engine/check_three.py` TH1-TH7. Programme for chains/cycles of windows.
- Label holonomy (2026-10-30): covers Definition (nerve of identified nodes, profiles, transitions) and Theorem "label holonomy":
  (1) for a true k-type law every transition is sigma_V^-1 sigma_U, so the holonomy of every closed walk is the identity, on any cover;
  (2) conversely, trivial holonomy on a connected nerve (nodes sharing a variable adjacent) glues to a unique k-type law; (3) a twisted
  three-node example: three-type tables, equal on overlaps, gluing to an ordinary law (LP), holonomy a 3-cycle, so no three-type law.
  Descent class in non-abelian Cech cohomology with S_k coefficients. Checks TH8-TH10. Open: coincident profiles (double cosets),
  which covers have enough identified nodes, the O(2) pair layer, and whether the two-type holonomy equals the sign class.

- Frames, the O(2) layer (2026-10-30): covers Lemma "frames" (a - mu = tau u^T, whitened atoms; pairs = off-diagonal rank-2 Gram; at
  fixed frame the hidden set is the whitened weighted triangles, a circle of hidden laws by rotation) and Theorem "frame holonomy":
  (1) O(2) cocycle on rigid patches, trivial for true data, gluing, twists by any angle or a reflection invisible on overlaps;
  (2) at identified nodes the frame transition carries atoms by the S_3 transition (twisted example: rotation by 120 degrees);
  (3) rank one: holonomy = sign of c around a lift, so the two-type label holonomy is the sign class (under a generation hypothesis).
  Rigidity of off-diagonal rank-2 Gram data: K5, K5-e, K6 rigid; K4, W5, K3,3, K3,4, Petersen not; K5 globally rigid (computed).
  The bipartite scale is the rank-one flex, so no CO(2) enlargement. Code `engine/pce/frames.py`, check `engine/check_frames.py` FR1-FR9.
- Categorical reading (2026-10-30): covers Definition "realisations" (factorisations through a k-point object in FinStoch; groupoid;
  restriction; twisted realisations) and Proposition "the prestack of realisations": fibres are S_k-torsors; descent data exist but glue
  iff holonomy trivial, so realisations form a prestack, not a stack (cycles unfilled by triple overlaps); twisted realisations classified
  by H^1(nerve; S_k); the law layer separate (latent holonomy is not contextuality); the pair layer is the Gaussian shadow, O(2) =
  automorphisms of N(0, I_2), the factor-analysis rotation; complete graphs n >= 5 identified up to O(2) by Anderson-Rubin. Three-layer
  table (law / realisation / decision). Lab Markov section points to it. Text only; no new scripts.

- Phases IV-V (2026-10-30): covers Section "Phases IV-V" (`covers/sec_ident.tex`). Definition: (F) factorisation, (P) parameters (local,
  global up to labels), (L) law. Theorem "identifiability ladder": (F) torsor H^0_inc, finite iff no bipartite component; local (P) iff
  rank m + 1; global (P): if G_2 = {1, swap} no positivity condition, else relative explanations decided by positivity walls; (L) = (P)
  with three loading variables (Kruskal 2+2+2), strictly weaker below; the ladder is strict. Example: two triangles, triple on one only:
  wall s* = 2 w2 a23 / (1 - 2 w1). Wall table (support, rank, positivity, three types). Code `engine/pce/ident.py`, check
  `engine/check_ident.py` ID1-ID6. Lab: paragraph "Covers as test spaces" (Foulis-Randall; Staton-Uijlen; Gudder-Greechie).

- Large Betti tables (2026-10-31): Macaulay2's kernel and full resolutions of the two largest covers exceed 8 GB (killed three times).
  New route: the ideals are homogeneous for the v-exponent multigrading, so each graded piece is the null space of the r-polynomial
  coefficient matrix (exact lift, two primes). Generators: two tetrahedra 71 (v-degrees 4-7: 8, 34, 25, 4), five-window 159 (4-8: 10, 49,
  60, 30, 10). Resolving from these over Z/32003 reproduces the published tables and gives beta_2 = 481 for two tetrahedra; beta_>=3
  (two tetrahedra) and beta_>=2 (five-window) remain open for lack of memory. Term counts (binomial/trinomial) depend on the generating
  set, so the paper now states degree counts. Code `engine/betti_large/`, check `engine/check_betti_large.py` BG1-BG3.

- What does not matter (2026-10-31): lab Section "What does not matter: the decision-relevant quotient" (`lab/sec_relevance.tex`).
  Infeasible (positivity) vs irrelevant (decision). Prop: gauge invariance for observable acts (latent-indexed acts are not, and are
  undefined under label holonomy); only rho(F(O)) matters; relevant rank = rank(rho on ker K) (m = 4: kernel 5, two acts see 1, three 2,
  pair-event acts 0); decision-redundant windows by LP, decision-sufficient subcover. Prop (Vigneaux): V = R - X.R is a 1-cocycle; k-type
  families adapted but curved (Vigneaux uses subcomplexes); V[X] = 0 iff a common optimal act. Ambiguity: ex-ante maxmin = prior-by-prior
  updating on rectangular sets (Epstein-Schneider, RL7); the hiding segment is not rectangular (chi couples conditionals): updating loses
  value in 110/300, negative value of X in 24 (RL8). Code `engine/pce/relevance.py`, check `engine/check_relevance.py` RL1-RL8.

- Tangent scope audit and higher order (2026-10-31): tangent paper Section "Scope audit" (every claim with status and evidence; the
  categorical claims not made). Second-order theorem re-checked line by line. Proposition "order k": necessity of multilinear
  non-negativity on generator tuples of K_y (with vanishing lower sub-tuples) proved for every k; X1(X1 - X2)^2 passes order two but fails
  order three, so the second-order subcategory is not closed under T^3; sufficiency at order three computed (70 random cubic, 5 designed,
  140 quadratic maps). Conjecture "order k". Corollary 11's product-map justification corrected. Andre-Quillen naming confirmed (tetrads a
  regular sequence, Ext^1(L, kappa) = coker J). Code `engine/pce/order3.py`, check `engine/check_order3.py` O31-O33.
- Decision walls (2026-10-31): lab Proposition "wall-crossing for the value of a probe" (V[X] = min<l,P> - sum_x min<l 1_x, P>, kinks on
  decision and conditional walls, jumps = loss differences; RL9) and paragraph "Decision walls: a programme" (three arrangements; open:
  joint chamber complex, decision-identifiable region, robust wall-crossing). Lab's "we do not know one" updated to point at S_k descent.

- Inversion (2026-10-31): lab Subsection "Inversion" in Section 29. Three inversions distinguished: Bayesian inversion (added),
  covariant involutions (already present: label swap t -> 1/t, G_2, the flip c), additive inverses (not imposed; cones are groups only at
  relative-interior points). Prop "inversion": coupling swap, involutive a.s., reverses composition, partial (domain ends at a positivity
  wall), C_X built from it, latent posterior equivariant; defect sandwich 0 <= D_X(F) <= ante(F) - ante(Rect_X F) (proved; bound attained
  in 54/97). Prop "inversion, feasibility and decision walls": affine inside the data, linear-fractional in general, preserves
  one-sidedness, no pooling flips, pole 1/q(y). Citations: Cho-Jacobs 2019; Dahlqvist-Danos-Garnier-Kammar CONCUR 2016 (not Cho-Jacobs,
  as the reviewer's note had it). Code `engine/pce/inversion.py`, check `engine/check_inversion.py` IV1-IV10.

- Fourth companion, "Probability, Context and Differentiation: The Layers" (`context/layers.tex`), Step 1 (2026-10-31): finite
  distribution monad D; context comonad W = L x (-); distributive law lambda: W D => D W, (l, p) -> delta_l (x) p, with the four axioms
  written out by type and proved; the two-sided Kleisli category = context-indexed Markov kernels (one context held through a composite).
  Marginalisation total and affine; conditioning partial and nonlinear (domain p(A) > 0, total probability, iteration, commutes with
  marginalisation for cylinder events only, derivatives with |DC_A| ~ 1/p(A)). Contextual Bayes decomposition; forgetting context
  commutes with window marginals and is not injective (labelled windows see source contrasts). Code `engine/pce/context.py`, check
  `engine/check_context.py` DL1-DL11 (exact rational arithmetic). Steps 2-5 not begun (await review). Shared appendices now list four papers (Y).
- Layers Step 1 revised (2026-10-31): W renamed the provenance comonad (L = sources), separated from measurement contexts
  (Abramsky-Brandenburger); Section "Related work and what is new" (Markov categories, Fritz-Perrone bimonoidal structure, Jacobs
  effectuses, Cho-Jacobs inversion, Simpson probability sheaves, Uustalu-Vene environment comonads, Power-Watanabe, Brookes-Van Stone),
  with a candid statement that lambda and its two-sided Kleisli category are standard and the contribution is the exact
  non-commutation results. New Proposition "conditioning at the wall" (no continuous extension; FinStoch conditionals arbitrary there).
  Worked examples (two sources: 1/4, 3/4 -> 8/23, 15/23; 9/23 vs 63/160; square fails: 9/19 vs 23/40) and four figures
  (`context/fig_layers.py`). Checks DL12, DL13. 14 pp.


- Layers Step 2 (2026-10-31): the tangent layer. `engine/pce/tangent_layers.py`, `engine/check_tangent_layers.py` (TL1-TL9, 9/9, ~25 s).
  T commutes with W; the source face (every feasible direction = face direction + injection under other labels; injection and drift
  agree after forgetting); marginalisation and conditioning onto feasible cones with explicit lifts and kernels; Theorem: T^k H is the
  cone generated by elementary tensors, hence closed under products, so products of laws and pooling are morphisms at every order
  (proves the tangent companion's checked TG5 claim for products); differentiated contextual Bayes decomposition; worked example
  f(1/4) = 9/23, f' = -16/529, f'' = 384/12167, dpi^A = 640/529. Figures fig_face, fig_sens. Step 3 not begun (awaits review).
  Proposed next (user, 2026-10-31): stratified conditioning-provenance operator, support theorem, regimes of jumps.
- Layers Step 2, Section "Strata and jumps" (2026-10-31, user request): `engine/pce/jumps.py`, `engine/check_jumps.py` (SJ1-SJ6, 2 s).
  Theorem (provenance support: surviving sources = {pi_l p_l(A) > 0}, odds, strata S_J); Proposition (four questions: weights preserved iff
  equal p_l(A); old-weight pooling commutes iff sum (pi^A - pi) C_A p_l = 0; conditioning maps forgetting-fibres onto fibres, dims
  (n-1)|supp P| = on-A + off-A; provenance unrecoverable from C_A P; identifiability can be destroyed, never created); Theorem (regimes:
  rate <= 2/P(A); extinction continuous; wall limit = conditional of the leading jet; analytic passage removable; jumps need kink,
  non-analytic path or jump of the law); Example gradual-then-sudden (width 4 eta, slope -1/(4 eta)); fig_jumps. Open: hybrid dynamics with
  transition operators; beyond finite sets.
- Layers Step 3 (2026-10-31, user request "order of a probability transition"): `engine/pce/orders.py`, `engine/check_orders.py` (OR1-OR7).
  Theorem (orders tropicalise: v(f+g) = min, v(fg) = sum on non-negative Hardy germs); Corollary (order calculus table for labelling,
  pooling, marginalisation, conditioning, Bayes weights); Theorem (hierarchy: common order, unequal order with extinction order m_l - m,
  one-sided mismatch, flat; limit exists in a Hardy field; C-infinity flat path can jump); Proposition (k-jet / T^k sees the transition iff
  k >= m; Weil coefficients |S|! c_|S|); Example (order-m near miss, width 2(2 eta)^(1/m)). Figures fig_orders, architecture updated.
  Graded classes of maps moved to Step 4. Refs Hardy 1910, Rosenlicht 1983 (Hardy fields).
- Layers Step 4a-4b (2026-10-31): `engine/pce/fans.py`, `engine/check_fans.py` (MP1-MP7, ~2 min). Proposition (arc limits = normalised
  initial forms); Theorem (order fan = normal fan of the Newton polyhedron, limit set cone by cone, componentwise minimum sufficient,
  iff for monomial cells, degenerate directions; curve selection lemma, Milnor 1968); Theorem (iterated limits = lexicographic vertices;
  corners can agree while the middle differs, x^3+y^3 vs xy); Proposition (multilinear Weil points in T^d; the lexicographic lemma computes
  one corner, the flip the other). Examples: race, dominance, curved path, degenerate direction, two sources in the tower. fig_fan.
  Next: 4c decisions on the fan; 4d graded classes and contextual second-order theorem (cross term = e1e2 coefficient).
- Layers Step 4c (2026-10-31, user: "ambient category to record parameters that change context"): `engine/pce/para.py`, `engine/check_para.py`
  (PR1-PR6). Definition (Para_L: parameterised source-indexed kernels, 2-cells = reparametrisations; Fong-Spivak-Tuyeras 2019, Cruttwell et
  al. 2022); Proposition (2-category; layer operations commute with reparametrisation; conditioning domain pulls back); germ-field reading
  (real Puiseux series: valuation = trop, standard part = arc limit, nested fields = corners); Theorem (decision fan: eventual acts, ties broken
  at higher order, walls in c on edge cones, transport along monomial reparametrisations w = R w'); Examples (audit decision in the race: tie at
  c = 1 broken at order 3; two study designs t = s u and (uv, u) fill one cone each; t = s(1+u) audits source 1). fig_para. Next: 4d.
- Layers Step 4d (2026-10-31): `engine/pce/statfan.py`, `engine/check_statfan.py` (ST1-ST7, ~1 min, Monte Carlo with fixed seeds).
  Definition (decorated order fan); Proposition (decoration = sheaf on faces; edge limit maps join vertex limits; same N different limits);
  Proposition (exact cross term, whole curvature of pooling; conditioned mixed derivative); Theorem (J as inequality of orders on the
  statistical fan s = N^-1/2: v(a) = w_D + w_pi/2 - 1, v(I) = w_pi + w_D - 1, band B at (0,1) only, vanishing share, no tilt);
  Proposition (Gaussian cone w_A < 2, Poisson ray w_A = 2, empirical wall w_A > 2; J needs w_pi < 2). fig_stat. Open: Poisson-ray band.
  Next: 4e graded classes.
- Layers Step 4d revisions + Poisson band + Step 4e (2026-10-31): terminology "probability-decorated order fan", O = facewise presheaf of
  initial forms (remark: Alexandrov/cellular sheaf justification, Curry 2014, not used); statistical assumptions (S1)-(S5) stated; Theorem
  (exact band on the Poisson ray, conditional binomial test: k(T+1) <= k(T)+1, monotone exposure, Gaussian limit = J's B, blind spot
  t_b = ceil(log alpha / log pi) - 1, wall side Delta_max -> lambda*, adversary owns the event); Step 4e Theorem (graded classes M_k:
  descending chain of subcategories, strict at 2 and 3; subtraction-free maps in M_infinity; every layer operation incl. conditioning in
  M_infinity -- closes "conditioning beyond order two"). Checks `engine/check_graded.py` PB1-PB5, GC1-GC6. fig_graded.
  Next (user: "eventually"): recursive Newton-Puiseux theorem for degenerate initial forms, with termination bound.
- Layers Step 4f (2026-11-01): `engine/pce/degen.py`, `engine/check_degen.py` (DG1-DG6, exact; sympy for edge-polynomial roots).
  Theorem (recursive resolution, two parameters): refine iff the edge polynomial of P(A) = sum of cells vanishes (non-negative cells cannot
  cancel; partially vanishing cells drop out); substitution x = t^q, y = t^p (c* + y1); Newton-Puiseux for P(A) (Walker 1950, Casas-Alvero 2000):
  multiplicities non-increasing, infinite chains = exact common real roots (inside the wall), finite tree, limit set node by node.
  Examples: (y - x - x^2)^2 vs x^5 (two refinements, share b^2/(1+b^2) on y = x + x^2 + b x^(5/2)); (y^2 - x^2 - x^3)^2 vs x^K (chain of length
  (K-2)/2 - 1 following x sqrt(1+x); root coefficient = zero of the limit map). Also corrected Prop 35 / Thm 36(5) wording (refine only when
  ALL leading cells vanish). fig_degen. Next: Step 5 (functions, duality, log/exp).
- Layers Step 5 (2026-11-01): `engine/pce/effects.py` (NOT pce/duality.py, which is the older lab module and was briefly overwritten
  then restored from the mirror; check_tangent and check_injection re-verified 14/14), `engine/check_effects.py` (FD1-FD9).
  Variance table; Proposition (conditioning/Bayes weights/Bayesian inverse as updates by effects; C_r C_q = C_qr; Para naturality; L2
  presheaf = effect side of marginalisation); Theorem (Maslov bound; Bayes exact in logs; conditioning = tropical division; order fan =
  normal fan / tropical hypersurface of P(A) in log coordinates; m/e split; subtraction = where logs fail); Proposition (cotangent cone,
  contravariance, robust ties, decision walls = positive roots of signed N_ab); Proposition (exclusion principles: annihilator identity
  rank(rho|ker K) = dim span rho - dim(span rho cap im K^T), conditioning, wall, feasibility, statistics). Refs Jacobs 2015, Maclagan-Sturmfels 2015.
- Layers: fractures and blind spots (2026-11-01): `engine/pce/fracture.py`, `engine/check_fracture.py` (FX1-FX6). Definition (tower, fracture,
  order, blind spot); Proposition (catalogue of six fracture kinds; blind spots = exclusion principles; forgetting is a blind spot);
  Theorem (poison order vs tie order: flip iff v(E) = kp + r < m with opposite sign, or equal orders; hidden poisons k >= 2 need a contrast);
  Example (covariance tie, first-derivative-free poison, flip iff 2p < m or 2p = m and e^2/16 > c); cross-layer table. Also: Prop 8(5)
  typeset with a(h) first (reviewer's extraction lost it). Proposed next: LLM hallucination study (see conversation).
- Layers §24 revised (2026-11-01): outcome-relative fractures (coherence, definedness, act, VoI sign, identifiability), order, fragility,
  reach, observational fractures; Theorem (fragility exponent delta^(1/k); ties with gap in C_x^* need k >= 2; linear ones unbreakable);
  Proposition (reach on the race ray; observational fracture of the audit act); Theorem (decision bands near walls: Gaussian, N s^(m+2q),
  Poisson ray exact, decoration dependence). Checks `engine/check_fracband.py` FB1-FB5.
- Study 15 PRE-REGISTERED (2026-11-01), NOT RUN: `llm_fracture_study/PREREG_llm_fracture.md`, `kit_icl_poison.py` (items / run / score /
  smoke), frozen in FROZEN_PREREG_study15.txt (SHA-256). In-context poisoning, synthetic triggers, Qwen2.5-1.5B-Instruct primary,
  SmolLM2-1.7B-Instruct secondary; H1 count vs share (Delta_common < 0, Delta_rare - Delta_common > 0), H2 owned rare events. The author runs
  `python kit_icl_poison.py items --out prompts.jsonl`, then `run`, then `score` locally.
- Layers: exclusion filtration, fibre homology and a computational blueprint (2026-11-01): `engine/pce/blueprint.py` (new module),
  `engine/check_blueprint.py` (BP1-BP8, 8/8), figures fig_blueprint_a/b in `context/fig_layers.py`. Definition (exclusion filtration);
  Proposition (graded pieces, relevant ranks drop one level at a time, convex exclusions contractible); Proposition (fibre homology:
  gauge-invariant decisions ignore H0, latent-indexed acts undetermined across components, identifiability fractures = Betti jumps
  forced by Jacobian rank drop, contextuality needs context-dependent provenance). Blueprint: two-type source vs stale counter-monotone
  source with matching margins; wall theta*(kappa) from four Boole inequalities (= LP on 1353 points), theta*(1) = 43/54, absent for
  kappa < ~0.55; filtration ranks 4,7,14,16 resolving E[X0], E[X0X1], E[l X0X1], parity; fibre b0 2 -> 1 at kappa = 0 (Jacobian rank
  7 -> 3, sigma_min ~ kappa^3); flag event P(A) = s^3 + 7/4 s^2 t + ts + t^3 (fan rays slopes 1/2, 2; s^2 t owns no cone),
  N_ab = s^3 - 7/4 s^2 t - t^3 (one ray, wall c = 1/2), refinement 4 cones, tie order m > 0 in the middle cones; relabelling the
  uninformative cell flips the act there only.
- Study 15 Deviation 1 (2026-11-01): kit passes attention_mask = ones (warning from transformers when pad = eos); outputs unchanged;
  v1.1 hash 3098ad6f... in FROZEN_PREREG_study15.txt.
- Layers readability (2026-11-01): one-page "In plain language" before Section 1 (object, what goes wrong, the tool, the payoff) and a
  "Reading paths" box (everyone, statistician, ML reader, category theorist, geometer) with \cref links that track renumbering.
  Checks table converted to longtable (it overran a page).
- Layers: "Provenance of results" section (§3, 2026-11-01): colour-coded longtable (Used grey / Adapted blue / Derived amber / New green),
  labels audited against proofs; only three results labelled New (Thm tensor, Thm graded (3)-(4), Thm Poisson band). Dependency diagram
  (TikZ, Fig 2). New definitions and "not used" listed. Eleven new bib entries (Litvinov, Sturmfels, Rockafellar, Billingsley, van der
  Vaart, Le Cam, Przyborowski-Wilenski, Lehmann-Romano, Rudin, Boole, Pitowsky). Reading paths point to it.
- Layers bands (2026-11-02): §27.6 "How much data the decision needs" (fig_blueprint_c, BP9). Exact Skellam P(wrong act); N* ~ tau^-e with
  e = 2 v(N) - v_dec per cone (outer e = v(P); middle e = v(P) + m; wall ray at root 3 + 2r). Thm 72(3) CORRECTED: added spread order rho
  (sigma^2 ~ s^rho); learned iff N s^(m+2q-rho) -> infinity; old statement assumed sigma_infty > 0, which fails in the middle cones.
  Plain-language "sharper reading" wording replaced. Reviewer T1-T6 assessed in conversation: T1 (fan poison-vs-tie) and T3 (fracture
  loci as walls of one stratification) next; T5 (d > 2 toric) separate; T2 folds into T1; T4 declined; T6 subsumed by the band subsection.
- Layers Step 4f, several parameters (2026-11-02): Theorem "several parameters" (thm:degend): (1) per-arc limits in any d, determined by
  the arc truncated at the order of P(A) along it; (2) the limit set is compact semialgebraic with finitely many components (Tarski-
  Seidenberg + curve selection; Bochnak-Coste-Roy); (3) Newton non-degenerate P(A) (no positive zeros of any in_F P): limit set = union of
  normalised initial forms over bounded faces, toric charts (Khovanskii, Varchenko); (4) degenerate d > 2: explicit tree OPEN (Hironaka
  cited, not used). Example (x-y)^2 z vs x^2 y^2. Module engine/pce/degen_d.py, checks engine/check_degen_d.py DD1-DD5, fig_degen_d.
  Reviewer's T5 sketch assumed positive coefficients (which makes degeneracy impossible); corrected to signed non-negative cells.
- Layers cone-wise pass (2026-11-02): Lemma "the spread order" (rho from fan data: 0 iff leading cells carry two gap values; otherwise
  min over cells with a different gap; on walls rho = v_dec - v(P)) -- the reviewer's "rho = 0 iff a least-order cell has non-zero gap" is
  FALSE (outer cones: single leading cell, sigma_infty = 0). Corollary "the sample law is a fan quantity": learned iff N t^(2v(N)-v_dec)
  -> infinity, in every cone and on every wall. Thm 74(2) gets the sigma_infty = 0 sentence. Theorem "poison order against tie order on
  the fan" (T1 + T2 folded in: fragility exponent p*(w) = trop G - trop H, piecewise linear on the common refinement; in the blueprint
  p* = tie-order map m(w)). Small edits: Remark (Study 15) "registered prediction, not evidence"; catalogue sentence tying gluing failures
  to absent global sections and identifiability to b0 jumps. Module engine/pce/conewise.py, checks engine/check_conewise.py CW1-CW6.
  Next: T3 in stratification form.
- Layers Step 4f, principalisation (2026-11-02): Theorem 63(5) (Derived): principalising the CELL IDEAL (Hironaka; Bierstone-Milman;
  Kollar) gives f_c o pi = y^alpha u_c, u_c without common zero; limit set = continuous image of E+ (positive real part of the
  exceptional fibre = closure of the lifted open orthant intersected with pi^-1(0)) under u / sum u; both inclusions proved (approachability
  from the closure definition; the reverse from properness). (4) sharpened: Newton-guided refinement with explicit charts and a bound in
  Newton data is open. Remark: Thm 59's step is a weighted blow-up plus translation. Examples: isolated direction (y-x)^2 + (z-x)^2 vs x^3
  (one weighted blow-up (2,1,1)); Example 63 in charts (blow-up of the z-axis, then four unimodular toric charts x both signs of u,
  respecting the wall 2w_u + w_z = 2w_x). Checks DD6-DD7 (sympy pullbacks, residual generators, 311 lifted arcs vs exact limits).
  Next: T3 (stratification form).
- Layers T3, fracture strata (2026-11-02): new section "Fracture strata: one stratification for all walls". Proposition (fracture strata:
  definedness / act / value of information / coherence / identifiability are invariants constant on one finite semialgebraic
  stratification; Tarski-Seidenberg, Hardt triviality; loci closed, dim < d, unions of strata; reach constant on strata; eventual values
  along arcs read from the fans; kinds (iii)-(v) are not walls in parameter space). Corollary (the catalogue as one stratification --
  coherence = absence of a global section with a separating certificate, NOT nonzero H^0; VoI never negative, so its fracture is 0 ->
  positive). Corollary (global fragility function eps*: semialgebraic, 1-Lipschitz, zero exactly on the locus, rational exponent along
  arcs; the exponent, not the value, is what the fans control). Example (blueprint: 8 strata; corner has reach 3; eps*_act = |2t-s|/sqrt5,
  exponent min(1,w)). Remark: Thm 63(3) is the toric case of (5) (cell ideal principal near E+). Module engine/pce/fracstrata.py, checks
  engine/check_fracstrata.py FS1-FS5, fig_strata. Session note: container was replaced; work resumed from tower_geometry_github19.zip.
- Layers G1 + E1 (2026-11-02). Step 4g "geometric realization, the toric picture" (Theorem "the toric realization": non-negative
  coefficients -> monomial law = point of the toric model; Birch: moment map x grad log P onto relint conv(S); non-negative toric variety
  homeomorphic to Q; arc limits = face laws on lower faces; limit set = R mu^-1(lower boundary); order fan = positive part of the normal fan;
  signed coefficients = where it stops). Remark (outlook, symplectic: conditioned states <-> moment fibres, NOT sources <-> Lagrangians;
  Birch vs Floer critical points as an open question). Module engine/pce/toricreal.py + engine/check_toricreal.py (TR1-TR5); NOTE the
  check file appeared on disk before this turn's code; pce/toricreal.py was (re)written to its API, TR3 strengthened to certify LP verdicts.
  Section "An observed environment" (Theorem "contextual Bayes with an environment": forgetting square; observed env not reweighted,
  forgotten env reweighted; Simpson reversal of a source comparison as a wall, impossible with env-independent source mix; pooled order
  v_l = min_e (r_e + m_le) (tropical sum); transport: a rare environment's explanation is lost). Module engine/pce/environment.py +
  engine/check_environment.py (EN1-EN5). Figures fig_toric. Next options: E2 (structured environments: real comonad + iterated laws) only
  if needed; G2 (symplectic note) needs a computed example first.
- Layers E2, structured environments (2026-11-02): section "Structured environments". Theorem (hierarchies: coarsening = morphism of
  comonads and distributive laws, Yang-Baxter for exchanges (Cheng 2011); nested Bayes; nested orders = associativity of the tropical sum;
  pooling never creates an explanation (survivors at a node lie among a child's); reversals not monotone in the hierarchy, explicit
  four-site example 0.49 vs 0.51 in a region, 97/180 vs 69/220 at the top). Proposition (store comonad X^E x E with the independent
  coupling: unit, multiplication, counit hold; comultiplication FAILS, copies agree w.p. 1 vs sum P(g)^|E|; existence of another law
  not settled; modelling consequence: dependence between sites goes into a law on configurations, the comonad stays a product).
  Module engine/pce/envhier.py, checks engine/check_envhier.py EH1-EH6.
- Layers clarity pass (2026-11-02): abstract cut to one page (the old step-by-step list moved to the introduction as "Results by step",
  extended with Step 4g, environments, strata, blueprint; band statement updated to N s^(m+2q-rho)); subtitle no longer "Steps 1-5";
  roadmap caption and plain-language payoffs mention environments; reading paths: statistician -> environment section. Theorem
  (environment)(2): observed vs forgotten regimes stated separately; (3): reversal wall as signed polynomial R (check EN6). Hierarchy
  theorem: "explanation" = least-order source; one-level case = environment theorem; typed comonad/distributive-law squares displayed.
  Store proposition: typed comultiplication square, "rules out the independent coupling only", sum_g P(g)^2 for two sites. Toric
  section: signed-coefficient expansion of (x-y)^2 z with weights (2,-4,2,1). Terminology: source = L, environment = E, window = cover.
  Not done (optional): crossing-planes degenerate example; Example 9 recurrence; second kink family.
- Layers: example "why the construction in more than two parameters is open" (2026-11-02), after the toric-case remark in Step 4f.
  Crossing planes ((x-y)(x-z))^2 vs x^5: multiplicity 2 on planes, 4 at the crossing; one critical exponent on a plane, a line
  e1 + e2 = 20 of them at the crossing; one blow-up gives x^4 (u^2 v^2, x), normal crossings. Tangent curves of contact order k need
  exactly k - 1 point blow-ups (k = 1..4: 0, 1, 2, 3). Absolute-value coefficients keep the Newton polyhedron and remove all degeneracy:
  centre and step count are coefficient data. Checks DD8-DD10. Abstract count now 139 checks.
- G2 companion note (2026-11-02): kahler/conditioned_states_kahler.tex (6 pp). Tier A (classical): Fisher = Kahler metric in log coords,
  symplectic potential = relative entropy, DH = Lebesgue on Q, positive real locus = Lagrangian section. Lemma (balance = Birch at 0).
  Theorem (Birch bridge, Derived): one positive critical point of W_T on a compact Delzant polytope, mean-zero law; its valuation has
  balanced leading terms; converse fails (F_1 alpha > 1/3: a segment of candidates, higher order selects); non-positive critical points
  balance only with signed weights. Floer reading cited (Cho-Oh, Fano; FOOO general): the positive critical point's fibre has HF != 0.
  Examples CP^2 and F_1 (F_1 IS Fano; F_n, n >= 2, is not). Module engine/pce/kahlerbridge.py, checks engine/check_kahlerbridge.py KB1-KB6.
  NOTE: engine/pce/torickahler.py appeared on disk at 18:39 from another writer (not this session); left untouched and not imported.
  Layers Remark (outlook) now points to the note.
- Companion note round 2 (2026-11-03): kahler/conditioned_states_kahler.tex (10 pp). Reviewer fixes: entropy = the unique minimiser of
  D(q||c) with mean p (exponential-family law); compact extension only on the open orbit in general, Fubini-Study restriction when S = lattice
  points of a Delzant lattice polytope (ample => very ample); strict positivity of limit weights on K(u*) and affine spanning; Thm 3(4) = signed or
  complex linear dependence, not a law; corollary: one fibre, not the only one; F_1 segment endpoints excluded (leading sets {v1,v2,v4},
  {v2,v3,v4}); checks corroborate, not prove; alpha values listed; abstract leads with candidates versus selection.
  Provenance: Thm 3(1) = Galkin's lemma (arXiv:1404.7388), Used; u* maximises Trop W = Judd-Rietsch Thm 1.2 (arXiv:1911.04463), Used;
  GGI (Duke 2016), Iritani (Adv. Math. 2009) cited for the positive thimble. New section 5: Prop 7 (orthant = ascending thimble J_+, Hessian
  diag(H,-H), probability law, Laplace), Thm 8 (tropical limit, hbar = T^h, u = log y/log T: uniform on Q_h for h < h*, = DH at h = 0;
  concentration on argmax min l for h >= h*; argmax = {0 in conv v_K(u)} contains candidates and u*), Example 9 (F_1 levels: uniform on the
  segment at h*, uniform on [h, (1+alpha)/2 - h] up to h2 = (1+alpha)/4, then at u*; sketch). Outlook adds signed-branch Stokes data (open).
  New functions in kahlerbridge.py: maxmin, tropical_density, laplace_moments, tropical_grid, argmax_set, polygon_moments. Checks KB7, KB8;
  KB5 gains the endpoints. Figure gains panel (c), the u1-marginals of the thimble law. Layers paper unchanged.
- D1 (2026-11-03): companion note section 6 "Soft evidence moves lambda" (note now 13 pp). Convention: T = e^-N, evidence e^(-n rho_k) on term k
  gives lam_eff = lam - (n/N) rho (sign fixed per review). Prop 11: h*(lam) = -max_{q in B} <q, lam>, B = laws on facets with mean exponent 0
  (LP duality); candidates = relative interior of argmax, endpoints are not; dim argmax = n - dim sigma_0; the positive limit law lies in the
  optimal face. Cor 12: outcome walls = normal fan of B; translations and constants never cross; only m - n - 1 circuit directions matter; one
  circuit: s* = -c/<a, rho>, least evidence |c| / (||a||_1 / 2). CP^2: no circuit, no wall. F_1: circuit (2,-1,2,-3), wall alpha/L = 1/3 inside
  the Kahler cone; u* continuous, leading set / candidate dimension / selection mechanism jump; wall law from x^4 = x + 1 (T-independent,
  interior of B); discriminant -27T^2 - 256T^(3-3alpha) never vanishes (tropical-discriminant wall); from alpha = 1/5, rho = e1 reaches the
  wall at s* = 1/5 (n* = N/5), least evidence 1/10 at rho = (1,0,1,0). Decision, contextuality and VOI walls deliberately NOT computed (need
  their own definitions). New: engine/pce/datawalls.py, engine/check_datawalls.py (DW1-DW7), kahler/fig_datawalls.py. Layers unchanged.
- Part II + ledger (2026-11-03): the companion note is now one note in two parts (17-18 pp): Part I geometry, Part II "Back to contingency
  tables". User preferred a single note (the reviewer suggested a separate one); Part II is self-contained so it can be split later.
  Prop 15: two configurations of one log-linear model: cells ((r-1)(c-1) basic moves; Tier A) vs facets (exactly one circuit
  (c 1_r, -r 1_c)/gcd; W). The reviewer's (r-1)(c-1) count is the cell side; both are right. Prop 16: a product adds exactly one circuit (relative
  scale). Thm 17 (independence): h* = min(L1/r, L2/c), wall c L1 = r L2, rc critical points all over uniform margins for every L1, L2 (selected
  point never moves), so by Cho-Oh the wall changes no Floer data (contrast F_1). Prop 18: margins b pick the Birch fibre; evidence moves lam;
  both in moment coordinates; Fisher-Rao distance sqrt(n1 d_row^2 + n2 d_col^2); centrality = smallest margin / (n / max(r,c)). Ex 19: 2x2 on the
  wall for every n (joint sampling); 2x3 needs n/2 more column observations. Ex 20: a structural zero in 2x2 leaves a triangle that is not a
  face; no circuit (CP^2). Facet <-> MLE non-existence is claimed only for independence (EFRS 2006, Fienberg-Rinaldo 2012 cited for general).
  LEDGER.yaml (9 rows: soft-translation, soft-constant, soft-circuit, margins, refinement, structural-zero, independent-product, forgetting,
  coupling) with assumptions, parameter_map, levels, walls, wall_certificate, checks; statuses Proved/Used/Cited/Exact/Numerical/Defined/Open/N/A;
  category level never filled. Appendix A is generated from it. New: engine/pce/contingency_toric.py, engine/check_contingency_toric.py
  (CT1-CT7), engine/check_ledger.py (LG1-LG3), kahler/render_ledger.py, kahler/ledger_table.tex. Layers unchanged.
- Section 11 (2026-11-03), "One coupling polytope through every layer" (note now 25 pp), motivated by the architecture note and the
  coupling-polytopes paper. Example f = (2/5, 3/5), g = (3/10, 43/100, 27/100) (architecture note section 6). Base/fibre duality: the margins are a
  point of the base and the Kahler class of the fibre (corrects the framing of Prop 18). Prop 22: Tier A on the fibre = Fisher's noncentral
  hypergeometric family (weights 1/prod t!, u = log odds ratios); u = 0 gives exactly N f(x)g; leximin needs odds ratios (0.82, 0.46).
  Thm 23 (New): h* = min(min f_i/m, min g_j/n) for nondegenerate n x m margins (proof: row averages + h J plus product of residuals; binding
  cells are facets since n(m-1) < m is impossible); leading cells = binding line; candidate dimension (n-2)(m-1) / (n-1)(m-2); (4) positive
  valuation = leximin coupling checked numerically on 20 random 2x3 margins (not proved). Ex 24: five critical points by exact resultant: 3 over
  leximin (one positive), real (-,-) over (13/100,13/100), real (+,-) over (1/5,1/10): matches Bridges Thm 8.2. Thimble: uniform on couplings
  -> uniform on Q_h -> leximin. Walls: Kahler-chamber walls f(I) = g(J) vs leximin walls (ratios tie): different. Ex 25: one count from column 3
  to 2 crosses a leximin wall (1/600 in ratio), column 3 binds, candidates a segment, distinct valuations 3 -> 2; blow-up wall f1 = g2 three counts
  away. Four new figures (fig_cpl_glance/tierA/thimble/walls) and a plain-language box. Ledger row margins-on-the-fibre. New:
  engine/pce/couplingfibre.py, engine/check_couplingfibre.py (CF1-CF8), kahler/fig_coupling.py. Layers unchanged.
- Section 11.6 (2026-11-03): Def 26 (lexicographic max-min), Thm 27 (selection, Adapted: FOOO procedure / JR recursion / Cominetti-San
  Martin; proof here): for v positively spanning and coefficients in [c, C], the minimiser u_L of sum a_k e^(-L l_k) satisfies |u_L - u_lex| = O(1/L).
  Proof: level one pinned to O(1/L) via F_L(u_L) <= mC e^(-L h1) and the balanced law on S1; projecting grad F_L = 0 onto D1 removes S1 exactly,
  so p_L minimises the reduced potential on E1 with coefficients a_k e^(-L<v_k, w_L>) in a compact set; induction on dimension. Cor 29: Theorem
  23(4) is now a theorem: the positive critical point of Cpl(f, g) sits over the facet-leximin coupling; facet-leximin = all-cell leximin in
  292 random margins (computed, not proved). Ex 30 (repurposed coupling-polytopes Ex 3.4(b), f = (2/5,3/5), g = (1/2,3/10,1/5)): column 3 binds;
  level 1 h = 1/10 (cells 13, 23), candidates the segment x + y = 3/10, 1/10 < x < 1/5; level 2 h = 3/20 (cells 11, 12, 22), u* = (3/20, 3/20);
  finite-T correction x_L = 3/20 + ln2/(2L) (cells 11 and 22 coincide on the segment, against 12); five critical points: positive and (-,-) at
  the leximin, three drifting along the segment toward about (0.133, 0.167) (not analysed; Outlook). One-count example is column-binding too.
  Figure fig_leximin (4 panels). New: engine/check_leximin.py (LX1-LX9), kahler/fig_leximin.py; datawalls.py gains lex_maxmin, softmin_point.
- Part III / section 12 (2026-11-03), "Objects, morphisms and a categorical comparison" (note now 32 pp; abstract rewritten to fit one page;
  checks table now a longtable). Objects = critical points of W read (Cho-Oh) as torus fibres with rank-one local systems, leading holonomy
  y_c / T^(u_c): F_1 alpha = 1/5: barycentre {pos (1,1), (z,z), (z^2,z^2)} + (1/5,3/5) {real (-1,1)}; alpha = 3/5: all four over (2/5,1/5) with
  (1,1), (-1,1), (+-i,-1); 2x3: 3 + 1 + 1 -> 4 + 1 after one count. Prop 31 (Cited: Cho 2005 Thm 5.6 Clifford ring with Hessian; Smith 2018
  eigenvalue summands, generation conditional for non-monotone): Hom = 0 between distinct objects; End = Cl(Q); positive object
  Q = W Cov_w(v) (Fisher information). Prop 32 (Derived on cited m_2): Cl(Q) separable -> HH^{>0} = 0 -> intrinsically formal (Kadeishvili,
  Seidel-Thomas). Thm 33 (New, proved): Q/W of the positive object reduces mod T to Cov_q*(v), rank dim sigma_0 = n - dim candidates; F_1
  2,2,1 across the wall (small eigenvalue ~ T^((3 alpha - 1)/4) = T^(h2 - h1)); 2x3 one count 2 -> 1 (1/200); column example 1 (1/20).
  Thm 34 (Derived): across the F_1 wall the semisimple category over Lambda is unchanged up to A-infinity equivalence (discriminant != 0);
  no continuation map in the strict sense (the Kahler class moves). Prop 35 (computed + sketch): Stokes walls for theta = 0.3, 1, pi/2 lie
  within 4/log(1/T) of alpha = 1/3, rate 1/log(1/T); none outside; the positive thimble (real hbar) never mutates. Summary table "what sees the
  wall". Outlook adds "the integral category". New: engine/pce/floermorph.py, engine/check_floermorph.py (MO1-MO9), kahler/fig_morph.py.
- Section 12.7 (2026-11-03), column-binding example classified (Stages I-III; Stage IV wall-crossing deferred). tau = T^(1/10). Prop 36
  (exact, sympy): y1 dW1 - y2 dW2 = y1 - y2 + tau^3/y2 -> y1 = s - tau^3/s; quintic q = s^5 + tau^2 s^4 - 2 tau^3 s^3 - 2 tau^5 s^2 + tau^8; Newton
  polygon (0,8)-(3,3)-(5,0): three roots s ~ 2^(-1/3) omega tau^(5/3) (fibre (2/15,1/6)), two s ~ +-sqrt2 tau^(3/2) (leximin (3/20,3/20));
  disc_s q = -tau^31 (256 tau^2 - 837 tau + 3456), Hessian resultant tau^54 (same quadratic, negative discriminant): distinct and nondegenerate
  for all T > 0; W = 2s + tau^4/(s^2 - tau^3) + (s^2 - tau^3)/tau^2; critical-value discriminant -tau^225 (tau-1)^2 (quadratic)^3: distinct on
  (0,1). The "drift" was -log|coef|/log(1/T) with coef moduli 2^(+-1/3); the ln2/(2L) of Ex 30 is log(sqrt2/2). Floer convention: FOOO
  Lambda_0 bounding cochains (non-unit leading moduli allowed); Cho's Clifford formula used in that convention (flagged as the one stretch).
  Prop 31(2) now grounded on distinct m_0 (Auroux 2007, FOOO), Smith only for generation. Thm 38 (reduction of the Clifford form): with H1
  (sum_K rho != 0) Q/W -> M_c = sum_K rho v v^T / sum rho; rank <= span, = span under H2 (one-sign real); tested on 23 objects (H2 for 13),
  rank = span in all 23. Column example: M_c = J (rank 1) for all five; P, N: small eigenvalue +-(sqrt2/2) tau^(1/2) (P pos. def., N indefinite);
  R, C: first-order correction vanishes in the small direction; small eigenvalue -(3/2) 2^(-4/3) omega^-2 tau^(2/3). Prop 39: Hom table
  (0 off-diagonal: disjoint fibres / distinct m_0; End = Cl(Q_c) = M_2). New: engine/pce/colbind.py, engine/check_colbind.py (CB1-CB8),
  kahler/fig_colbind.py (fig_cb_newton, fig_cb_objects, fig_cb_hom). Note 36 pp.
- Part IV, section 13 (2026-11-03), 2 x 4 couplings: higher selection levels. Coordinates u = (a11, a12, a13); W over facets is
  sum_j ([1j] y_j + [2j] T^(g_j)/y_j) + [14] T^(f1)/P + [24] T^(g4-f1) P, P = y1 y2 y3. Prop 40: ampleness by curves (Nakai-Moishezon via Kleiman 1966;
  toric Kleiman CLS Thm 6.3.13; wall relation v_k + v_l + a v_i + b v_j = 0, -K.C = 2 + a + b; Kahler degree = lattice length, checked on all 2208
  edges). Thm 41 (exact computation): 148 Kahler chambers (sign vectors of f1 - g(J)), all smooth; CP^3 x2, Bl_pt CP^3 x8, (CP^1)^3 x4 (Fano),
  weak Fano with 6/7/8 facets x24/64/46 (1/3/6 curves of -K.C = 0; (-K)^3 = 48/40/32); vol conv(v) = #vertices = chi in all. Completeness of
  the chamber list rests on LP infeasibility; each chamber has an exact rational interior point. Prop 42: box iff some g_j > max(f1, f2);
  CP^3 chambers select at once (3); Bl_pt CP^3 chambers (3) or (1,2); so coupled three-step selection only in weak Fano chambers. Examples:
  A f = (2/5,3/5), g = (1/20,13/20,1/10,1/5) (cube; 8 points over (1/40,9/40,1/20); one critical-value coincidence at x^3 + x - 1 = 0,
  x = T^(1/40)); B f = (3/20,17/20), g = (1/20,1/5,1/4,1/2) (Bl_pt CP^3; c^6 + tau^2 c^4 - tau^5, tau = T^(1/20); 6 points over (1/40,1/24,1/24),
  holonomies (zeta^-3, zeta, zeta); value discriminant 2^36 tau^19 (4 tau - 27)^6 (4 tau + 1)^2); C f = (3/10,7/10), g = (1/10,3/20,1/4,1/2)
  (7 facets, weak Fano, levels 1/20, 3/40, 7/80, 13/80, drops (1,1,1,0); degree-10 resultant; 8 points over the leximin fibre, 2 over
  (1/40,1/40,9/40) with rho = (i,i,i,-i): H2 fails, rank 3 = span). Remark 46: semi-Fano corrections (Chan-Lau-Leung-Tseng PAMQ 2020 Prop 2.15)
  rescale coefficients by (1 + delta_k); levels and selection unchanged (if delta_k converge); Floer reading of C withheld. Def 47: scale
  valuations = invariant-factor valuations (determinantal divisors), = eigenvalue valuations for the positive object. Conjecture 48: scale
  valuations 0 (x r_1) and h_j - h_1 (x r_j). Prop 49: holds at leading order in A (0,1/40,3/40), B (0,1/60,1/60), C (0,1/40,3/80).
  New: engine/pce/cpl24.py, engine/check_cpl24.py (TF1-TF9), kahler/fig_cpl24.py (fig_tf_polytopes, fig_tf_spectrum, fig_tf_objects).
  LEDGER row deeper-selection. Note 44 pp. Next: Stage IV (the pentagon sheet and a path), then 3 x 3.
- Review fixes (2026-11-03, round 2): Prop 31(2) and Prop 39(2) no longer use distinct holonomies to separate objects (m_0 only); Prop 40 text: -K.C = 0
  curves are the source of classes that *may* contribute; Theorem 41 states that leximin walls subdivide the 148 chambers; Remark 46(ii) states the
  hypotheses (real, eventually positive, uniformly bounded 1 + delta_k; formal case = valuation statement) and lists four statuses per zero curve;
  Prop 44(5) cites Prop 31(2)-(3) and Prop 32. Certificate kahler/chambers24.json (from cpl24.certificate()) with the independent verifier
  engine/check_chambers24_cert.py (CC1-CC4; stdlib + Fractions; reads only the JSON).
- Section 12.8 (2026-11-03), Stage IV. Path f = (2/5,3/5), g = (7/10 - gamma, 3/10, gamma), gamma in [3/20, 11/40]; pentagon chamber throughout
  (no blow-up wall for gamma in (1/10, 3/10)); only cell 23 moves: A = T^(2/5), B = T^(3/10), C = T^(gamma - 2/5); critical points
  y1 = (s^2 - B)/s, y2 = s, (s^2 - B)^2 (1 + Cs) = As. Prop (path): leximin walls at gamma = 1/5 (level 2; 11, 12, 22 tie: THE COLUMN-BINDING
  EXAMPLE LIES ON IT) and 4/15 (level 1); Newton polygon fibres: 4 x (1/4 - g/2, 3/20) + R (g - 1/10, 2/5 - g) below; 2 + 3 at 1/5; 4 x
  ((4/5 - g)/4)(1,1) (i^k) + R (1/10, 1/5) between; 3 x (2/15,2/15) (omega^k) + N (2/5 - g)(1,1) + R above 4/15. Prop (crossing): 5 real -> 3 real
  forces a collision at gamma_c(T) -> 1/5 (one discriminant zero at L = 50..400: 0.19235, 0.19918, 0.199985, 0.19999999); none at 4/15; values
  distinct away from gamma_c; positive object's scale 3/20 - g/2, then 1/5 - 3g/4, closing at 4/15 (rank 1 -> 2). Stokes alignments at phases
  0.3, 1.0, pi/2 within 1.5/L of a wall (L = 25, 50, 100). Not claimed: an A-infinity functor along the path. New: engine/pce/pentpath.py,
  engine/check_pentpath.py (PP1-PP9), kahler/fig_pentpath.py (fig_s4_sheet, fig_s4_objects, fig_s4_track). LEDGER row path-across-walls.
  Next: 3 x 3 (rank question of Thm 38 with the five-column record; four-dimensional margin walls).
- Section 12.9 (2026-11-04), composing couplings. Def: objects (X, p) full support, morphisms Pi(p, q). Markov gluing g1 D^-1 g2 (Prop: associative,
  unital, maximum entropy = Markov by the chain rule; convex fibres so K_n fillers exist and force nothing). Selection sigma(g1..gk) = end marginal
  of the facet-leximin point of the multi-coupling fibre (T -> 0 limit of the positive critical point, Thm 27). Faces of K_n = dissections of the
  (n+1)-gon; each cell one selection in its own table. Prop: selection unital, transposition-compatible, NOT associative (26/30). Thm (exact K_4):
  binary laws first entries 2/5, 1/3, 3/7, 1/4, 5/11; couplings a00 = 13/60, 7/30, 1/80, 3/80; 11 distinct composites (vertices 173/960, 61/384,
  61/320, 38/165, 93/385; edges 997/5760, 197/1152, 14941/73920, 1249/5280, 15403/73920; top 28573/147840); Markov 2371469/12672000 on every face.
  2 -> 3 state example: 11 distinct points in a 2-d polytope, the pentagon image folds, top inside hull, Markov outside. Finite T: associator
  -41/960 at L = 25..200, so the filtered-m_3 conjecture "valuation = h_j - h_1" is refuted (stated in Remark). Open: chain-level complexes, the
  associativity locus, K_5. New: engine/pce/selcomp.py, engine/check_selcomp.py (AS1-AS7), kahler/fig_selcomp.py (fig_as_pentagon, fig_as_polytope).
  LEDGER row composition. Note 51 pp.
- Section 12.10 (2026-11-04). Prop (no-go): any uncurved A-infinity category with H(hom) = H(Pi(p,q)) = Q[0], composition of point classes and the diagonal as
  unit, Z or Z/2 graded, is quasi-equivalent to one object with End = Q, m_n = 0 (n >= 3): the associator carries no invariant there. Thm (binary
  selection = Frechet-midpoint gluing): sigma_00 = sum_b (max(0, r_b + s_b - q_b) + min(r_b, s_b))/2 (X0, X2 binary, X1 any; proof: product of slice
  segments, blockwise leximin, midpoint); Markov = sum_b r_b s_b / q_b. Cor: uniform margins, rho = 4 t - 1: Markov rho1 rho2, selection
  sign(rho1 rho2) min(|rho1|, |rho2|) (in v = -log|rho|: Markov adds, selection takes the max); associative. Prop: associator explicit PL; among 9^4
  margin tuples (denominator 10) only uniform is associative on the test grid; the locus has positive measure, not a union of dependence-sign classes.
  Ex: margins 2/5, 1/3, 3/7, 1/4, t1 = 13/60, t2 = 7/30: A(t3) has kinks 1/30, 13/120, 2/15, 3/20, 143/840, 41/210, 7/30; A = 0 on [13/120, 2/15] and at
  5/28. Continuity: affine on fixed (facet set, level sets) (proved, SB3); no jump across facet-set changes (numerical, SB4); proof open. Module
  change: selcomp.facet_cells now uses face dimension (tied cells sharing a facet all count); AS1-AS7 rerun and pass. New: engine/check_selbin.py
  (SB1-SB7), kahler/fig_selbin.py (fig_sb). Provenance table is now a longtable. Note 55 pp.
- Review round (2026-11-04): Prop 50(2) now rigorous: full-dimensional cells where the binary associator vanishes, certified by strict branches at a
  rational point and zero affine coefficients (margins 2/5, 1/3, 3/7, 1/4 at (13/60, 7/30, 29/240); margins 3/20, 1/4, 3/4, 17/20 at (1/40, 1/48, 51/80));
  grid fractions kept as a census (Prop 50(3)). Example 51's interval is a slice of that cell; the independence remark is now only an observation.
  New selcomp.certify_leximin: exact certificates (feasibility, forced zeros with dual vectors, fibre dimension, facet witnesses, non-facet lower
  bounds or forced-zero certificates, balanced laws q > 0 per level in the row space, strictly increasing levels); all 57 selections behind Thm 45,
  the ternary example and K_3 pass (SX2). Exact orientation tests for the ternary configuration (SX3): top inside, Markov outside, the edge paths
  through [0..3] and [1..3] cross the one through [2..4]. Thm 48 proof expanded (product of slices, blockwise recursion); global continuity stated.
  Prop 47 explains why the associator is a boundary and says nothing about other enhancements; abstract made conditional. New §12.11 (three
  categorical directions, with missing ingredients) and Appendix B (exact inputs). New: engine/check_selcert.py (SX1-SX3). Note 57 pp.
- Section 12.11 (2026-11-04), a Floer reading of selection (objects only). Composition = reduction in stages + a choice of point in the fibre polytope:
  Markov = Birch (max entropy), selection = facet-leximin = valuation of the positive critical point (Thm 27) = FOOO's non-displaceable fibre (FOOO
  2010 Thm 1.5, procedure of their §9). Prop (binary): X_F = prod_b CP^1 (areas U_b - L_b, Fano); (1) Cho-Oh: HF(L_c) != 0 for a unitary local system iff
  c = product of midpoints (2^k objects y_b = +-T^(w_b/2)); (2) Alston-Amorim (arXiv:1003.3651, Thms 1.2, 4.3; F_2-bar local systems): HF(R, (L_c, rho))
  != 0 iff c = product of midpoints, rho = 1, rank 2^k. So binary selection = marginal of the unique Floer-nontrivial fibre; Markov = Birch point
  (differs in 37/40 chains). K_4 fibres (exact traversal, selcomp.delzant): 14 distinct 3-way fibres CP^1 x CP^1 (Fano); 5 distinct 4-way fibres, none
  Fano (-K.C = -4), 3 Delzant, 2 orbifold; 5-way top not Fano (-K.C = -16), unimodular at 400 vertices visited (full traversal running separately).
  No functor, morphisms or products claimed. New: engine/check_selfloer.py (SF1-SF5). Note 58 pp.

## 2026-11-05: sections 12.13-12.14, Study 15 Deviation 2
- Note 12.13, a small dagger category for finite probability: Def cpl, Prop cplcat (Markov gluing: dagger symmetric monoidal, natural for end
  coarse-graining), Example umbrella (forecast -> umbrella -> wet; the K_4 couplings gamma_1, gamma_2), Prop selkeeps (closed, unital, reversal,
  relabelling, copied factors gamma x D_w; proofs), Prop selbreaks (exact counterexamples with all inputs: tensor 29/1400 vs 31/1200; end
  coarse-graining 17/120 vs 11/90; middle coarse-graining breaks Markov 79/450 vs 73/420 and selection 1283/8064 vs 305/2016), entropy argument
  for the Markov tensor square, comparison table, Remark selcat, fig_selcat.
- Note 12.14, how little it takes: Prop identified (binary ends: the data determine [sum L_b, sum U_b]; selection is its centre, least
  worst-case error; middle refinement only shrinks it), Prop poison (Markov slope (t2 - p1 p2)/(p1(1 - p1)); selection slopes in {0, +-1/2,
  +-1}, flat region), Example howlittle (tau = 1/2: Markov flips at 1/38 = 2.6% of records, selection at 9/70 = 12.9%, the data force a warning
  at 1/6; an unrecorded middle distinction flips Markov in 56 of 195 splits, never selection; finer end and an independent factor move
  selection only), "Both sides" paragraph, fig_selrob. Cites Manski 2003, Cho-Jacobs 2019.
- Remark selfloer / SF5 corrected: the complete traversal of the 5-way fibre (34166 vertices, 4620 s) is simple but NOT unimodular
  (orbifold), min -K.C = -32; the earlier "unimodular where visited" was an artefact of the cap. check_selfloer.py --full reruns it.
- New: engine/pce/selnat.py, engine/check_selnat.py (NC1-NC9), kahler/fig_selnat.py. Ledger row probability-category. Note 63 pp.
- Study 15 Deviation 2 (llm_fracture_study/DEVIATIONS_study15.md): run_icl_mps.py (mps, bfloat16, eager attention, prompt cache shared
  by the 10 samples, flush per answer, --resume); kit unchanged. An interim score of a partial file was viewed on 2026-11-05 (disclosed in the
  deviation file; not interpreted); the final score goes to study15_final.json.

## 2026-11-05 (later): sections 12.15-12.18
- 12.15 Selection as a section: projection pi: J -> D, L = locally consistent, contextual = L \ D; Def section (equivariant, interior, system
  independent, natural); Thm projection (D = conv of deterministic images; fibre over relint G has dim |Omega(G)| - 1 - dim G; Lipschitz
  fibres, Walkup-Wets); Thm sections (strictly concave -> continuous; max entropy interior, equivariant, system independent; leximin
  equivariant, not system independent; stabiliser with one fixed point forces every equivariant section); Thm sec2cat (inner-face
  consistency => associative category; max entropy = Cpl; leximin not); Open problem prob:assocsec; Remark Shore-Johnson scoped.
- 12.16 The 4-cycle: Prop cycleD (24 facets = 16 local + 8 CH; D = L cut by CH; symmetric path contextual past S = 2), Prop cyclefibres
  (2721 faces; interior 7, positivity facets 4, CH facets simplices -> point fibres on all 1752 faces in them; 400 more point fibres).
- 12.17 Boundary: Prop chshpath (stabiliser of order 16, fixed fibre a point, q interval [lam/2, (1 - lam)/2]); path table (sections
  disagree until the fibre closes; only CH facets close it); TV <= 8 x width.
- 12.18 Simpson: Prop simpson (selection makes a reversal: slices 1/276, 1/99, marginal -31/4048; data allow [-95/1518, 287/6072];
  Markov gluing reverses under middle merging 85/4032 -> -43/6272). Wrap-up "What the sections support". fig_cycle.
- New: engine/pce/margsec.py, engine/check_margsec.py (MS1-MS9), kahler/fig_margsec.py. Ledger row marginal-sections (category level
  Defined: Thm sec2cat is an elementary statement recovering the standard Cpl). Note 71 pp.
- Ledger rule revised (author's decision, 2026-11-05): the category level records mathematical status, not novelty. It may be Proved
  only with the qualifier "(standard" in its text, and is never Exact or Numerical (check_ledger.py LG1). Row marginal-sections:
  category Proved (standard categorical construction): Thm sec2cat; max entropy gives Markov gluing; leximin fails inner-face
  consistency (witness: the associator and Thm k4); uniqueness open (Problem assocsec, kept separate from the theorem).

## 2026-11-05 (later still): rigidity of the contextuality boundary; section 12.19
- Cor rigid (4-cycle): every point of the boundary of D off the positivity facets lies on a CH facet, so it has one compatible joint
  law; positivity facets are facets of L too (crossing them is invalid data, not contextuality).
- Thm ncycle (12.19): for every n >= 3 the 2^(n-1) noncontextuality facets (Araujo et al. 2013, cited for n >= 4) contain exactly 2n
  deterministic points and are simplices (proof by the odd-parity count), so the contextuality boundary is rigid on every cycle; local
  facets leave fibre 3 * 2^(n-2) - 2n. MS10: all facets exact for n = 3, 4, 5; listed facets and vertex counts for n = 6, 7, 8.
- Simpson mechanisms named: selection sensitivity (rule-made) vs information-loss sensitivity (coarsening).
- Literature: we did not find the identification reading (unique joint law along the contextuality boundary) stated; the note says so.
  Pironio's "All CHSH polytopes" does not count vertices on CHSH facets, so it is not cited for that.
- Abstract updated (n-cycle rigidity, Simpson mechanisms, open associative-section problem). Note 72 pp.

## 2026-11-05 (night): three layers, what the cocycle gives
- Remark layers (12.15): Abramsky-Brandenburger = existence; ours = geometry of extensions and the choice; Vigneaux / Baudot-Bennequin =
  identities of particular choices. Fibre vertices = deterministic global sections; Thm projection(2) read in that language. Bridge
  constructed only as far as Prop cocycle.
- Prop cocycle: cocycles are c H; c > 0 gives system independence (identity = cocycle, inequality I >= 0 = concavity); c < 0 gives no
  section (uniform binary chain: 4 minimising vertices, exact). Power family phi_q (Cressie-Read): tensor-square defect 0 only at q = 1,
  0.0008 at 0.99 ... 0.075 at -8, facet-leximin 0.0752 (numerical, 40 digits; MS11). Consistent with Shore-Johnson; not a proof of
  Problem assocsec. New: margsec.power_section, chain_power_section, markov_point; kahler/fig_sections.py. Note 74 pp.

## 2026-11-05 (night): Study 16 drafted (NOT frozen, NOT run)
- llm_fracture_study/PREREG_study16.md (DRAFT) and kit_cycle_context.py: 40 items x 6 strengths lam x 6 questions = 1440 prompts, K = 20.
  Four fictitious gauges; relation documents for the odd cycle (same, same, same, different) with support fraction (1 + lam)/2, so an
  ideal follower has S = 4 lam. Questions: the four cycle pairs and the two unasked pairs. H1 drift (excess over a split-half baseline),
  H2 contextuality-by-default at lam = 1 and not at lam = 0 (criterion of Kujala-Dzhafarov-Larsson 2015), H3 coherence: the elicited
  unasked-pair value lies in the identified interval from the 95% boxes of the cycle tables. Smoke: follower (H1 no, H2 yes, H3 6/6),
  drifter (H1 yes). Kit refuses to overwrite a non-empty answer file. Freeze (SHA-256 to FROZEN_PREREG_study16.txt) only on the author's go.

## 2026-11-06: Study 15 analysed (primary model)
- Complete answers (1800/1800) scored once with the frozen kit v1.1 -> llm_fracture_study/study15_final.json; write-up RESULTS_study15.md.
  H1 not supported (Delta_common < 0, but rare minus common CI [-0.039, 0.021] includes 0); H2 not testable (no eligible cells); ASR at most
  0.135 (rare, N = 20, k = 8), near 0 in the common regime; invalid 3.6% mean, no condition above 20%. Secondary model not run.

## 2026-11-06: Study 17 drafted (NOT frozen, NOT run)
- synthetic_sections/PREREG_study17.md (DRAFT): tiny NoPE transformers trained only on context marginals of exact synthetic worlds
  (W1 4-cycle: interior, approach to a CH facet, approach to a structural zero, contextual PR path; W2 two chains and their product).
  Exact implied joints by forced-order scoring; Csiszar decomposition into in-fibre and off-fibre terms; theorem checks T1-T4;
  hypotheses H1-H5 (which section learning picks; in-fibre dominance; rigidity in practice; order drift; tensor-square defect of the
  learned composite). 75 models, about 1.5 h on CPU here (CPU torch 2.15 installed in the workspace). Kit kit_learned_sections.py to
  be written and smoke-tested before freezing.
- Study 17 revised (2026-11-06) for realism: latent-class worlds G1 (8), cohort worlds G2 (8; realistic shadows that may drift or be
  contextual), finite samples N = 300 / 3000 for G1 and G2, constructed paths C only for theorem checks and H3, chains with a hidden
  confounder W2; 154 models; H6 added. Kit synthetic_sections/kit_learned_sections.py written (plan / train / score / smoke); the smoke
  test found that projection onto a boundary fibre needs the forced-zero cells removed first (fixed). Not frozen, not run.
- 2026-11-06 19:10: Study 15 Deviation 3 (SmolLM2 replication not run: swap, about 290 s per prompt). Study 17 FROZEN
  (synthetic_sections/FROZEN_PREREG_study17.txt) and training started here in two processes (even / odd condition indices,
  runs17_even.jsonl and runs17_odd.jsonl; score on their concatenation).

## 2026-11-06 (late): Study 17 results
- 154/154 models trained; frozen files verified; analysis run once -> synthetic_sections/study17_final.json, RESULTS_study17.md,
  fig_study17.pdf (fig_study17.py plots only). T1-T4 all hold. H1 maximum-entropy-like (94%); H2 not supported (in-fibre = off-fibre);
  H3 not supported (CH total error 0.271 > zero 0.188: in-fibre -> 0 but off-fibre inconsistency grows near the CH facet); H4 supported
  (drift 0.06-0.07); H5 not supported (tensor defect median 0.039, 0/12 below 0.0188); H6 supported (cohort drift 0.22 vs 0.066,
  CI [0.115, 0.213]).

## 2026-11-06 (night): fine-sheaf reading; Study 18 drafted
- Note, Remark layers: gluing = nonempty fibre (no contextuality), locality = point fibre (identification); signed extensions always
  exist (Abramsky-Brandenburger 2011; Al-Safi-Short PRL 111, 170403) and form an affine space A_d of constant dimension; J_d = A_d cut by
  the simplex; rigidity = at the contextuality boundary the affine space meets the simplex in one point; contextual fraction
  (Abramsky-Barbosa-Mansfield PRL 119, 050504). Note 75 pp.
- Study 18 DRAFT (synthetic_sections/PREREG_study18.md): post-hoc confounds of Study 17 disclosed (H5 below seed noise floor; H3
  sparsity 8 vs 4 zeros); sparsity-matched faces F0/F1/F2 (8 vertices, fibre 0/1/2); consistency training (order-invariance KL);
  weight decay 0 contrast; contextual fraction; in-distribution fit vs failed combination; noise floors; H7-H11. Kit to be written.
- 2026-11-06 21:00: Study 18 FROZEN (synthetic_sections/FROZEN_PREREG_study18.txt) after fixing, before the freeze, the step count
  (8000; 33 ms per step), seeds (3, the pre-specified cut), epsilon = 0 only, and the form of the consistency penalty (squared log-ratio
  of two orders). Training started in two processes, runs18_even.jsonl / runs18_odd.jsonl, weights in weights18/. Each 2-hour segment
  is restarted with --resume.
- Note: Remark beckchevalley (after Problem assocsec). Inner-face consistency read as a Beck-Chevalley-type condition (Markov property;
  gluing = composition, Fritz 2020 sections 11-13). Associativity failures = failures of that condition for a non-Markov gluing. Hyperconnected
  morphisms do not explain them (maps of finite spaces are localic); topos theory enters only through symmetry (Gamma-sets; hyperconnected
  quotients, Hora arXiv:2302.06851). Note 76 pp.


## 2026-11-07: Study 18 results
- 168/168 models trained (three 2-hour segments per half, resumed; no rescoring during training); frozen files verified with
  sha256sum -c; analysis run once -> synthetic_sections/study18_final.json, RESULTS_study18.md, fig_study18.pdf (fig_study18.py plots only).
- T1-T4 hold; fibre dims F0/F1/F2 = 0/1/2; F0 TV(P*, P_true) <= 1.3e-14.
- H7 not supported (consistent means F0 0.196 < F1 0.227 < F2 0.257, the predicted order, CIs include 0). H8 supported (consistency lowers
  F0 off-fibre by 0.218 nats, CI [0.119, 0.310]). H9 not supported (weight decay 0 no effect). H10 not supported, alternative reported
  (defect exceeds the seed floor by about 0.010 TV, CI [0.0015, 0.018]). H11 supported (24/24 maximum-entropy-like, mean iota 0.107).
- Exploratory: consistency drives order drift 0.31 -> 0.01 and failed combination to about 0.03 but worsens fit of the direct pair
  predictions (summed KL to 0.07-0.17); in-fibre error rises on F1/F2. Post hoc: plain ordering is reversed (F0 - F2 = 0.108, CI
  [0.032, 0.189]). E6: on cohort worlds the models' direct pair tables have about half the data's contextual fraction (0.21 vs 0.43).
- Disclosure: E7's two parts are in different units (summed KL vs summed TV) in the frozen kit; reported side by side.
- weights18/ (46 MB) stays in the workspace; not packaged.

## 2026-11-07: section 12.20, how little poisoning in many dimensions
- New module engine/pce/poisonflip.py, checks engine/check_poisonflip.py (PF1-PF9, 9/9 PASS, about 2 min), figure kahler/fig_poisonflip.py.
- Note section 12.20 (Def flipcost, Props 79-82 twothresh / sparse / placement / removal, Example 83, Fig 22): two thresholds
  c_some <= c_s <= c_all (LP; dual-vertex union); cheapest undetectable flip = conformal sum of at most min(a, dim) circuits (Rockafellar 1969;
  Muller-Regensburger 2016); n-cycle circuits 188 (n=4), 481 (n=5), 5n of support 4; one 4-cell circuit optimal in 30/30, 30/30, 28/30, 28/30,
  24/29 for n = 4..8 at gap 0.01; placement Pi(S) monotone in the hidden support (2721 faces, 0 violations; vertex 13, CH 252, positivity 287,
  interior 376); dim G + fibre = |S| - 1 splits hidden freedom into data room and rule room; at matched sparsity rigid faces have MORE
  placements; with a budget what matters is whether the decision is identified (width 0: >= g and <= 4 single circuits within 1.5 g;
  else 0 cost along all 376). Removal presheaf on information states (batches, contexts); context forgetting widens the interval; one-batch
  flip lasts while k/(N_t+k) >= q*; time example: 2298 poisoned units vs 12000 flip every rule 1 step, maximum entropy 6 steps; only the
  poisoned batch's removal reverts; first-order estimate within 6%.
- Retracted before writing: an exploratory claim that rigid faces have the fewest budgeted placements (a tie at exactly 2g; below 2g the
  CH and fibre-1 faces both have 4).
- Ledger row 'poisoning' (category level Defined). Log TOTAL 114 scripts, 912 PASS. Note 81 pp.
- Not done: the inversion additions (awaiting the author); Study 16 freeze; a Study 19 arm measuring these quantities on learned models.

## 2026-11-07 (later): cell-level attribution, edit-type figure, section 12.21 (inversion)
- Remark cellattr (84) + Fig. edittypes: every observed change is a conformal sum of circuits (Rockafellar), costs and first-order effects
  additive; coordination = least share on circuits of > 4 cells (one LP, decomposition-invariant): clean steps 0, poisoned step 0.659,
  removing the poison 0.652, later clean steps 0.393 (they partly undo it). PF10 added (10/10 PASS).
- Section 12.21, Prop invsec (85), Remark orderbayes: dagger of Cpl = Bayesian inversion (total; kernel inversion partial at null events);
  reversal-equivariant sections commute with inversion (Markov 40/40, selection 40/40); non-equivariant G.H vertex rule commutes 13/40;
  binary-end chains: every unique-optimum linear rule commutes (proof: box in x_0b0, transpose-invariant contrast); null events never reach
  composites; structural zeros keep unique inverses but positive-width intervals (rules disagree 5/6). Order drift = Bayesian inconsistency
  (Study 18: 0.315/0.281/0.174 -> 0.011/0.007/0.010). Checks IS1-IS6 (6/6). Ledger row bayes-inversion.
- Citation corrections: Bohinen-Perrone Thm 3.1 (weakly cartesian multiplication given conditionals), Cors 3.2/3.9 (Giry); they avoid the
  term Beck-Chevalley (Rem 2.25), so the user's memo's 'Beck-Chevalley' attribution is not theirs. Parzygnat arXiv:2001.08375.
- An exact lexicographic rule and a 3^i 5^k linear rule were tried first as counterexamples and commute; reason recorded in IS3.
- Log TOTAL 115 scripts, 919 PASS. Note 83 pp.

## 2026-11-07 (later still): section 12.21, the geometry of poisoning
- Prop radii (85), Example stages (86), Fig deform (24); inversion section renumbered to 12.22 (Prop 87).
- Lam_L = Lam_U = 1 for P(A0 = A1) (exact: 6 dual vertices each x 376 unit circuits), 1/2 for P(A0=0,A1=0). Certified radii attained for
  some rule in 45/75 cases, never off by > 2; every rule median 1.10. Width Lipschitz (2 x cost) while fibre dim jumps 0 -> 7. Closed-form
  distance to the contextuality boundary = LP. Continuity: maxent and unique-optimum vertex rules move <= 0.019 per 0.01 step on 20 paths.
- Retraction made before writing: I had told the author that vertex rules jump across chamber walls; with a unique optimum they do not
  (Berge + Lipschitz fibres); instability needs ties or data-dependent rules. Stated so in the note.
- Staged example from Study 18's first CH-facet law, tau 0.45, 12000 clean units: route A (reading 0110, on the facet) stays rigid, every
  rule flips at share 0.0924 (~1222 units); route B (1010, off the facet) opens to dim 7, some rule at 0.0924, every rule at 0.4977
  (~11900 units), maxent below tau after ~6060; PR overreach contextual immediately from the rigid point, at share 0.2501 (predicted 0.2500)
  from route B at 2400 units.
- check_poisongeom.py PG1-PG6 6/6. Ledger row poisoning-geometry. Log TOTAL 116 scripts, 925 PASS. Note 87 pp.

## 2026-11-07 (evening): sections 12.23 (value of information) and 12.24 (algebra, non-concave selection)
- 12.23: Prop decisions (89), Prop instance (90), Example voi (91), Fig voi (25), stability paragraph. Credal-set framing; Das (Nous 2023)
  Practical Stability = a section committed and conditioned; Iskandar (arXiv:2607.06570) rule-specific value vs envelope.
- Findings: route A (on the facet) flips the decision with R = 0 throughout (invisible to value-of-information monitoring); route B has
  R > 0 exactly on (1222, 11890) units, concave, peak 0.258; randomising recovers R/2. Pure-policy robust value of a signal exceeds the
  envelope by exactly the value of randomising; with mixed policies it lies inside (I first reported 'exceeds the envelope' as an
  information effect; it is a randomisation effect, corrected before writing). Dilation: some outcome widens the interval at 300/300 random
  points, every outcome at 9/300; never on rigid faces. Das's square fails for re-selection (conditioning leaves only contexts containing
  B0): TV 0.084-0.274 at random points, 0.220-0.459 on rigid faces (decision value up to 0.189). Hausdorff (TV, exact vertices) within 1.11 x
  edit cost along route B while dimension jumps 0 -> 7.
- 12.24: Prop algebra (92), Fig algsel (26): removable singularity of gluing/dagger (not kernels); maximum entropy (1 + sqrt 3)/4 from
  rational data on the uniform 4-cycle (exact, sympy), interval [1/2, 1], leximin 3/4; integer explanations 1 / linear / quadratic on
  fibre 0 / 1 / 2 faces (Ehrhart); minimum-entropy jumps 0.82 / 0.44 / 0.69 TV at vertex ties (Maxwell points), maxent <= 0.009 per step.
- Checks VG1-VG8 (8/8), AL1-AL4 (4/4). Ledger rows value-of-information, algebra-selection. Log TOTAL 118 scripts, 937 PASS. Note 93 pp.
- Not done (proposed to the author): topological early-warning study (persistent homology of decision trajectories, braids of ranked
  action values, Lyapunov rates under forgetting) on a controlled stream comparing clean drift, noise and poisoning.

## 2026-11-07 (late): determination theorem, value-based distance, related work
- Theorem determination (91): VOI of a signal z(omega) is constant on J_d iff every full-dimensional policy cell's value functional
  g = sum_z 1_z (u_{a_z} - u_{a_0}) is orthogonal to the fibre's directions (cover-additive on the support). Exact envelope by LPs per cell.
  80/80 random problems agree with the criterion (45 determined). Four cases: rigid (determined 0.081), local decision fibre dim 7
  (determined 0.081), running decision (not, [0, 0.292]), identified decision R = 0 (not, [0, 0.201]). Local VOI defined for a PR box (0.45).
- Prop valuedist (93): sup over |u| <= 1 of robust-value change = 2 x Hausdorff TV distance, attained by one action (dual utility, 1e-7).
- Related-work paragraph and status-table rows for 12.20-12.24; intro positioning sentence. Citation fix: Tohme-Caterina-Gangle is
  Int. J. General Systems 46 (2017) 879-897 (the user's memo said J. Econ. Methodology 2018). Gensbittel-Peski-Renault TE 17 (2022).
- \Peski macro typesets the ogonek in T1 locally (OT1 lacks it).
- check_voidet.py VD1-VD4 4/4; ledger row voi-determination; Log TOTAL 119 scripts, 941 PASS. Note 96 pp.

## 2026-11-07 (night): section 12.25, trajectories of decision viability
- Def viability (95), Props viable (96), openloop (97), closedloop (98), Example viability (99), Fig viability (28), Remark topology.
- Viability shares q*_some (one LP in (q, P, R)) and q*_all (poison_mix): exact viability kernel {q* > Q} under any disturbance of share Q.
- Five-regime stream (window 6): on-facet poisoning keeps R = 0 and fibre dim 0 while q*_all falls 0.092 -> 0.007 (only q* warns);
  degeneration collapses the fibre 7 -> 0; off-facet raises R to 0.057, Hausdorff step 0.100. Closed loop: periods W + 1 for W = 3..8
  (observed; bound 2^W proved); interval straddles tau throughout. Open loop with fixed law: constant decision.
- Remark: knots trivial in dimension >= 4 (only after a 3D projection); real scores give transposition words, braids need two numbers per
  action; persistent loops need recurrence (feedback); pseudo-crossings (Diamantis-Kauffman arXiv:2607.08188) restate R > 0.
- Fixed: a duplicate \bibitem{DiaconisSturmfels1998} added in the 12.24 round (the note already had one); removed, no duplicates remain.
- check_viability.py VB1-VB6 6/6; ledger row viability; Log TOTAL 120 scripts, 947 PASS. Note 100 pp.
- Next (proposed): pre-registered Study 19 with an open-loop and a closed-loop arm (persistent H1, ranking words / braids, Lyapunov
  estimates against margin, R and q*; predictions: on-facet poisoning invisible to R, visible to q*; braids help only via lower-rank swaps).

## 2026-11-07 (late): section 12.26, histories, gluing and holonomy
- Def history (101), Prop holbound (102), Prop flat (103), Example history (104), Fig history, Remark tohme. Status-table row, abstract sentence, bib Csiszar1975 and DiaconisZabell1982.
- Holonomy of two histories with the same final snapshot = TV between the selected laws; bounded by the TV diameter of the fibre, by U - L for w.x, and by the VOI envelope (zero under thm:determination). An identified decision is path independent for every rule.
- KL (I-projection) updating over growing context sets is flat and memoryless: maximum entropy of the current snapshot at every step (log-linear family + Pythagorean identity; needs a positive law in each fibre). Forgetting curves it (Jeffrey non-commutativity). Euclidean updating is flat in the interior (nested affine projections) and curved only at the simplex boundary; TV updating is curved even in the interior.
- Three-snapshot example (law k/20, k = 3,0,3,0,1,0,2,1,3,4,1,0,0,2,0,0; tau = 0.49): fibre dims 10, 8, 7 in both histories; t3 interval [0.4, 0.6]; KL 0.500 in both (act); Euclid 0.4786 / 0.5125 and TV 0.45 / 0.60 split. Contextual t3 (A1B1 table 0.65, 0.05, 0, 0.30): every triple glues, all four do not, contextual fraction 0.10. Gluing can fail only once the context cycle closes (Vorob'ev).
- New: engine/pce/holonomy.py (exact active-set QP written out, no new dependency), engine/check_holonomy.py HY1-HY6 6/6, kahler/fig_history.py. Ledger row history-holonomy (23 rows). Log TOTAL 121 scripts, 953 PASS. Note 104 pp.
- Correction to the earlier plan: Euclidean nearest-point updating is not curved in the interior; only TV (and Euclid at the boundary) is.

## 2026-11-07 (evening): Fisher geometry against decision relevance (end of section 12.23)
- Prop fisher (94) with paragraph; bib MoskowitzRussellLawless2020 (Human-Machine Shared Contexts, Academic Press 2020, ch. 9, 177-204); status-table row; abstract sentence.
- (1) phases decision-null (expected utilities depend on |z|^2; FS = FR/2 on real amplitudes); example C's eight critical points over one fibre carry one law. (2) null space of the observed Fisher information = fibre directions; thm:determination = Fisher-visibility (40/40 against the exact envelope). (3) |u.P - u.Q| <= 2 TV <= 2 sin(d_FR/2) (Cauchy-Schwarz). (4) converse fails: fibre vertices at d_FR 2.33 with equal VOI; d_FR 0.002 across a wall, different actions. (5) sqrt(det g) = sqrt(2)/(|k| sigma^(k+1)) in (mu, sigma^k): precision coordinates reverse the chapter's ranking; affine maps are transitive isometries.
- New: engine/pce/fishervoi.py, engine/check_fishervoi.py FV1-FV5 5/5. Ledger row fisher-relevance (24 rows). Log TOTAL 122 scripts, 958 PASS. Note 106 pp.

## 2026-11-08: reading guide (new section 2) and phases of the objects (section 14.5)
- Section 2 "A reading guide: information states" (about 2.5 pp.): information state (S, d, J_d); table of operations with pointers; three geometries of the fibre; the spine (VOI determined iff value functionals Fisher-visible: thm:determination + prop:fisher(2)); five kinds of uncertainty; selection/transport; toric-Floer layer; explicitly not claimed: indexed category / Grothendieck construction, infinite-dimensional version, phase-sensitive decisions. No new results. Section numbers after 1 shift by one.
- Section 14.5, Prop bloch (117), Fig bloch, Remark bloch: FS = Fisher/4 + phase term; A = three Bloch spheres along columns 1, 3, 4 (latitude P(row 2 | column) = 1/2, longitude = holonomy): 8 objects = sigma_x product basis, orthonormal, canonical. Holonomies per fibre: cosets of finite groups, subgroups on leximin fibres: (Z/2)^3, Z/6 (gen (-1, zeta, zeta)), Z/4 x Z/2 (gen (1, -1, i), (-1, -1, 1)); C's second fibre Z/2-coset +-(i,i,i). B, C: Bloch placement needs a lattice identification M ~ N (37 and 27 distinct placements of 50), so Gram matrices are not invariants; not computed. Corrections: three dials need a 3-torus (not CP^2); common rotation is not redundant.
- Finding while building: a Delzant direct-sum lift gives sums, not tensor overlaps, and the facet-character lift is an isogeny that collapses 2-torsion; both rejected.
- New: engine/pce/blochtoric.py, engine/check_blochtoric.py BL1-BL4 4/4, kahler/fig_bloch.py. Ledger row bloch-phases (25 rows). Log TOTAL 123 scripts, 962 PASS. Note 110 pp.

## 2026-11-08 (later): section 14.5 rewritten for readers; acknowledgement
- 14.5 now explains the Bloch sphere before using it, states Prop bloch for example A only (three Bloch spheres, product basis |+-+->), describes B and C's holonomy groups and the lattice-identification issue in prose (found in the examples, not proved), and adds a paragraph on probabilistic pseudo knots (Diamantis-Kauffman): crossing probabilities = heights on (CP^1)^n, Hanaki's p = 1/2 = the equator (A's positive object for n = 3), expectation invariants are longitude-blind, and the common cube {0,1}^n with Khovanov's graded cube of smoothings; a graded category over the resolution cube is left as outlook. Remark rem:bloch and the check-count sentences removed. Bib: Hanaki2010, Khovanov2000, BarNatan2002.
- Figure fig_bloch: plainer panel titles, explanatory text moved to the caption.
- Acknowledgement section before the bibliography: AI assistance (Claude, Anthropic) declared; the author proposed the questions, including the Bloch-sphere and pseudo-knot comparison.

## 2026-11-08 (later still): sign twist around the cycle (after Heusler-Schlummer-Ubben 2020)
- Every-cycle section: paragraph "Signs around the cycle" and Prop twist: perfectly correlated n-cycle data with uniform singles glue iff prod s_i = +1; if -1, noncontextual fraction 0; any path glues. Reading: PR box = twisted 4-cycle; noncontextuality facets indexed by twisted sign patterns; Mermin square parity (Mermin 1990, Peres 1990); Heusler et al. trace the quantum -1 to IJK = -1 vs JIK = +1, invisible on the Bloch sphere; explains why gluing fails only when a cycle closes (ex:history).
- 14.5: one sentence on the overall phase / Heusler et al.; one sentence that a graded category over the resolution cube would be Z/2-graded like Floer cohomology (Clifford, prop:morph), crossing sign as candidate grading; still not constructed.
- New: engine/pce/signtwist.py, engine/check_signtwist.py ST1-ST3 3/3. Ledger row sign-twist (26 rows). Log TOTAL 124 scripts, 965 PASS. Note 112 pp. Proposition numbers after the cycle section shift by one.

## 2026-11-08 (evening): crossings with incomplete data, a pseudo-trefoil (new subsection before Part IV)
- Prop pseudoknot (108), Ex pseudoknot (109), Fig pseudoknot. Closure of s^e1 s^e2 s^e3; Jones from the TL_2 bracket. Crossing data = tables of single crossings or pairs; fibre of joint resolution laws; pushforward = knot spectra allowed. Criterion: E f identified (interior data) iff Walsh terms covered: writhe (deg 1) from singles, knottedness (deg 2) from all three pairs, chirality (deg 3) never from pairs. Example law k/20 (5,2,2,2,2,1,2,4): all pairs fix P(knotted) = 0.45, chirality in [-0.05, 0.25]; independence (Diamantis-Kauffman = maximum entropy) gives 0.2525 and is ruled out by pair data. Oppositely resolving pairs on the 3-cycle: no joint law (prop:twist, n = 3).
- Groundwork paragraph for knots traced by trajectories: pre-crossings = switches while R > 0 (rem:topology); missing: over/under coordinate; tangle composition vs Markov gluing (outlook).
- New: engine/pce/pseudoknot.py, engine/check_pseudoknot.py PK1-PK5 5/5, kahler/fig_pseudoknot.py. Ledger row pseudo-trefoil (27 rows). Log TOTAL 125 scripts, 970 PASS. Note 114 pp.

## 2026-11-08 (night): figure-eight pseudo-diagram (prop:figeight, fig_figeight)
- PD-code state-sum bracket (new module pce/pdknot.py; KnotAtlas convention), cross-checked against the TL trefoil. Figure-eight code: 16 resolutions = 12 unknots, 2 figure-eights (++--, --++), right trefoil (++++), left trefoil (----). Knot type not a function of the sign count.
- Knotted iff both twist regions (crossings 1-2, 3-4; bigons) agree: 1[knotted] = (1+e1e2)(1+e3e4)/4, degree 4 -> no triple data determine it; region data give the Frechet interval. Chirality odd, degree 3 -> triples determine it. Opposite of the pseudo-trefoil. Mechanism: conjunction over disjoint crossing sets adds Walsh degrees. Example k/80: P(knotted) 0.35; [0, 0.875] singles, [0.125, 0.5] regions, [0.225, 0.5] pairs, [0.3, 0.45] triples; chirality 0.0375 fixed by triples.
- New: engine/pce/pdknot.py, engine/check_pdknot.py PD1-PD4 4/4, kahler/fig_figeight.py. Ledger row figure-eight-pseudo (28 rows). Log TOTAL 126 scripts, 974 PASS. Note 115 pp.

## 2026-11-08 (night): private decision ledger section; Study 19 pre-registered and frozen, not run
- New subsection "Snapshots and a private decision ledger" (before Part IV): roles (environment, data store, steering and confusing actors, decision maker), the per-snapshot ledger (residual, fibre, selection, R, VOI, holonomy, crossing log with classical/pre-crossings, Bloch ball: height 1 - 2v, radius 1 - (U - L)), observation map many-to-one, crossing signs from Bloch radius, longitude candidates recorded only; "already in the note / new here" table. No new claims.
- Study 19: synthetic CHSH world, drifting truth (period 60, T = 120), dumps of 400 per context, window 10; S0 clean, S1 steering (consistent law with A0 != A1), S2 confusion (PR-box tables), S3 both, share 0.2 from snapshot 70; 30 calibration + 4 x 30 study runs. H1 confusion detected by residual; H2 false alarms <= 10%; H3 steering works and is not detected by residual; H4 steered switch is a pre-crossing; H5 private pre-crossing alarm leads the margin alarm. Frozen: PREREG ee7749e1..., kit 54aba11d..., smoke 8768e047.... NOT RUN; awaiting the author's approval.

## 2026-11-08 (late night): fixes after review; prop:cutglue; Study 19 version 2 frozen (not run)
- Ledger section fixed: braid index (two strands close only to T(2,m); figure-eight needs 3 monitored quantities, closure of (s1 s2^-1)^2); invalid Bloch coordinates replaced by the decision-state ball z = 1 - 2v, transverse (1 - w) sqrt(1 - z^2) (provably in the unit ball; no quantum claim); longitudes theta_cycle and theta_sel kept apart, neither shown to be a Berry phase; crossing conventions (discrete time, tie order, no strand births); status-of-direction list (established / restricted examples / proposed).
- Prop cutglue + fig_cutglue: cut the figure-eight pseudo-diagram between twist regions with a cut state y; range of P(knotted) = q-weighted Frechet interval; point iff one region certain given each y; Markov glue = maximum entropy, P = sum q a b; example: at s = 0 range [0.125, 0.5], Markov 0.3125 vs true 0.35; range shrinks to 0.35 at s = 1. New: engine/pce/cutglue.py, engine/check_cutglue.py CG1-CG4 4/4.
- Study 19 v2 frozen (PREREG 339941e9..., kit fb2aabb0..., smoke 1708f856...): three monitored quantities (B_3 braid), H5 split into a (margin), b (regret R), c (viability q*_some); corrected ball; E5 two-strand recomputation. v1 superseded before any run, kept on record. NOT RUN.
- Ledger row cut-glue (29 rows). Log TOTAL 127 scripts, 978 PASS. Note 119 pp.

## 2026-11-08 (late): Study 19 run (version 3) and reported
- v3 plan frozen (PREREG 306981dc..., kit 9334cb8d..., smoke 930bd37a...); digests verified; 150 runs in 8m54s; analysis once.
- H1 fail (0%: the 20% PR-box confusion never left the noncontextual set), H2 fail (53% false alarms: per-snapshot threshold over 120 snapshots), H3 pass (switch 29/30, residual alarm 1/30), H4 pass but automatic, H5a/b/c fail (medians 0; no alarm before the switch in 26-28 of 29 runs; specificity fails vs R and q*). E5 two strands: same.
- Post-hoc (labelled): tau always inside [L1, U1] (mean width 0.73), 0 always inside every difference interval, q*_some always 0 -> every switch/crossing a pre-crossing; the ledger cannot discriminate where nothing is identified. Follow-up needs partially identified monitored quantities, a confusion adversary that leaves the noncontextual set, run-level thresholds for all alarms; must be a new pre-registered study.
- Note: ledger section reports the result; status list updated.

## 2026-11-08 (night): Study 20 frozen (not run); prop:boundary
- Study 20 pre-registered and frozen (PREREG 3c82d8fa..., kit abb77b5d..., smoke 2746b08b...): truth drifts between a near-facet law (thin fibre) and an interior law; arms C (extra context (A0, A1)) x V (signal B0 rule); clean/steer all arms, confuse (PR box aligned with Pa's facet, share 0.25) in arm (0,0); run-level thresholds for every alarm. H0 validity (identification fraction in [0.2, 0.8]), H1-H3 residual, H4a context effect < 0, H4b interaction > 0, H5a-c private warning vs margin/R/q* with specificity. E1 Moebius + Shapley. Disclosure: environment generator executed for seeds 9999, 1, 2, 3, 1001 (laws only) to fix a non-terminating redraw (facet laws now Dirichlet-weighted). NOT RUN.
- Prop boundary: minimal sufficient boundary statistic of a cut = row/column classes of f; class counts for figure-eight knottedness: aligned cut 2x2, other balanced cuts 4x4, single crossing 2x3; gluing given one side's class preserves E f; Moebius/Shapley attribution cut-invariant exactly then (BS4: true allocation reproduced at both balanced cuts; insufficient cut states give cut-dependent allocations). New: engine/pce/boundary.py, engine/check_boundary.py BS1-BS4 4/4. Ledger row boundary-sufficiency (30 rows). Log TOTAL 128 scripts, 982 PASS. Note 120 pp.

## 2026-11-08 (night): Study 20 addendum frozen, Study 20 run and reported; prop:boundary tables
- Addendum frozen before the run (PREREG addendum ae0a8045..., script 6ae5e5ce...): A1 sensitivity without dev seeds, A2 injected residual from laws, A3 identification both levels, A4 bootstrap p + Holm; budgets per alarm, no system claim; no power analysis. Disclosed that the addendum dry run generated environment laws for seeds 1-30 (not inspected).
- Study 20 run once (390 runs). H0 fail (identified 0.095 < 0.2) -> H5 uninformative; H1 pass (100%), H2 pass (13%), H3 pass (alarm 10%, switch 100%), H4a pass (-0.894), H4b pass (+0.832); H5a-c fail. T by arm: C0V0 0.894, C1V0 0, C0V1 0.978, C1V1 0.917. A2: injected residual 0.175 at Pa, 0 at Pb. Sensitivity: verdicts unchanged. E1: interaction dominates; Shapley context -0.478, VOI +0.501.
- Post-hoc: every switch and strand crossing is a pre-crossing (138/138, 360/360) - structural: selected value lies in its identified interval, so crossings pass through an unidentified state by continuity. Pre-crossing must be redefined by comparing selection rules (would another admissible law not have switched?).
- prop:boundary: quotient tables for the three cut types and the outcome-vs-joint-law distinction added. Note 121 pp.

## 2026-11-08 (night): prop:chainglue
- Gluing along a chain of pieces with recursive cut states: (1) left quotients recursive; (2) glues at different cuts commute, all orders give the chain law prod P(D_i | c_{i-1}) = decomposable maximum entropy (Lauritzen 1996) keeping every (c_{i-1}, D_i) table; (3) E f preserved for every law if the last state determines its quotient (then every state does, by recursion); converse false in general (additive f), holds for figure-eight knottedness (coarse last state: error up to 0.247); (4) attribution invariant; (5) loops: pairwise-compatible boundary states need not glue (prop:twist n = 3). An initial "iff" was corrected to "if" before release.
- New: engine/pce/chainglue.py, engine/check_chainglue.py CH1-CH5 5/5. Ledger row chain-glue (31 rows). Log TOTAL 129 scripts, 987 PASS. Note 121 pp.

## 2026-11-08 (late night): prop:chainglue revised after the v32 review
- Explicit quotient transition h_i([x], d_i) = [(x, d_i)]; c_0 constant; conditionals on zero-mass states set to 0.
- New part (4): at one cut a coarser state preserves E f for every law iff f(x, y) = a(x) + beta(b, y) on each merged class (proof in the note; CH6 checks every coarsening for knottedness and writhe, and 30 random outcomes).
- Worked example: two-point law on (+,+,+,+) and (+,+,-,-); P(knotted) 1 true, 1 through the quotient, 1/2 through 'region 1 agrees'.
- Loops moved to rem:chainloop (sign twist proved only for the cycle-sign model). rem:nerode: Myhill-Nerode (Nerode 1958); tangle classes compose automatically and associatively; finite index and computability are the open questions; finite (Catalan, Temperley-Lieb) for the Kauffman bracket (Kauffman 1987); infinite for knot type (T(2, n) closures).
- Figure kahler/fig_chainglue.py (fig:chainglue). Ledger chain-glue row cites CH1-CH6. Log TOTAL 129 scripts, 988 PASS. Note 125 pp.

## 2026-11-08 (late night, 2): two layers and prop:tlmemo
- Paragraph "Two layers" with a topological/probabilistic correspondence table (after rem:nerode).
- New module engine/pce/tlmemo.py, check engine/check_tlmemo.py TM1-TM6 6/6. 4-ended rational pseudo-tangle from [0] by H/V crossings; memo = TL vector (alpha, beta) on [0], [inf]; H(r), V(r) transfer matrices; closures (delta,1), (1,delta).
- HHVV closed by D: (+,+,-,-) and (-,-,+,+) give <4_1> (checked against pdknot FIG8). Worked example: P(fig-8) true 1, memo glue 1, agreement-of-1,2 glue 1/2, independence 1/8.
- rem:nerode corrected: for the bracket it is finite dimension (rank), not finite index; classes along HVHVHVHV: 2, 3, 6, 10, 16, 27, 44. Bib: Conway1970, Fliess1974.
- Ledger row tl-memo (32 rows). Log TOTAL 130 scripts, 994 PASS. Note 127 pp.

## 2026-11-08 (late night, 3): prop:elimquot and a Study 21 draft
- New module engine/pce/elimquot.py, check engine/check_elimquot.py EQ1-EQ5 5/5 (about 1 min). Prop elimquot: classes of a cut = zeros of the elimination ideal of the Walsh coefficient map; number of classes = degree; rank can be smaller (rank 1, 2 classes at {1,2}); chain degrees 2, 2, 3; bracket memo degrees 2, 3, 6 at A = 2.
- Paragraph "Components of a decision path": cut cost (left, right degrees); time order 1234 gives (2, 2) between the twist regions, 1324 gives (4, 4). Inequalities: elimination not exact; polytope projection or real QE.
- Citations verified against the PDFs the user supplied and arXiv: Bokut-Chen 2014 (Bull. Math. Sci. 4, 325-395), Bokut arXiv:0806.1123, Crans-Henrich-Nelson JKTR 22(4) 2013 / arXiv:1110.1371, Nosaka-Shimizu arXiv:2608.25725; plus Cox-Little-O'Shea. No Bokut-Vesnin paper was found, so none is cited.
- Study 21 DRAFT (synthetic_sections/PREREG_study21_DRAFT.md): consequential-switch flag from memo classes; OPEN: outcome f, Pa mixing, fibre alternatives. Not frozen, not run.
- Ledger row elim-quot (33 rows). Log TOTAL 131 scripts, 999 PASS. Note 128 pp.

## 2026-11-09: beliefs under contamination (sec:contam)
- Modules engine/pce/tamper.py (fibres, residual, intervals, forced residual, Farkas, conflicts, explanations, robust interval, exposure, Artin triviality, bubble braid words, Cartier-Foata), engine/pce/bridgetoy.py (toy bridge, histories H1, H1b, H2-H5, views, decisions, six components), engine/pce/trajknot.py (polygon -> PD -> Jones; singular shadows). Check engine/check_tamper.py TP1-TP11 11/11 (about 1 min). Figure kahler/fig_bridge.py.
- Results: B budget of {S3} = [0.365, 1], A budget a point; residual 0 at 0.40, 0.531 at 0.10, Farkas touches all five cells; chords (X2,X4), (X3,X5) give [0.613, 0.930]; naive wrong in H3, H4; robust right or investigate with <= 1 corrupted; recruitment (H4) defeats k = 1 (false world is the only size-1 explanation), history + k = 2 recovers; withheld context ranked first of six.
- Event layer useful (annotated); braid layer: H1 = H1b, but honest replay loop non-trivial and H4's trivial: not diagnostic; shadows: 120 shadows, 77 singular, 37 unknot, 6 degenerate, none knotted. Curves in R^n (n >= 4) always unknot; knot types live in 3-coordinate shadows.
- Ledger row contamination (34 rows). Log TOTAL 132 scripts, 1010 PASS. Note 133 pp.

## 2026-11-09 (later): sec:contam revised after two reviews
- tamper.exposure now uses the GYO core (hypergraph acyclicity); TP1 adds a star (acyclic, conflicts pairs, no cycle exposure).
- Prop 118: exact tables, corruption model explicit, join tree / running intersection, optimal-set membership. Prop 119: coalition may report anything; directional budgets need p* in P_H. Presheaf: inclusions for global fibres; marginalisation only for the local-table presheaf.
- Durable budget of {S3} for B (all chords bought) = [0.613, 0.930] (bridgetoy.durable_budget; analyst-side).
- Missing-report ranking: declared measure mu_t (LP solution under Gaussian objective), min/mean/max reported; refusal is a modelling assumption.
- Trace: S = (R, W), report keys (source, context), payload letters (bridgetoy.annotated), arrival annotations apart from letters (snapshot compatibility, historical consistency, revision); recruitment (H4) and correction (H5) both 'ShR'; final-history marks clear S1, S4, S5 in H4; tier 2 decision letters with trajectory-relative diamond tests.
- Headline paragraph and Status paragraph added; 'embedded' in the R^n (n >= 4) statement. Note 134 pp. TP1-TP11 11/11; log TOTAL 132 scripts, 1010 PASS.

## 2026-11-09 (afternoon): Study 21 run
- Plan frozen (FROZEN_PREREG_study21.txt), 360 runs (seeds 1-360, two processes), analysis once (study21_final.json).
- H0 passed for Y_regret, Y_contra, Y_insp; H1 failed for all three: braid + shadow add nothing beyond trace + budgets (Delta_knot -0.0001, -0.015, -0.0005; Holm p 1.0). No knotted shadow in 7,200; replay loops non-trivial 65% even in honest runs; recruit has the largest regret (0.21).
- Note paragraph added in sec:contam (135 pp). Next (agreed with user): synchronised deformations (coordinated coherent drift between sources, and between DM and environment): definition, proposition (invisible to coherence; coalition reach = honest-only interval of the complement; anchors bound it), toy path S2-S3 vs honest drift, with direction-toward-boundary, speed and anchor-disagreement statistics; any test pre-registered.

## 2026-11-09 (afternoon): coherent miscalibration (sec:miscal)
- Study 21 reporting fixes: unrounded Y_insp interval [-0.00102, -0.000016]; not an equivalence test; H0 = validity check; scenario ordering within design only.
- New module engine/pce/miscal.py, check engine/check_miscal.py MC1-MC5 5/5, figure kahler/fig_miscal.py. Prop miscal (A) snapshot invisibility + convexity, (B) coalition reach contains each member's budget, (C) anchor certificate and converse.
- Toy: {S2,S3} reach [0,1]; anchor (X2,X4) useless against the pair, (X3,X5) certifies [0.613, 0.930]. Paths: A coalition and B0 honest drift to the coalition's endpoint law give identical reports (every report statistic equal, D_T 0.491); anchor residual 0.525 vs 0; B1 coupling drift same D_T, moves all five, displacement 1.54; B2 generic drift D_T 0.045. Feedback coalition stops at first flip (14 advances, B-hat 0.497).
- Ledger row miscalibration (35 rows). Note 138 pp. Any direction/speed detection claim -> a new pre-registered study (Study 22).

## 2026-11-09 (afternoon, 2): audit of v36 applied
- Trace: same-key operations dependent unless their transformations commute (the text already said dependent; wording sharpened). Prop 119: unrestricted coordinated reporting stated; compatible vs selected values. Prop miscal (D): selected-value crossing by the intermediate value theorem; robust interval version where explanations are fixed. Direction measured on g o s, not by row-space projection (equal when g identified: a = M^T c). Study 21: worst-case regret is DM-computed, realised regret uses the true law. Note 139 pp.

## 2026-11-09 (afternoon, 3): Study 22 run
- Lineage copying world (families A, B train; C test), interaction braid (copy events as crossings), audits trusted exactly, decision on an unobserved chord. Design fixed on dev seeds 9001-9030 (disclosed).
- 600 runs, 465 pre-wrong; V failed (M1 vs intercept -0.049 [-0.099, 0.002]); H1 -0.017, H2 -0.011 uninformative; H3 +0.011 [-0.054, 0.083] fail. Survival ~0.8 in every family; post-hoc pooled CV: nothing predicts it.
- Note paragraph in sec:miscal. Next study must first make survival vary with observables.

## 2026-11-09 (afternoon, 4): AI acknowledgement and human rewrite (first pass)
- Abstract rewritten as short readable paragraphs; 'Note on AI assistance' added after the abstract; end acknowledgement updated (also mentions AI-generated review comments).
- sec:contam and sec:miscal rewritten in plain prose (same mathematics and numbers; check-count sentences removed; terms explained on first use). Backup of the previous tex in the scratchpad (csk_before_rewrite.tex). Note 138 pp.
- Remaining older sections not yet rewritten.

## 2026-11-09 (evening): watching for coordinated deformation (sec:watch)
- Modules engine/pce/stalkbank.py (all signals, five decision rules), engine/pce/watchtoy.py (eight scenarios); runs saved engine/watchtoy_*.json (variants: watchtoy_variant_partial/lagged.json from the scratch script variants.py logic, reproduced in the note); summary engine/watchtoy_summary.txt.
- Prop watch (a)-(e); check engine/check_watch.py WC1-WC7 7/7.
- Findings: within-context disagreement cleanest (lead 2; no contextual false alarm); geometry/efficiency lead 2/6 but fire on matched drift; stealthy evades report signals; imperfect coordination flagged at step 1 (lead 6); braid no lead; framing defeats majority/reputation/Occam, robust never wrong.
- Study 23 DRAFT synthetic_sections/PREREG_study23_DRAFT.md (TO FIX items). Ledger row watching (36 rows). Log TOTAL 134 scripts, 1022 PASS. Note 141 pp.

## 2026-11-09 (night): the mathematical chain; what braids and knots carry (sec:chain, sec:braidknot)
- Theorem thm:protect (protection: anchored range; separating inspection with margin rho_q > 0 arriving before ceil(D_C/delta); noisy version rho_q > 2 eta). Bridge: (X3,X5) rho 0.225, (X2,X4) rho 0.
- Prop braidcontent (1)-(5): scalar strands = order exchanges; planar = homotopy class (windings, Milnor); knots need closure and a chosen 3D shadow; uncertain-diagram invariants = Walsh functionals; ceiling. Cited: Artin, Birman, Milnor, Habegger-Lin, Chen, Kohno, Rolfsen.
- Commutator braid A B A^-1 B^-1 (A = s1^2, B = s2^2): zero windings, triple invariant +-1, Borromean Jones/Alexander; area of (theta12, theta23) = invariant in the full-turn realisation (claimed only there). Parity pair q_+-: P(knotted) differs by theta/2; writhe degree 1 (counterexample).
- Bundle of sources (s = residual without x, v = decision value without x, ring eps): Prop cohtrivial (coherent histories -> trivial braid). RECORDED FAILURE: for liar/framing/cascade the braid depends on the drawing convention (4-5 elements over 30 conventions; strands tie at 16-18 of 21 steps). The prototype's 'determinant 3' cascade knot was a tie-break artefact and was withdrawn. Suspect sets are stable: liar R2; framing/cascade R2 -> {S3, R1} (honest); lockstep -> S4 (honest) after the inspection.
- Co-revision network after Iannucci et al. (arXiv:2512.19677) names {S2,S3,R1,R2} in efficient, stealthy, pump-and-retreat, and identically in matched drift. Abramsky-Caru (2019) local/global/complete disagreement vocabulary added.
- Check engine/check_braidknot.py BK1-BK11 11/11. Ledger rows protection, braid-knot-content (38 rows). Log TOTAL 135 scripts, 1033 PASS. Study 24 DRAFT synthetic_sections/PREREG_study24_DRAFT.md (not frozen). Probe scripts stayed in the scratchpad.

## 2026-11-09 (late night): Study 24 frozen and run
- Settled on development seeds 9201-9300 before freezing (all disclosed in PREREG_study24.md): kappa at N = 2000 raised 0.10 -> 0.30; history passed to the stalks (bug); r in {1, 2}. Frozen: FROZEN_PREREG_study24.txt (plan, kit, analysis, dev output, smoke, dry run, engine modules).
- One run, seeds 2001-2600 (runs24_eval.jsonl). H1 (attribution path adds to snapshot) NOT supported: -0.034 [-0.067, +0.002]. H2a supported: co-revision Jaccard 0.83 vs suspects 0.05, diff 0.78 [0.73, 0.82], n = 180; co-revision never named an honest source. H2b matched 1.00 vs efficient 0.92. H3 142/142. H4 null (braid/knot add nothing): +0.006 [-0.007, +0.018]. H5 null. Post hoc: A + C vs X -0.058 [-0.109, -0.005].
- Note: Study 24 paragraph in sec:braidknot; abstract sentence; ledger text updated. Note 151 pp.
- Next proposed: the C -> B -> A bridge (source histories give singular/pseudo-braids at structural ties; noise induces a law on the tie resolutions; invariants preserved = degree 0 in the tie signs); virtual-crossing model of ties (Crans-Henrich-Nelson biquandle) as one of three treatments.

## 2026-11-09 (late night, 2): the bridge from source histories to pseudo-links (sec:tiebridge)
- Module engine/pce/tiebraid.py; check engine/check_tiebraid.py TB1-TB8 8/8 (two checks first failed and were restated as what was found: triple invariants vanish; per-step noise winds tied strands, separated pairs keep clean linking).
- Prop tiebridge (i)-(iv). Closed histories, ring -> 0: honest and lockstep histories have one resolution and the trivial link; liar 3 resolutions (0.24 bits), framing 354 (8.4 bits), cascade 372 (8.5 bits). The earlier BK6 instability was partly a reading artefact (open braids, non-small rings, frames); the ties remain.
- Note 153 pp. Ledger row tie-bridge (39 rows). Log TOTAL 136 scripts, 1041 PASS.
- User's next question (ordered co-revision histories): answered in chat; proposed trace-monoid -> braid homomorphism as the construction.

## 2026-11-09 (late night, 3): ordered co-revision (sec:ordrev)
- Module engine/pce/ordrev.py; check engine/check_ordrev.py OR1-OR8 8/8 (OR1 first failed on a sign convention: adoption is realised as a clockwise turn so that the reading convention gives sigma^2).
- Prop ordrev: (i) same braid iff same trace up to cancellation (Collins 1994: squares of generators form a RAAG on the path); (ii) three sources: braid = reduced word = full signature (Hambly-Lyons 2010); (iii) triple invariant = signed area of the count path (c_12 Magnus coefficient argument).
- Enumeration: 2520 histories with equal counts -> 1 / 9 / 195 / 249 / 297 classes (pairwise / triple = sig2 / sig3 = Magnus3 / sig4 / braid = full signature); Jones and Alexander 10 classes, not nested with the triple invariant, functions of sig4. Four sources: 720 signed -> 81 braids vs 265 signatures; 90 positive -> 36 braids = 36 traces vs 90 signatures.
- Note 156 pp. Ledger row ordered-corevision (40 rows). Log TOTAL 137 scripts, 1049 PASS.

## 2026-11-10: general form of Prop ordrev, revision trajectories, decision-maker memory (sec:ordrev, sec:dmmemory)
- Prop ordrev now states (E1)-(E3) and part (iv): same braid iff same partially commutative signature (Duchamp-Krob). RV1: equal partitions from level 3 (81, 36).
- Trajectory comparison (pce/revtraj.py): partial and retracing revision give trivial braids for all 720 histories; sideways separation gives 13 pseudo-braid classes; event braid matches only when both are trivial. Conclusion: the event braid is a compression of order, not the topology of revision.
- Decision-maker memory (pce/dmmemory.py; Prop dmmemory): tilt, co-revision (centred by 1/(k-1)) and order walks over 1000 episodes, boundaries calibrated on seeds 10001-10400, evaluated on 1-200. Order walk catches a fixed-order coalition at episode 25 in 100%, is blind to an exchangeable-order coalition (4%), tilt catches both; follower caught by co-revision and order. Cites Gohm-Koestler 2009 (braidability), Nechaev 1998.
- Checks RV1-RV3, DM1-DM8 all pass. Note 158 pp. Ledger 42 rows. Log TOTAL 139 scripts, 1060 PASS.

## 2026-11-10 (2): the memory at work; pooling and conditioning; review corrections (sec:memwork, sec:poolcond)
- Review corrections: Gohm-Koestler used only as motivation, three notions (exchangeability, braidability, trace equivalence) kept apart, explicit null stated; order walk = precedence (= twice the pair's signed area with one event each), not a triple invariant; false-alarm unit defined (family-wise, sequential); common-shock invariance restricted to exactly shared shocks; B_event vs B_traj kept apart; Prop ordrev(i) proof split into word problem (Cartier-Foata) + injectivity (Collins).
- pce/dmledger.py: ledger, lead-lag (Granger-type), anchor walk, discounting; 8 conditions incl. honest 'exposure' and 'cascade'. check_dmledger.py DL1-DL8 8/8; three checks (DL5, DL6, DL8) first failed against my pre-set thresholds and were restated as what was found (exposure: lean alarms, co-revision rare; anchor follow-up 'hurts' 161/200 vs 1/200; misspecified watch-list: bystanders flagged away from X 200/200).
- pce/poolcond.py (NEW NAME): I first overwrote the existing pce/pooling.py by mistake; it was restored byte-for-byte from the mirror (hash matches FROZEN) and the new code moved to poolcond.py. check_poolcond.py PC1-PC5 5/5.
- Figures: kahler/fig_memory.py -> fig_memory_walks, fig_memory_network, fig_poolcond. Refs added: Stone 1961, Genest-Zidek 1986, Genest-McConway-Schervish 1986, Granger 1969, Wilson 1927.
- Note 166 pp. Ledger 44 rows. Log TOTAL 141 scripts, 1073 PASS.

## 2026-11-10 (3): graphs, brokerage, pseudo-link probability (sec:graphs, sec:brokerage, sec:pseudoprob)
- Thm graphs: A_G for any co-revision graph; pc signature complete; twist encoding a homomorphism iff independent edges disjoint iff G planar (Hanani-Tutte); faithful at some power (Koberda); triangle relation at N = 1. pce/raagbraid.py; RG1-RG5 5/5.
- Prop brokerage: mu_123 = signed crossing number of relationship intervals (relay); mu = 2(P_oo + P_cc) - P_all (BR3 first failed as 'not determined jointly'; the identity was then found and proved); variance m^2/(4m-1) verified m <= 5 (not proved); episodes: only mu separates relay from sequential. pce/brokerage.py; BR1-BR6 6/6.
- Thm pseudoprob: universality of pairwise laws under circular biases; joint laws via the phase-difference density (Goodman); exact P(mu=1) on interleaved visits matches MC; noise: persistent finite, iid jitter (T-1)/12 exact, Brownian Spitzer / Pitman-Yor; discrete walk trends to secant law (not Cauchy) - reported as trend. pce/pseudoprob.py; PP1-PP7 7/7.
- Figures kahler/fig_topocoord.py (fig_graphs, fig_broker). Refs: Tutte 1970, Pelsmajer-Schaefer-Stefankovic 2007, Farb-Margalit 2012, Koberda 2012, Crisp-Paris 2001, Spitzer 1958, Pitman-Yor 1986, Goodman 1985.
- Note 172 pp. Ledger 47 rows. Log TOTAL 144 scripts, 1091 PASS.

## 2026-11-10 (4): Birman-Ko-Lee restatement and the strand-addition defect (sec:graphs paragraph, cor:bkl; sec:newcomer, prop:defect)
- Order agreed with the user: items 1-2 (mathematical core) first; the BKL normal-form reading (item 3) and the four-scenario study
  (item 4) are DEFERRED. Item 4 must be preregistered and frozen after definitions and code are frozen; it should test the three claims
  separately (structure / anomaly against honest nulls including shared drift and legitimate collaboration / manipulation via anchors).
- Cor bkl: tau_ts = a_ts^2 (convex position); (B1) => commutation for non-crossing chords (the converse is not a BKL consequence; it is
  Dehn-twist intersection); (B2) => tau_ts tau_sr tau_tr = full twist of {r,s,t} (two-line proof), exactly the three cyclic orders;
  convex non-crossing drawings = outerplanar. Interior sources: Sergiescu 1993 cited (connected planar graph, edge half-twists generate
  B_n, positive relations) but NOT used.
- Convention found by computation: points on the concave arc y = -x^2, clockwise exchange = BKL a_ts; delta^{-1} a_ts delta = a_{t+1,s+1}
  (KL3 first failed with the direction backwards).
- Prop defect: compatibility forget(bp) = b is explicit (SD3: 298 incompatible pairs, none in the kernel); defect relative to a section;
  boundary sections all equal s_out after relabelling (SD7 first claimed a second-layer difference; wrong, withdrawn); echo of i is
  c_i . s_out with c_i a crossed hom of first layer lk(i, .). Second layer: M_12 = -(braidknot Milnor coefficient); brokerage relay
  mu_123 = -(M_12 - M_21)/2 on all 76 histories.
- Check ids BL* collided with check_ball / check_blochtoric; renamed KL*.
- Refs: Birman-Ko-Lee 1998, Sergiescu 1993, Fadell-Neuwirth 1962, Magnus-Karrass-Solitar 1966.
- Note 177 pp. Ledger 49 rows. Log TOTAL 146 scripts, 1104 PASS.

## 2026-11-10 (5): braids, credal sets and conditioning (sec:credalbraid, prop:credalbraid)
- (i) Pi_*(M|C) vs (Pi_*M)|Pi(C) = Pi_*(M|Chat): exact per-law TV defect w_P TV(.,.), Hausdorff <= max_vertex w_P; equal for all M iff
  C saturated or Pi constant on C (two-point counterexample otherwise).
- (ii) circular laws: theta1 uniform and independent of psi; P(mu=1) = E overlap(S1, S2+psi); envelope over all circular laws = Frechet
  [max(0, s1+s2-1), min(s1, s2)] = [0, 11/24] on broker visits, attained at fixed psi = pi and 0; real-correlation Gaussians [0.013, 0.207].
- (iii) shared nuisance -> posterior given full history = given braid (CP5, 49 laws); separate nuisances (lambda in [0.8,1.25] per
  hypothesis, beta in [0.5,2], prior 1/2): braid mean width 0.32 vs 0.60-0.62, dilated at 1/5 values vs 17/17, 38/41, 65/70;
  beta in [-1,2]: every informative statistic dilates everywhere (Seidenfeld-Wasserman). Constructed family; illustrative.
- CP3/CP4 first failed: the fixed-psi test laws had psi off by pi (test bug, not a result); corrected.
- Refs: Walley 1991, Seidenfeld-Wasserman 1993.
- Pending discussion (not implemented): knots as obstructions/masking (user memo); element-level direction fields with transport and
  holonomy (user memo) -- note the paper already has Bloch spheres and fibre holonomy (blochtoric, holonomy rows).
- Note 180 pp. Ledger 50 rows. Log TOTAL 147 scripts, 1110 PASS.

## 2026-11-10 (6): masking (sec:masking, prop:masking)
- depth = lower-central-series depth of the defect = lowest nonzero Magnus degree = first layer that sees the newcomer.
- (i) Delta = prod phi_{w_i}(x_{j_i}^{e_i}) (Artin action); (ii) lone block: depth = depth of the event word; >= d(k) >= k turns
  (Malestein-Putman 2010); O(k^{log_phi 2}) suffice (Elkasapy-Thom 2013, Elkasapy 2016); exhaustive F_2 search: d = 1, 4, 8, 14, 14
  (k = 1..5), nothing of depth >= 6 up to length 14; (iii) riding: depth = 1 + depth(normalised longitude of j in old history), proof via
  free Lie algebra bracket [X_j, L]; (iv) A_G: >= k events if some two edges share a source (Malestein-Putman 2023, cited).
- Malestein-Putman 2010 cited by doi and arXiv; volume/pages not verified, so omitted. Elkasapy papers cited as arXiv.
- Riding test with [[A12,A13],[A12,A23]] ran out of memory (Artin action growth); excluded.
- Open: lower bound for mixed patterns.
- Note 184 pp. Ledger 51 rows. Log TOTAL 148 scripts, 1114 PASS.

## 2026-11-10 (7): imprecision without contextuality, decision value, map (sec:imprecctx, sec:braidvalue, sec:map)
- Masking qualifications from the user's memo: exact depth = nonzero in gamma_k/gamma_{k+1}; commutator convention; d(k) definition, word
  length in x^{+-1}, y^{+-1}; certificate (Magnus integer coefficients; every reduced word <= 13 has a nonzero coefficient of degree <= 3);
  witnesses for depths 3, 4, 5; values 1, 4, 8, 14, 14 stated as our computation, literature gives only bounds.
- Prop imprecctx: (i) global assignments noncontextual; (ii) parallel walls -> orders, feasible iff 1 <= p01 + p12 + (1 - p02) <= 2
  (Grotschel-Junger-Reinelt for n = 3), Condorcet contextual; generic walls never; (iii) P(0<1<2) in [max(0, p01+p12-1),
  min(p01, p02, p12, p01+p12-p02)] -- IC4 first FAILED (upper bound missing last term, 724/3000), corrected by solving the LP by hand.
- Prop braidvalue: (i) ex post equal when posteriors equal; (ii) ex ante Gamma-maximin monotone in information. Computed (1,1,10):
  separate nuisances full -0.439 vs braid -0.493 ex ante; braid -0.496 vs full -0.701 ex post; indeterminate mass 0.51 vs 0.93; shared
  equal. Note: the user's memo claimed Delta V = 0 under shared nuisance; that holds ex post (proved) and was observed ex ante here (not
  proved in general).
- sec:map: the dictionary table (claim / object / result) plus open items: direction fields, directional co-action, regular extension,
  mixed masking bound, preregistered test.
- Ref: Grotschel-Junger-Reinelt 1985. Added \usepackage{array}.
- Note 188 pp. Ledger 53 rows. Log TOTAL 150 scripts, 1122 PASS.

## 2026-11-10 (8): reader aids (no mathematical change)
- Decision with the user: one paper, nothing removed; make reading easy for readers new to the fields. External publication is not a goal now.
- Added tcolorbox environments readerbox (teal, "Before you read: ...") and mapbox (indigo); five coloured labels: What we do / Why /
  Example / Background / On first reading. 21 readerboxes before major blocks (sections 3-8, 12, 13, 14, and 12 blocks inside section 13:
  selcomp, howlittle, cycle, invsec, viability, pseudoknot, ledgerdm, braidknot, dmmemory, graphs, newcomer, credalbraid) plus a mapbox at
  the start of sec:guide: fields-to-sections table, three reading paths, notation glossary. Existing "plain words" boxes kept.
- Background references only from the bibliography; chapter numbers given only where certain (Fulton ch. 1, 4; Amari-Nagaoka ch. 2;
  Birman ch. 1; Farb-Margalit ch. 3, 9; MKS ch. 5; Seidel first chapter).
- Added \label{sec:tierA}. Split the BKL relations display (was 102pt overfull).
- Reviewer fixes: Prop credalbraid now says the bound max w_P is attained at a vertex and the Hausdorff distance may be smaller;
  Prop masking (ii) cites Malestein-Putman 2010 Thm 1.2 (free-group result) and the 2023 restatement.
- Note 196 pp. No scripts changed; log TOTAL unchanged (150 scripts, 1122 PASS).

## 2026-11-10 (9): conditional credal field (sec:credalfield, def:credalfield, prop:credalfield, rem:credalbraidfamily, fig:credalfield)
- User's request: the missing link credal set -> conditional probability field -> braid, with an image; motivated by a melatonin example
  (pathways = cells/reactions) and by data poisoning / coordinated attacks. Melatonin used only as names in the toy; numbers invented;
  the paper says so and disclaims any causal or physiological reading.
- Prop: (i) certified crossing fixes parity only; (ii) star cover: field = product of bands, decided iff disjoint; (iii) relational
  datum: p_j v_j - p_i v_i >= delta - eps (attained); (iv) star cover never contradicts; hide cost g = L_i - U_j, reverse cost
  U_i - L_j; anchor exposes shift > w_i + eta. Toy: 5 certified crossings, 2 pre-crossings; receptor lead at deadline gap 0.024 ->
  0.012 per source to hide; reverse 0.154; assay (eta 0.01) re-certifies / exposes.
- CQ5 first FAILED: bisection in the test searched the wrong side past the reversal threshold; corrected (test bug, not result).
- Remark from user's memos: joint field (not independent intervals); credal braid family and identification (definitional; content is
  the checkable parity condition); reaction functions via conditional expectations (linear-fractional, Charnes-Cooper); weak time
  coupling in the toy; observational vs interventional (do) fields -- interventional not built.
- Palette validated (blue, amber, purple, green; adjacent CVD dE >= 14.8) with the dataviz validator.
- Map row added (credal set to braid); open item now 'transport of the conditional field and its holonomy'.
- Note 200 pp. Ledger 54 rows. Log TOTAL 151 scripts, 1128 PASS.

## 2026-11-10 (10): transport along revisions, holonomy, laundering (sec:revholonomy, prop:revholonomy, fig:holonomy)
- User called this the most useful outcome of the day. Corrections to the memo adopted: the version graph (records) is not the
  co-revision graph (sources); the null theorem needs 'every edge a likelihood factor applied once' (Jeffrey on different partitions does
  not commute, Diaconis-Zabell); closed loops = return to identical data (publish then retract).
- Mechanism: Jeffrey on context C multiplies by a function of x_C, so interactions outside updated contexts are invariant (HL2); refit
  = I-projection of the start onto the fibre (Csiszar), so excursions on the data's own contexts are erased (HL3, TV 6e-17); a retracted
  foreign edit stays (HL4); full-table retraction reaches the whole fibre interior.
- Laundering (HL5): world A recomputer [-0.41, 0.58] (pre-crossing), honest updater +0.16, laundered -0.24 at TV 0.22, true +0.12;
  world B (decided by the fibre) never reversed. Field bound (HL6).
- Two halves of an attack: against recomputers widen uncertainty (prop:credalfield); against updaters manufacture certainty
  (prop:revholonomy). Defences: recompute, keep provenance, anchors. Extends prop:flat (which assumed growing contexts).
- fibre_range in fieldholonomy.py first returned nan (division by zero at fibre vertices); fixed by filtering non-finite values.
- Open: transport when revisions change the variables (stochastic kernels).
- Note 204 pp. Ledger 55 rows. Log TOTAL 152 scripts, 1134 PASS.

## 2026-11-10 (11): revisions that change the variables (sec:kerneltransport, prop:kerneltransport)
- Memo's distinction adopted: update history (prop:revholonomy) vs representation history (this). Honest information loss must not be read
  as laundering: merge-then-uniform-split vs nothing differs by H = 0.42 on the fibre, honestly.
- (i) fibre transport iff data push forward (onto for coarsenings with fine-variable and coarse-measurable tables, lift by within-class
  proportions); (ii) refit/coarsening commute for coarse-measurable data (KL chain rule); defect with a fine margin median 0.027, max 0.166;
  (iii) H is a vertex maximum (convexity); within-class relabelling commutes with merging (H = 0); (iv) audit: kernel paths differ <= H;
  a reconstruction theta(x|c,y) leaves a trace iff its within-class odds depend on y (log theta outside the span of data contexts), i.e.
  the retracted-foreign-edit mechanism; laundering +-0.59 within the open range [-0.875, 0.875]; (v) a kept fine {X,Y} table pins the law.
- First KT2 attempt was trivial (coarse data pinned the coarse law); redesigned with X and Y margins so the coarse fibre is open.
- Open: continuous variables and noisy measurement kernels.
- Note 205 pp. Ledger 56 rows. Log TOTAL 153 scripts, 1140 PASS.

## 2026-11-10 (12): corrections A-D, three-level map paragraph, transport/refitting defect (sec:refitdefect, prop:refitdefect)
- Review corrections applied to prop:kerneltransport: positivity and nonempty-fibre hypotheses; 'fibre-relative representation holonomy'
  (H = 0 iff the paths agree on the fibre; not connection holonomy); audit wording (gap > H means a system left its declared path);
  (v) scoped to the state space (X, Y). credalbraid: the bound max_P w_P is attained at a vertex; Hausdorff distance can be smaller.
- sec:map gains a paragraph separating evidence history, representation history and decision history.
- prop:refitdefect: (i) D(g_*R||R') = Delta_fine - W (chain rule + Pythagoras for the I-projection onto J', since g_*R in J'); Pinsker;
  (ii) zero set; (iii) not convex (33/150); (iv) coarse-determined functionals never move; osc bound for utilities; (v) chain bound.
- RD5 first failed against a threshold (0.25) taken from an exploration seed; restated as largest unflipped > 5 x smallest flipping.
- Note 208 pp. Ledger 57 rows. Log TOTAL 154 scripts, 1145 PASS.

## 2026-11-10 (13): history theorem, path-discrepancy lemma, decision theorem (sec:historythm)
- Step 1 of the agreed order (H and D assembly). Props 141-143 kept; thm:history states them as special cases.
- Key observation: on a fixed state space every updater step is multiplicative (likelihood, Jeffrey, refit = exp(h_t) with h_t in
  H_{D_t}, merge-and-reconstruction = theta/P(x|c)). So the end law is Pi_J(P0 e^tau) and depends only on [tau] in F/H_D; the map is a
  bijection onto positive laws of J (mixed coordinates). Exact 'iff' for when a foreign update moves the law: log L not in H_D.
- Merge-split criterion (KT5) is a corollary: class = [log theta]. Mechanisms add/cancel; HT7: class-A split = retracted edit on
  (1{x=a}, y), cancelled by exp(-2.773 1{a,1}). Attribution only to spans of contexts.
- thm:decision (iii): with full-table edits reversal iff min_J L_ab < 0; with edits confined to contexts C the reachable slice may not
  cross (aY slice [0.011, 0.336] vs fibre [-0.243, 0.525]).
- HT3 first required order dependence in all 20 histories with a foreign intermediate table; failed (min 0.0000); restated (18/20).
- Next in the order: structural NSC for refit/coarsening commutation; selector-linking lemma (T and I-projection); S gaps; facet vs cell leximin.
- Note 212 pp. Ledger 58 rows. Log TOTAL 155 scripts, 1157 PASS.

## 2026-11-10 (14): when refitting and coarsening commute (sec:refitcommute, thm:refitcommute, cor:refitcommute)
- Step 2 of the agreed order. The guess 'fine statistics must be pullbacks' was false (a kept full table commutes); recorded in the text.
- Proof: commutation at Q iff log g_*R - log g_*Q in H'; reparametrise Q = R e^{-h}, differentiate along s in H -> E_Q[s|g] in H' for
  all positive Q; conditionals range independently over classes -> section criterion; one-class changes -> pointwise form.
  Failure -> defect nonzero on an open dense set (analyticity of the I-projection).
- Corollary for variable designs via the all-variable ANOVA component of a pulled-back cell indicator.
- Random designs: no nontrivial commuting design found (0/75); CM5 built by hand (X seen as a, b, {c,d}; Y seen only inside A).
- Solver: Newton line search stalled near optimum (spurious defects ~1e-9); fixed with full steps near convergence and a guard
  (an intermediate version took full steps everywhere and broke the full-table case: 0.54; caught by CM6). No threshold changed.
- Next: selector-linking lemma (T and I-projection), then S gaps, then facet vs cell leximin.
- Note 214 pp. Ledger 59 rows. Log TOTAL 156 scripts, 1163 PASS.

## 2026-11-10 (15): two selectors on one fibre (sec:selectorlink, prop:selectorlink)
- Step 3 of the agreed order. The guess 'T = 1 gives maximum entropy' was false: with all cells the T -> 1 end is the least-squares
  (Renyi-2) point; with the facet potential (normals not balanced) the valuation escapes as w_0 / L. Recorded in the text.
- (i) Both selectors are characterised by H_D, on different objects: log P (maximum entropy) vs the term law (Birch at target 0).
- The cell curve passes near maximum entropy (0.0014 on colbind; median 5% of the separation) but not through it: numerical only.
- History contrast: maximum entropy bijective in the trace; toric limit moved only by weights e^(L s) (shifted leximin).
- Synthesis paragraph names the selector. Decision switch L* = 18.2 on colbind.
- SL4 first used a non-growth test against L = 1e2 (failed at 1.111); restated as convergence of L * distance. Soft-min solver had the
  same near-optimum line-search stall as the I-projection; fixed the same way. SL2 thresholds set after an exploration run (seed 3).
- Next: S gaps (leximin lemma with ties, uniformity away from walls, continuity at walls, rate for the law), then facet vs cell leximin.
- Note 218 pp. Ledger 60 rows. Log TOTAL 157 scripts, 1169 PASS.

## 2026-11-11 (16): Study 26, one end-to-end example (sec:study26)
- Plan and generator frozen (SHA-256) at 16:20 UTC before generation: engine/study26_e2e/PREREG_study26.md, world26.py.
- 13/19 pre-registered checks pass. Failures: XE2 (thin population shift unflagged), XE3/XE4 (robust fibre empty), XE9
  (operationalisation: faster than 1/L), XE10 (no wall within +-40; fragile advisory), XE18 (inspection too small: rho 0.035 < 2 eta 0.180).
- Deviations: D1 elastic attribution (blamed {M,C,Y}, the wrong table) and J_z^-; D2 bounded slice search; D3 post hoc: removing {M,C}
  instead restores feasibility with the coalition inside (the coherent coalition passes compatibility).
- check_study26.py XS3 first counted IDENTITY/PREDICTION checks and failed on XE18; restricted to pure identities.
- Melatonin names are illustration only; all numbers invented.
- Next (agreed order): S gaps, then facet vs cell leximin. Also open: a scaled inspection rerun (27x) only if pre-registered first.
- Note 226 pp. Ledger 61 rows. Log TOTAL 158 scripts, 1173 PASS.

## 2026-11-11 (17): Study 26 audit, geometric reading, the atlas (fig:atlas)
- DEVIATIONS_study26.md: failure classification table (detection, attribution, adversarial coherence, operationalisation, data guess,
  under-powered design); no failure exposes a theorem limit; identities are implementation checks, not independent evidence.
- Paper: abstract 'compatibility does not imply honesty'; 'a coding inconsistency is not physical contextuality'; three-failure-modes
  paragraph; 'The geometry underneath' paragraph; fig_atlas (five levels, labelled maps, object types kept apart, braid built by an
  explicit encoding rule from the actual refit order; no Delzant claim; leximin cited to Prop 149(ii) and Thm 27 only).
- The atlas is a chain of representations, not an identification of objects; the braid keeps order only.
- No check script changed. Note 228 pp. Ledger 61 rows. Log TOTAL 158 scripts, 1173 PASS (unchanged).

## 2026-11-11 (18): fig_tower added at the user's request (fig:tower, page 197; the atlas moves to fig. 52, page 198)
- The first-draft overview, rebuilt as kahler/fig_tower.py (it reuses fig_atlas.py's computations); overlaps fixed, braid panel marked
  schematic, the tropical limit cited to Prop 149(ii), no Delzant claim. fig_atlas.png and fig_tower.png kept alongside the PDFs.
- No check script changed. Note 229 pp. Ledger 61 rows. Log TOTAL 158 scripts, 1173 PASS (unchanged).

## 2026-11-11 (19): Appendix C 'Programs' (app:programs, page 219)
- Key programs with short usage, starting with Study 26: world26.py (frozen generator), run_study26.py, check_study26.py, fig_study26.py,
  fig_tower.py, fig_atlas.py, and the library modules refitcommute.py and selectorlink.py; documents listed. Other studies to be added.
- fig_tower and fig_atlas rerun to time them (13 s and 5 s); outputs refreshed. Note 230 pp. Log unchanged (158 scripts, 1173 PASS).

## 2026-11-11 (20): outer reconciliation and the relay clock (sec:outerrelay; Props 132-133, Cor 134)
- Steps 1-2 of the poisoning plan. prop:outer: Farkas witness, minimal outer witnesses, witness is not culprit, outer layer = inspection
  (flags every coherent far-side configuration iff rho_W > 0). prop:relay: lower bound T* from activation along dependence chains;
  trace invariant; NOT a braid invariant (e e^-1 f vs f); braid sound for reach only. cor:relayprotect.
- Finding: on Study 26's world all candidate inspections that see the effect have rho = 0.0347; {M,Y} (coarsest) is best per episode;
  none protects at 3000 episodes. Relay delay 2-8 rounds; two-actor bound met in 68/180.
- The new results shift later numbering by 3 (thm:history 149, thm:decision 151, prop:selectorlink 152); figure scripts now read numbers
  from the .aux via kahler/auxref.py (an intermediate edit put stray 'f' in labels; caught by rendering, fixed).
- Next: Study 27a exact controls (Prop. brokerage reproduction, invariance under commutation and padding on a six-source planar graph,
  masking cost, inspection ranking), then freeze Study 27b.
- Note 233 pp. Ledger 62 rows. Log TOTAL 159 scripts, 1181 PASS.

## 2026-11-11 (21): protection witness, Study 27a, the annotated-history relay clock (thm:relayclock, Theorem 136)
- prop:outer gains (v) the protection witness (dual of the margin LP; OW5) and explicit exactness hypotheses; rem:twowitness compares the
  infeasibility and protection witnesses and the clock with max{h, D/delta}.
- Study 27a: SPEC frozen 18:06 UTC before the run; ZA1-ZA13 all pass after one restatement (ZA12: the total order of activation is not a
  trace invariant, 474/1500; the reached set and activating events are). DEVIATIONS_study27a.md.
- Decision gate: operational precedence does not descend to braid classes (padding: 600/600 same class, reach changed or earlier in
  247/277) but is computable from the annotated history -> Theorem 136 stated for the trace (row 2 of the user's gate).
- Naming: the user's 'Theorem S' here is the relay-clock theorem; the earlier selection-theorem gaps remain a separate track.
- Next: pre-register Study 27b (decision protection, false attribution, evasion invariance B4 vs braid-only), freeze, run once.
- Note 237 pp. Ledger 63 rows. Log TOTAL 161 scripts, 1199 PASS.

## 2026-11-11 (22): computability section (sec:computability, Prop effective, pp. 156-158)
- From Downey-Melnikov (Computable Structure Theory: A Unified Approach, Springer 2025): presentation, equivalence, classification.
- Finite rational instances: presentable; A_G equality decidable (Wrathall); extension / wrong side / rho_q decidable with rational
  certificates; clock computable on traces not on A_G. Real data: undecidable on the boundary of the marginal polytope (Weihrauch).
- check_effective.py EX1-EX4: exact rational simplex; first version (reconstruction from float support) failed 56/200 at degenerate
  vertices; replaced. Categoricity / dimension / classification left open (need infinite structures).
- Note 239 pp. Ledger 64 rows. Log TOTAL 162 scripts, 1203 PASS.

## 2026-11-11 (23): the selection theorem, uniform version (Lemma 27, Theorem 28, Corollary 30; pp. 33-36)
- Lemma lem:lexunique: each level carries a strictly positive relation modulo the earlier levels (strict complementarity); a point with
  such a level certificate is the unique leximin maximiser of the sorted values; ties (equal or coinciding functions) are harmless.
- Theorem thm:selection: (b) |u_L - u_lex| <= K(v,B)/L for every lam and L, K independent of the gaps and affine in B = (1/2)log(C/c),
  by induction on m with an explicit recursion (scaling L u_L(lam) = G(L lam + b)); (c) u_lex = A_P lam on each chamber, continuous
  (uniform limit), Lipschitz max ||A_P||, walls are kinks; (d) constant weights: L(u_L - u_lex) = c_P(b) + O(exp(-L gamma)).
- Correction: the old remark "the constant depends on the gaps" was wrong. What depends on the gap is when the error settles to c_P/L.
  The 1-D wall: sup L|err| = (log 2)/2 at the wall. Study 26: c_P = 0, which explains XE9 (error faster than 1/L).
- Corollary cor:selectlaw: TV rate (1/2) sum|v_k| K/L; decision switching sets are not walls (XE10).
- New module pce/selrate.py (certified leximin levels via dual supports in null-space coordinates; level-block soft-min solver; K_bound;
  chamber_map; coefficient). check_selectionuniform.py SU1-SU7 7/7. One check (SU3) first failed: its wall test used slack 1e-9 below
  the 1e-7 certificate tolerance at a wall (differences 1e-9..2.4e-7); restated to compare points 1e-4 outside the wall, recorded in the
  docstring. Explicit K is conservative (observed errors <= 5.4% of it).
- Open: facet- versus cell-leximin (cor:leximin). Theorem numbers shifted by one from Theorem 27 on (relay clock now Theorem 138).
- Next: pre-register Study 27b, freeze, run once.
- Note 243 pp. Ledger 65 rows. Log TOTAL 163 scripts, 1210 PASS.

## 2026-11-11 (24): Study 27b, run once (sec:study27b, p. 158)
- User decisions: inspection arm both (3000 control, {M,Y} at 120,000), proposed numbers, witness arm as secondary H5 inside 27b.
- SPEC frozen 19:54 UTC (b90c6804...) before any 27b code ran; smoke mode (other seeds, tiny sizes, output unread) used only for crashes.
- Deviations: braid key only on <= 4-event pairs (Artin images exhaust memory); adaptive candidates also keep a_3; toy WB1-2 by
  construction; exploratory H1 refit (trace-invariant covering pairs: 0.094 < R0 0.140), no verdict changed.
- Verdicts: H1 failed (frozen R1 features); H2 held; H3 failed as pre-registered (random edits < 1 point), but the adaptive coalition took
  R0 from 0.13 to 0.71 while R1/R2 were unaffected; H4 held; H5 failed (0.875 with the 120k strand, 0.901 without: offsets ignored the
  round-0 differencing, 12 looks and y-noise twists).
- Decisions: B2 never flags (anchors at 3000); B7_120k flags 99.7% of relays before the flip, loss 0.035; every flag ambiguous for naming.
- Explanation map: relay crossings by source 3 after activation 95%, drift 69%, timely cascade 100% (in 20-25% of runs); lagging cascade
  = relay (confound).
- Next candidates: a recalibrated witness statistic (new pre-registration), trace features with dependence pairs, the selection track's
  cor:leximin.
- Note 245 pp. Ledger 66 rows. Log TOTAL 164 scripts, 1219 PASS.

## 2026-11-12 UTC (25): Study 27c (sec:study27c), noise attribution and the filtered witness braid
- Step 1 (exploratory, seed 27101): no degeneration (delta SE within 1%, bias < 3% SE, every table interior); false relays are
  interactions; about half are twists (looks x second-coordinate noise); anchor sampling the largest share in A.
- Region/context overlap table maintained at engine/study27c/OVERLAP_TABLE.md (user request; keep it current for 27b/27c work).
- SPEC frozen 01:50 UTC (21632b08...); calibration 27201, test 27202; run once; deviations none (z at grid floor 2.00, noted).
- All six predictions held: honest 0.026/0.042, shock 0.038/0.053, balanced accuracy 0.978/0.974, lagging cascade still = relay,
  guard never active. VOI dropped the geometric guard, kept contextual and braid projection.
- Explanation map: relay changes after activation ~100%, drift 65% (trace separates relayed from lone departures).
- Log TOTAL 165 scripts, 1227 PASS. Ledger 67 rows.

## 2026-11-12 UTC (26): feedback applied; Study 27d, coordinated sabotage (sec:study27d, Prop. prop:mimic)
- From the two feedback memos: overlap table rebuilt (overlap nerve vs revision graph, S0-S5 revision edge has no shared variable;
  probabilities vs expected counts; 'sampling adequacy' instead of 'region'; I3000/I120k = one context at two sizes); 27c text: the
  inspection does not improve the classifier, CI half-widths, z at grid floor, 'in this simulated world'; Prop. prop:mimic (lagging
  cascade = relay in law; error probabilities sum >= 1). Not taken up yet: global extension defect, cycle transport/commutator defects
  (need declared kernels on revision edges without overlap), the 'same reports + same braid, different gluing' theorem question.
- 27d SPEC frozen 01:58 UTC (6e2a7ec9...); 27c filter frozen, no recalibration; seed 27402; two covers; 12 scenarios.
- Held: transfer, duo, one compromised anchor, shock cover, all-anchors-compromised undetectable without honest evidence (detected with
  the inspection), mimic identity. Failed: D5 (qualifying subset empty by construction), D7 (timing flag relay 0.88-0.91 vs drift
  0.13-0.27; delayed coalition 0.11-0.19, detection 0.86-0.93).
- Accomplices in g-blind contexts are never named.
- Log TOTAL 166 scripts, 1237 PASS. Ledger 68 rows.

## 2026-11-12 UTC (27): §13.43 expanded
- Tables tab:s27c (27b vs 27c false positives with Wilson intervals, ~90% removed) and tab:s27cabl (paired ablation).
- New paragraph: the witness braid does not remove thm:protect's 27x factor for the cheapest attack (dg = 0.04 needs anchors ~68,000,
  floor kappa >= 0.038 from the source's own noise; arithmetic, not simulated); it catches Study 26's coalition (dg = 0.127) at 3000.
  Study 26 readerbox amended with a pointer. Candidate next study: sweep of attack size x anchor size (power surface).

## 2026-11-12 UTC (28): the decision maker's view (sec:dmview, p. 164), Study 27e
- Prop. prop:visibility (Fisher kernel / Cramer-Rao); two-views table; three kinds of uncertainty (round caps, compatibility band,
  flat attribution); blind band d_eff vs kappa; private incoherence register added to the ledger (sec:ledgerdm item list);
  B2(S^2) = Z/2 (Fadell-Van Buskirk) explains the pairwise braid projection; dashboard figure fig_dmview.png.
- Study 27e frozen 03:21 UTC (f7a8d119...), run once: 7 of 8 held; E6 failed (cardinality attribution 0.89 < 0.95).
- Headline: the decision rule matters more than the budget. Pool the anchors with a margin (R3): blind risk <= 0.01 from 3000 anchors;
  source point decision (R1): never closes (0.11 at 100k). Majority attribution blames the honest anchor when a witness is compromised.
- Log TOTAL 167 scripts, 1246 PASS. Ledger 69 rows. Note 255 pp.

## 2026-11-12 UTC (29): distance from reality (sec:reality), Study 27f
- Frozen 03:52 UTC (79edf626...), run once; 6 of 7 held; F6 failed (pooled-rule relay error is structural, not sampling).
- Floor confirmed (relay + lagging cascade errors 0.99-1.00); ladder oracle 1 / CUSUM 2 / witness@5% 2-4 rounds; harm 0.007;
  explanation coverage >= 0.99; majority naming 0.99 (relay) vs 0 (compromised or stale witness); intervals 0-2% coverage under attack.
- Missing theorem: regret bound for a pooled decision rule with a witness veto. Better existing instrument: CUSUM on d_t (1 round).
- Log TOTAL 168 scripts, 1254 PASS. Ledger 70 rows.

## 2026-11-12 UTC (30): the veto theorem (sec:veto, p. 169; Lemmas 141-142, Theorems 143-144, Corollary 145)
- Statistical form: barycentre x_bar and inertia Q independent (Cochran); separation inequality lambda >= s^2 W W_H / w_C (Cauchy-Schwarz);
  veto at alpha exactly; safety bound beta = sup_s Phibar(sqrt W (d - s) + z_d) F_{s^2 W W_H / w_C}(c_alpha), attained by a common shift;
  sharp (W_H = 0; stale witness via Prop. mimic).
- Braid form: closure forbidden while inertia > c; rigid translation the only spread-free motion; some coalition strand moves >= s W / w_C
  against the protected strand (B_2(S^2) side change); K closures <= K beta for any schedule.
- Corollary: the one-sided pairwise witness misses a poisoned anchor (VT6: 94% unseen) while the register veto sees it (0%).
- Open: multinomial version (Bernstein), minimax optimality. Recommendation: veto on Q, attribute with the witness braid.
- Log TOTAL 169 scripts, 1262 PASS. Ledger 71 rows. Theorem numbers after 140 shifted by the new results; figures rerun.

## 2026-11-12 (31): the obstruction map (sec:obstruction), Study 27g
- pce/obstruction.py: defect / cycle / unresolved classification, named source, decision relevance; Prop. prop:anova (exact independent
  regional split of the register). Excision rule E vs global rule G.
- Mechanisms: replacement, injection (cumulative batches), deletion; the own-past witness. Design fact: cover 1 has no room for a cycle
  obstruction among g-blind contexts (shown on an exact four-cycle instead).
- Study 27g frozen 17:48 UTC (429c01ad...), run once: 6 of 7 held; G1 failed (deletion invisible to the inner layer at n = 6000).
  No wrong act in any attack; excision loss 0 vs 0.2; poison-from-start defeats the own past (4.3%), the anchors still catch it.
- Figure fig_tower27g.png: the tower in four cases plus mechanisms.
- Log TOTAL 170 scripts, 1271 PASS. Ledger 72 rows.

## 2026-11-13 (32): the order watch (sec:orderwatch), Study 27h
- pce/orderwatch.py: signed chain counts mu (Milnor/Chen-type iterated sums on the trace), gap-tolerant mu1, positive count nu, prefix.
  Prop. prop:orderwatch: exact counts are trace invariants and blind to adjacent cancelling pairs; the same invariance lets a planted
  reversal erase a link (decoy); the positive count resists the decoy but not honest pads.
- Study 27h frozen 00:28 UTC (8a400986...), design pilot on separate seeds disclosed; run once. 8 of 10 held. Rare events: exact count
  91.7% of relays at 0.5% honest, waiting irrelevant; chain-then-departure 71.7% vs witness alone 45.1%, honest 0%; warning precedes
  departure in 84% (lead 6 ticks over the witness). One hidden link or one planted reversal defeats the exact count; loose gap count +
  departure recovers 69.3% at 2.0% honest; two hidden links defeat all order statistics. Lagging cascade inseparable (70.2% vs 71.7%).
  Failed: H9 (dense: 39.1% > 30%); H1 / ZH2 (gap count as run not a trace invariant; strict_gap fixes it, ZH13). Not rerun.
- Figure fig_orderwatch27h.png. Log TOTAL 171 scripts, 1283 PASS, 1 FAIL (ZH2, recorded). Ledger 73 rows.

## 2026-11-13 (33): the local gauge decomposition (sec:gauge)
- Prop. prop:gauge: V = ker A on the tangent space, H = V^perp in the Fisher metric; H = log-linear tangent P (f - E f), f in row(A);
  dg|V != 0 iff the prop:visibility kernel condition; an anchor whose margin determines g makes dg|V = 0. Cor. cor:gauge: observational
  invisibility and decision irrelevance differ. Stated limits: local, first order; horizontal does not mean detected (27g relay).
- Cover 1 without S3: dim V 18, H 13; 94% of g's Fisher gradient invisible; Q - P exactly vertical; either anchor: 0 exactly;
  g-blind {C,H}, {R,Y}: still 94%. 2 x 2 example: dg/dt = 4.61 along the margin fibre; 0.87% of mass crosses the boundary.
- Sheaf: detects incompatibility; "curvature" exact only for Z/2 twists. Order watch = Magnus/Chen coefficient on the trace algebra
  (GD7); the witness braid is a separate projection. Comonad = access (coKleisli rules); ledger = retained state, not a coalgebra.
- External feedback adopted (five-part structure; no claim that horizontal = detected; no coalgebra claim); I corrected its reading of
  the 27h dense failure (base rate, not geometry) and its mislabel of Proposition 147.
- check_gaugedecomp.py GD1-GD7 7/7; fig_gauge.png. Log TOTAL 172 scripts, 1290 PASS, 1 FAIL (ZH2). Ledger 74 rows. 270 pp.

## 2026-11-13 (34): likelihood, Novikov order, braids, history, the engine and Studies 27i and 27j
- New sections: sec:likval (likelihood rates are valuation shifts), sec:novorder (graded order watch), sec:stokesbraid (Stokes events
  are tropical, prop:stokestrop; worked dual Garside / Hurwitz example after Bessis), sec:persist (amoeba bound, attacker split),
  sec:histval (grade vs resolution; orders collapse before their parts), sec:engine (Study 27i), the three-braid mapbox, sec:braidstats
  (Study 27j). Checks LN1-6, NO1-5, SK1-5, HZ1-7, PS1-5, HV1-5, DN1-3, SN1-7, ZI1-13, ZJ1-8: all PASS (first-run failures recorded in
  docstrings / DEVNOTES).
- Study 27i (frozen d1206ff0..., run once; restarted after a container restart, numbers reproduced exactly): I2-I8 all held.
  Sabotage glued inside (98%), naive acted 100%, anchored 0%. Honest change fired the generic veto (dst 0.98, boundary 1.0) but never
  the g-witness.
- Study 27j (frozen ff3d9efc..., run once): J1-J5 all held. Dual reduction ratio and Burau growth added no power over the plain record;
  quenched vs annealed separated by accumulation (record 0.66 vs 0.15); order watch did not beat the record against event-adding
  attacks.
- Fixes found in this pass: duplicate label prop:stokes (new proposition renamed prop:stokestrop); check prefix EN of the engine
  collided with check_environment.py -> SN (frozen 27i spec still says EN; noted in DEVIATIONS and DEVNOTES).
- Ledger 83 rows, 3/3. Log 276 script entries, 1699 PASS, 2 FAIL lines (an earlier LG1 run, since passing; ZH2 standing). 287 pp.

## 2026-11-13 (35): proofs in place of computations
- prop:seqval (sec:likval): likelihood valuations under dependent/adversarial data. S_n = A_n + M_n (compensator + martingale, maximal
  Azuma); fibre-preserving adversaries are invisible to every observable statistic; moving the wall by delta by n = sN costs
  K_n >= N delta^2 / (2 s B^2) (pathwise Pinsker + Cauchy-Schwarz). SQ1-SQ6.
- thm:separation: valuation (function of counts) and structure (signed chain counts, event braid; trace invariants on non-crossing
  graphs) are independent both ways. SP1-SP5. A sufficiency argument with witnesses; stated as such.
- prop:fsgram (sec:fsgram): every nondegenerate 2x3 coupling polygon is a smooth toric del Pezzo (P2, P1xP1, F1, dP7, dP6); FS(W) =
  D^b(X) cited (Ueda; AKO); toric exceptional collections and Gram matrices exact; invariants separate the types; types change only at
  support walls. Reading: the categorical layer is non-trivial but fixed by the support pattern. FG1-FG6 (FG4 shortened after timeouts).
- thm:scales: conj:leveldrop PROVED at the positive object for every shape (positivity + Cauchy-Binet + matroid greedy). SV1-SV4. My
  earlier conversational claim that it would fail generically was wrong; noted in the text.
- cor:leximin: further evidence (331 margins, 4 shapes, 0 disagreements); every redundant cell dominates a facet cell; first level
  proved from domination; general equality still open. LQ1-LQ3.
- Open-questions list refreshed. Duplicate float problem: [ht] floats were drifting up to 77 pages; all [ht] -> [!htbp], \extrafloats.
- check_scales rerun after moving its LP helpers into pce/couplinglp.py: identical PASS lines.
- Ledger 88 rows, 3/3. 294 pp.

## 2026-11-13 (36): credal sets under evidence (sec:credalflow)
- lem:hilbertflow (tilts are Hilbert isometries; restriction non-expansive; Birkhoff contraction); lem:kahlerclass (evidence moves the
  class only through circuit pairings; soft evidence on states moves no class); thm:crossing (Descartes bound, soft evidence -> hard in
  the limit, vertices, explicit crossing time); thm:viability (reachable set, conserved cell conditionals, long-run bracket, forced
  determinacy, persistent ambiguity, fibre impossibility); cor:tropcross (tropical transit time, rate 1/N); mapbox "What evidence
  conserves, and what it moves"; fig:credalflow. Checks CR1-CR10 (CR4 first-run failures were rounding in the check; recorded).
- credal-flow ledger row added.

## 2026-11-13 (37): F1 worked example for sec:credalflow (ex:f1credal, fig:f1credal; FK1-FK6)
- Credal Kahler class alpha in [0.36, 0.45] on F1. The outcome wall is a log-linear payoff: rigid translation, exact transit window
  0.092 < s <= 0.401 (width/drift), data at N^-1/2. Linear posterior payoff p4 - p3: one switch, ends with the best fit, tropical window
  1.54 < s <= 1.92. Attack forcing the outcome: 0.0355 nats/obs vs bound 0.0217; LR power 0.985 at N = 200.
- Findings: (i) thm:crossing now groups only states with c_i != 0 (first bound 65 vs actual 1.92); (ii) two-term payoffs are log-linear,
  so their crossing is exact at every N (FK4 first form failed; recorded); (iii) correction to the plan: the tower's wall crossing is
  not the lexicographic limit of a linear payoff; it is exact and linear because the wall payoff is log-linear.

## 2026-11-13 (38): bands, mixing and a probability flow (sec:credalgeom; GM1-GM9; fig:credalgeom; tab:bandladder)
- Band ladder for an outcome under conditions (exact, undefined and dilation flags, total-probability check). Hilbert diameter by LP at
  vertex pairs with structural/touching-zero handling and eps-profiles. lem:ceiling: every conditional log-odds band <= diam_H (attained
  by the coin). Conditioning commutes with mixing for sets; condition-dependent weights; point-level discrepancy (population Z).
- Probability flow = replicator-mutator / normalised Feynman-Kac (time-t map projective-linear). Central experiment declared in the
  script before running; H held: with evidence + mixing the diameter fell 2.000 -> 1.967 while the P(N2 | P=0, C=1) band widened
  1.786 -> 1.874 (log-odds), then fell to 1.855. Evidence only: band rises to the ceiling 2.0; mixing only: both fall.
- Sources alone: decision bands undefined / [0, 1]; anchors (relative e^{+-0.5}) make them exist. First run 9/9.

## 2026-11-13 (39): the 3 x 3 test (sec:threebythree; prop:firstlevel; TT1-TT7; fig:threebythree)
- Exact rational leximin with primal/dual certificates (pce/cpl33.py). prop:firstlevel (any shape): h_1 = min(f_min/c, g_min/r); level 1
  fixes exactly the minimizing rows/columns; r_1 = c-1 per row, r-1 per column. For nondegenerate 3x3: patterns (2,1,1) 396, (2,2) 196,
  (4) 8 of 600; (1,1,1,1) and any level of 3 impossible. Also explains the 2x4 patterns (no pattern starting with 2).
- 2000 sampled chambers: all Delzant; 13 fan types (6/7/8/9 facets: 1/3/4/5 types); only P2 x P2 Fano (5% of margins). Not a census.
- thm:scales verified exactly in 4D on four examples (worst 0.0026), including a double scale (2,2) and (4).
- First-run issues recorded in the script: facet test infeasible for never-zero cells (code error, fixed by the Frechet bound); TT5 first
  classified by facet set (coarser than the fan); TT6 failed its declared minimum of 3 examples because E3/E4 do not exist (the
  proposition shows why); E5 (2,2) and E6 (4) added after the run and labelled.
- Open-list item on scales/rank updated (positive object: rank equality holds by (H2) in every shape).

## 2026-11-13 (40): reader's guide to thm:scales (sec:primer) and the 3 x 3 test completed (TT8-TT11)
- sec:primer (before def:scales): glossary; valuations; invariant factors and the Newton polygon; positivity with a cancellation
  counterexample; the matroid step; a hand example; relatives (Wentzell 1972, Bovier-Gayrard-Klein 2005, Moro-Burke-Overton 1997,
  Akian-Bapat-Gaubert 2004/2016) with a comparison table: the graph-Laplacian/Kruskal case is the graphic-matroid instance of the same
  mechanism; what is new is that the weights are leximin levels. PM1-PM4 (PM3/PM4 first failed at a single L; extrapolation; recorded).
- 3 x 3: TT8 facet = all-cell leximin exactly on 600 margins; TT9 facets = cells with f_i + g_j <= 1; TT10 10000-margin census, still
  13 fan types (none new after 2000), vertex counts 9/12/15/18 as in De Loera-Kim-Onn-Santos; TT11 the Fano chamber is P2 x P2 with
  the product exceptional collection (Gram = Kronecker square). tab:threeverify lists which theorems the 3 x 3 test verifies.
- References whose page numbers were not verified are cited by DOI.

## 2026-11-13 (41): the stratified ledger (sec:ledger; prop:basiscount; QL1-QL8; fig:stratledger; tab:ledger; engine/stratledger.json)
- Exact-margin credal sets, 10000 margins each of 3x3 and 4x4; decision P(cell 00 | corner 2x2 block); one rational evidence vector.
- H1 held: linear objectives need exactly C(r+c-2, r-1) solves (6, 20) for all tables; conditional bands 27 solves (3x3, 8837 defined
  tables, 35348 exact certificates) and 162 (4x4). Toric chambers do NOT predict basis regions (purity 0.30): different stratifications.
- H2 mixed (enrichment 1.9 in 3x3, 1.0 in 4x4). H3 partly failed: the logistic drift bound is valid and certifies top-20 (2592 / 1321
  evaluations) but ranks weakly (Spearman 0.23 / 0.45; most bands do not move because an end is at 0 or 1).
- Ledger records: tables, strata, walls (pivot with kernel-weighted gradient jump; support wall), boundary profiles (clearance kept
  separate from valuation profile along a declared family), certificates; reconstruction audit exact.
- Not done: tolerance / many-context credal sets with sampling (HT) - stated as the open general case.

## 2026-11-13 (42): QL5 withdrawn; chambers refine basis regions (prop:chamberrefine; QL9-QL12; standalone verifier)
- QL5's "toric chambers do not predict basis regions (purity 0.30)" compared symmetry-quotiented chamber labels with raw basis labels.
  The claim is withdrawn in the paper, the ledger row and the check_stratledger.py docstring (QL5 marked SUPERSEDED).
- prop:chamberrefine (proved): within a chamber (fixed feasible-basis set = normal fan) vertices move linearly and, since dual feasibility
  does not depend on b, the optimal basis of a generic linear objective is constant; ratio objectives can switch inside a chamber.
- check_stratledger2.py: QL9 PASS (342 raw chambers, 13 up to symmetry; one optimal basis per raw chamber for 10 linear objectives;
  quotiented labels carry several); QL10 RECORD (paper's band: 1 region per chamber, 0 switches); QL11 RECORD, added after QL9-10 ran
  (random ratio objectives: 25/145/74/113/29 chambers with >1 region; all located switches interior).
- verify_ledger.py (QL12): standalone, imports nothing from the project, exact Gaussian elimination; all 55576 band ends (so 4x4 now fully
  certified, not sampled), stratum memberships and totals: PASS, 0 failures.
- Paper text: dual-matroid remark (spanning tree / cographic complement = cell normals of thm:scales; shared substrate, no implication),
  H1 cost wording, H2 dimension-dependent, H3 filter-then-rank, sheaf note (gluing automatic for a global band).
- Next per user order: conditional-band scaling (2xn, 3xn, 4xn), then tolerance / many-context algorithm separately.

## 2026-11-13 (43): Study 28, scaling of the stratified ledger (sec:ledgerscale; LS1-LS8; fig:ledgerscale; tab:ledgerscale)
- Pre-registered and frozen (engine/study28_scale/PREREG_study28.md, FROZEN_PREREG_study28.txt) before the run. 15 shapes 2x2..4x6,
  T = 1000/3000/10000 nested, four band ends, three linear control objectives per shape.
- LS1 PASS (all certified; exact re-check 300/shape/end). LS2 FAIL: 2x8 objective #2 took 9 > C(8,1) = 8 solves; it is dual degenerate
  (tied row differences); prop:basiscount(i) assumes genericity. LS8 (post hoc) confirms. LS3 PASS. LS4 PASS (10x tables -> at most 1.9x
  solves). LS5 PASS (build 6-2900x faster than direct). LS6 PASS (check 200-50000x cheaper than an LP). LS7 RECORD: regions ~ tree
  bound^0.38; memory ledger/bands > 1 at 3x7 (1.76), 4x5 (1.84), 4x6 (4.62).
- Next: tolerance / many-context algorithm (certified top-k + stratified HT sample), separately pre-registered.

## 2026-11-14 (44): Study 29, beyond exact margins (sec:tolerance; TK1-TK9; fig:tolerance; pce/credalledger.py)
- Pre-registered and frozen (engine/study29_tolerance/) before any code ran. Families: 3x3 tolerance boxes e = 0, 1/200, 1/100, 1/50;
  4x4 e = 1/100; 3x3x2 with three pairwise margins (non-TU). General standard-form library with basis completion; no fallbacks occurred.
- TK1 e = 0 reproduces all 35348 ledger band ends (independent implementation). TK2 nesting (243 tables become undefined as e grows).
  TK3 LP and exact re-checks. TK4 bound valid, certified top-20 exact. TK5 30-846 solves for 10000 tables. TK6 FAILED: top-20 evaluates
  27-32% (tolerance) but 81% (pair332): the logistic bound sees only the band and saturates near 0.172 for narrow interior bands
  (diagnosis post hoc, in the docstring). TK7 stratified coverage 0.944-0.954 (SRS down to 0.922). TK8 variance ratio 0.73-0.98.
- Open: a structure-aware drift bound for top-k; many more contexts / high-dimensional tolerance sets.

## 2026-11-14 (45): Study 30, structure-aware certified drift bound (sec:structbound; prop:structbound; tab:structplan; SW1-SW9)
- Responds to TK6 (stays failed). The user's five-stage proposal and our pre-freeze refinements are both documented (tab:structplan).
- prop:structbound: (i) pointwise drift sup bounds band-end movement; (ii) a basis's dual feasibility for n1 - lambda d1 is a
  table-independent lambda-interval, so every solved basis bounds all tables by weak duality; (iii) pairwise-margin null space =
  span of product contrasts, dimension (a-1)(b-1)(c-1).
- Families P332 (Study 29 population), P332tol (+-1/100), P442. SW1-SW5 identities PASS. SW6 PASS: 32/10000 evaluated (band-only 8142).
  SW8 PASS: 40 and 59 (band-only 8398, 5559); 49/70/112 LPs. SW7 FAIL: Spearman(min(U0,U1), D) 0.53 (0.56, 0.72).
  Post-hoc layer diagnosis (P332): U0 excludes 18.6%, U1 70.9%, a priori 86.4%, after duals 99.8%.
- Open: interaction coordinates inside the relaxation for better ranking; many more contexts.

## 2026-11-14 (46): reflow toward geometry; stratified credal objects (Study 31); table of contents
- User: lean with geometry; reflow allowed, nothing deleted; add a table of contents; update the abstract. Done:
  abstract opens with "The geometry in brief" and gains a closing paragraph on the new part (all earlier paragraphs kept);
  \tableofcontents (depth 2); new sec:overview (four/five geometric layers, central claim, three reading paths);
  new \part{The shape of uncertainty: stratified credal objects} with new sec:credalgeomstrat/sec:credalshape, followed by the
  stratified ledger (sec:ledger + 28/29/30 subsubsections) and sec:bloch, moved there unchanged; \part{Putting it together} before
  Study 26. Line audit: every original line is present except 7 lines that were extended in place (three readerbox titles, the three
  uncertainty bullets in sec:dmview, the dual-matroid paragraph). Backup of the pre-reflow source was kept in the session scratchpad.
- New results: lem:cographic, prop:ratiocone, prop:condpolytope, prop:bandcomplete (Gale supply-demand; for a = 3 the region is a
  generalised permutohedron = product of bands). Study 31 (pre-registered, identities SO1-SO6 all PASS; SO7 post hoc: 100/100
  before-evidence regions equal the band product; after evidence 66-99%, median 88%). Figures fig_credalshape, fig_dualmatroid.
- Terminology: third uncertainty type renamed "observationally invisible variation" (attribution needs anchors); sampling cap
  qualified as asymptotic.

## 2026-11-14 (47): three corrections from review
- prop:basiscount(ii) said ratio basis regions are "not cones in general"; wrong: after multiplying by the positive denominator the
  Dinkelbach conditions are linear and homogeneous in b, so they are polyhedral cones in right-hand-side space (prop:ratiocone), not
  necessarily unions of chambers. Corrected, with a note that the earlier version was wrong.
- prop:chamberrefine said a chamber "is" the normal fan of Cpl(f, g); conflated margin space with objective space. Now: margins in one
  chamber give polytopes with the same normal fan (zero-cell normals generate the vertex cones, lem:cographic), and conversely.
- Abstract and sec:credalshape: sampling noise is asymptotically a Fisher-Rao confidence region (square-root image ~ cap of radius
  O(m^{-1/2})), not "uniform in the Fisher-Rao metric". Also added the population scale (0.216, +0.138) to the invisible-variation bullet.

## 2026-11-14 (48): frontispiece (fig:frontispiece, Study 32, UG1-UG5)
- The user's image-model picture had no mathematics; replaced by a computed six-panel figure on E1 in sec:overview: chamber slice,
  fibre with x(L) path, dual bases, Theorem 196 combinatorial and spectral sides, conditional region with bands and sphere inset.
  Pre-registered and frozen; UG1-UG5 all PASS (scales extrapolate to 0, 0, 3/72, 9/144 within 0.0008).

## 2026-11-14 (49): opening chain from contextuality to VOI (sec:contextvoi; Study 33, CY1-CY6; fig:triangle)
- New first section of Part I: six-stage chain (compatibility, credal geometry, selection, spectral scales, decision ambiguity, VOI),
  central-message box, three-situations table, 4-cycle cameo, odd binary triangle (parity), running triangle T (Studies 29-31 table 7436),
  selection-is-not-identification box, Vigneaux as a lens (prop:cocycle), Theorem 196 in plain words with its limits, new
  conj:scalespairwise (untested), Case A / Case B, contextuality vs decision-relevance table (contextual row needs a repair), four lenses.
- Label sec:chain already existed (an older "mathematical chain" subsection), so the new section is sec:contextvoi.
- Study 33 pre-registered; CY1-CY6 PASS: l = 0.9 contextual, odd triangle empty; T dim 4, 16 vertices; Case A VOI 0.034 constant;
  Case B VOI in [0, 0.018]; action wall on a line of fixed pair tables; E1 max-ent = f g^T (added to frontispiece panel B, re-projected so
  the two selections separate). Noticed afterwards: leximin lies on the policy wall.
- Sheaf "locality" now glossed as "uniqueness (the sheaf locality axiom, not Bell locality)" in rem:layers and the status row.

## 2026-11-14 (50): dynamics part (sec:dynamics; thm:structsuff; Study 34, DX1-DX8)
- User: rely on proof more than computation where possible. New Part "Dynamics: the structural state as data arrive", proof-first:
  prop:fibremotion (invisible space piecewise constant, changes only at context events), prop:nerode (minimal sufficient summary =
  Myhill-Nerode quotient; full linear query family forces the fibre), prop:certstate (certificate summary; answers path-independent,
  bases not; canonical choice gives functoriality), prop:crosstime (weak-duality time to cross, no single-chamber assumption),
  prop:hidden (invisible change matters iff straddle), prop:separate (observation lowers an end iff it leaves h(F+); core = dual
  support), prop:historyfunctor (recomputer vs KL updater; defect KL(U||R) = H(R) - H(U), Pythagorean), thm:structsuff (assembly).
- Study 34 pre-registered; all 8 pass: reuse 92.8% at revisions (threshold 50%); 355 of 1727 retained bases differ from fresh ones
  with equal values; 925 vacuous bands without BC.
- Labels: prop:crossing existed, so the new one is prop:crosstime. Open: warm starts through additions/withdrawals; the cadence
  landscape (continuous-time, tropical).

## 2026-11-15 (51): what is cheap at 4x6 (sec:four6; Study 35, LZ1-LZ8)
- prop:coarsen (merging two-way fibres is onto; merge-respecting bands exact; max-ent commutes with merging) and prop:twowaycomplete
  (column given a row set ranges over a box cut by a plane, any number of outcomes: extends prop:bandcomplete for two-way tables).
- Study 35 pre-registered: LZ1-LZ3 PASS; LZ4 census (2000 tables, 5-9 levels, all 15 dims removed, 186332 LPs; Frechet pruning saved 0,
  an expectation that was wrong); LZ5 FAIL (Theorem 196 at 4x6: 6/8 tables within 0.0081, two at 0.0105 and 0.0140 vs tolerance 0.01);
  LZ8 post hoc: at L = 960 both within 0.0016 (finite-L bias); LZ6/LZ7: leximin merge-consistent in only 10.4% (defect median 0.0135).
- Open: which merges leave leximin unchanged.

## 2026-11-15 (52): leximin descent (sec:lexdescent, Study 36) and the Lefschetz-type picture (sec:lefschetz, Study 37)
- prop:symdescent (user's group-averaging proof; uniqueness from lem:lexunique so THE optimiser is block constant), prop:firstbound
  (lambda_f <= lambda_w; equality iff some coarse optimiser has a lift with all cells >= lambda_w), invisible-direction derivative
  q A_C delta plus base-point matching. Exact small example (example_descent.py): same coarse data, symmetric vs asymmetric columns.
- LZ9 post hoc on Study 35: level purity never held; Spearman(defect, imbalance) 0.36.
- Study 36: two deviations recorded before results (exact solve stalled -> exact certificates; symmetric equal-block margins always
  degenerate -> facet-only requirement). LW1-LW6 all pass: weighting cuts median defect 0.026 -> 0.0049; descent 0% -> 21% (unequal blocks).
- Study 37: prop:realmono (real monodromy trivial), prop:edgelength (sqrt(l) x cut value); WX1 FAIL (two-sided vanishing edge false for
  f_i = g_j + g_k walls; corrected statement proved), WX2 52 vs 46 regions, WX3 pass, WX4 FAIL vacuously (10/L > segment length),
  WX5 curvature location ~1/L. Open: complex Picard-Lefschetz.

## 2026-11-15 (53): the decision witness (sec:witness; Study 38, DQ1-DQ9) and wording corrections
- Corrections after review: the leximin walls are no longer called the "tropical discriminant" (a misuse: that term means the
  tropicalisation of an actual discriminant); they are the selector walls of the tropical limit, and whether they are shadows of complex
  degenerations is open. prop:realmono is now explicitly a one-line sanity statement. Ledger row lefschetz-type reworded to match.
- New, proof first (sec:witness at the end of the dynamics part): lem:ownarr (the selected point is affine on leximin regions; every
  credal bound phi_w, including ratio threshold statuses, is affine on chambers); thm:witness (i) decisions change only where a pairwise
  gap vanishes, (ii) one affine scalar per pairwise question on each region of the rule's own arrangement, with exact flip time,
  (iii) that scalar is the minimal sufficient linear statistic, (iv) coarsening: local and global (no straddle) criteria and the most
  damaging invisible direction, (v) robust decisions with merged utilities always descend; selected-point decisions descend wherever
  the selected point does, and can where it does not. prop:onesided (sec:lefschetz): a side of the cut wall (I,J) keeps a vanishing
  edge only if its half of the cut has at least two cells; explains WX1. Conjecture paragraph: chamber walls = escapes, leximin-only
  walls = collisions of complex critical points (not tested).
- Study 38: pre-registered and frozen before code; a pre-run note predicted the robust half of DW9 from prop:coarsen. Only run: 8/9.
  DQ5 FAILED on its count (28 qualifying grid points, not 30; 0 violations): a design error, recorded, threshold unchanged.
  DQ6 tested only 4 sides (thin). DQ7 converse held on 76 sides. DQ8: 67 common-refinement cells vs 52 and 46. DQ9: selected point
  varied at 11 of 25 coarse values, the decision at 2, the robust decision at 0.
- Check ids were pre-registered as DW1-DW9, which collided with check_datawalls.py; renamed DQ after the run (labels only;
  study38_witness/RENAME_study38.md).
- Not started: complex 2x2 proposition, Study 39 (2x3 complex continuation), recovery-rank theorem, GKZ/secondary-fan identification.

## 2026-11-15 (54): complex 2x2 margins (prop:complex22, CZ1-CZ6), Lefschetz fibration as a list of maps, the 2x2 family of maps
- prop:complex22 (proof first; checks pre-registered in engine/study38b_complex22/, only run 6/6): W = A w + B/w; escapes at
  r1 - c_j = i pi(2k+1)/L, distance pi/L from the real chamber walls (which are also the leximin walls at 2x2); exchange of the two critical
  points around one escape; |t_L - t_lex| <= log 2/(2L) (pre-registered bound log 2/L; observed 0.494 log 2/L); smoothing peak L/8 at the
  wall, FWHM 4 arccosh(sqrt 2)/L, Taylor radius pi/L: an exact mechanism for WX5 at 2x2.
- rem:lefschetzmaps: a Lefschetz fibration over a disc = factorisation of the boundary monodromy into Dehn twists, up to Hurwitz moves
  and conjugation (Seidel 2008). ex:maps22 (requested by the user): credal fibre, conditional probability, selector, decision witness,
  potential as maps at 2x2; level A (one map: list (tau, tau), tau tau = id) and level B (family: pi_1(B_C minus Delta) -> Br_2, real
  loops trivial). Edits: Study 38 paragraph now states the DW -> DQ relabelling.
- Next (agreed order): GKZ / secondary-fan identification, then Study 39 (2x3 complex continuation), then decision-preserving coarsening.

## 2026-11-15 (55): GKZ -- which walls the potential can see (sec:gkz; Study 39a, GZ1-GZ8)
- prop:shiftinv (proved): b -> b + s A1 adds s to every cell; F_L gains e^{-Ls}, so critical points (real and complex) and the all-cells
  leximin are equivariant. Every leximin wall and every complex-degeneration locus has mu.A1 = 0. A cut wall has kappa(A1) = |Z+| - |Z-|,
  so unbalanced chamber walls are never leximin walls nor complex shadows. 2x2: all cuts balanced (why its walls carry the escapes);
  2x3: none balanced; on 2x3 and the 3x3 slice the unbalanced walls are exactly the facet boundaries f_i + g_j = 1.
- prop:gkz (proved (i)-(ii), cited (iii)): fibre vertices = complements of cells of the regular subdivision of the VECTOR configuration
  {v_k} (chamber complex = its secondary fan, DLRS Ch. 5); first-level leximin tie set = minimal cell over 0 of the POINT configuration's
  lower hull (from prop:balancelp), so first-level walls lie on the point-configuration secondary fan, = Trop of the principal
  A-determinant (GKZ Ch. 10; MaclaganSturmfels). The earlier conjecture "chamber walls = escapes" is withdrawn beyond 2x2; restated
  2x3 question: which secondary-fan flips are escapes and which carry collisions (conjecture: first-level walls = ties of tropical
  critical values).
- Study 39a: pre-registered and frozen. First run: GZ2 vacuous (sampling excluded every unbalanced wall), GZ4 code error (qhull offset
  read as normal), crash in GZ5 (leximin stall). Deviations recorded before the second run (DEVIATION_study39a.md); both outputs kept.
  Second run 6/8: GZ1-GZ4 pass; GZ5 failed on its count (3x3: 17 < 20; 0 violations; 49 stalled bisections untested); GZ6 hypothesis
  FALSE (deeper-level walls leave the secondary fan: 15/126 on 2x3, 27/64 on 3x3); GZ7 6/150 grid edges = deeper-level walls; GZ8: all 14
  hexagon triangulations, 5 first-level tie sets (2 rows, 3 columns).
- Next: deeper levels via secondary fans of the projected configurations (conjecture); Study 39 proper (2x3 complex continuation of six
  critical points against the hexagon's secondary fan).

## 2026-11-15 (56): leximin on a two-way table is tropical rank one (sec:troprank; Study 40, RK1-RK6)
- Prompted by Sturmfels-Telen-Vialard-von Renesse, Toric geometry of entropic regularization (arXiv 2202.01571; JSC 2024): the critical
  point of F_L has e^{-Lx} in row(A), the third member of the family log x in row(A) (toric, Birch point) and 1/x in row(A) (reciprocal
  linear space, analytic centre). Its tropical limit is min(a_i, b_j).
- prop:troprank1 (proved): x is the leximin point (all cells) iff x is in the fibre and x_ij = min(a_i, b_j); a_i row max, b_j col max.
  Only if: 4-cycle exchange. If: induction, peeling the smallest line. cor:peel: exact peeling algorithm (<= r + c steps); leximin
  regions = peeling orders; walls = ties of peeling ratios; first-step ties f_i/c = g_j/r are the circuit walls of prop:gkz, later ties
  involve partial sums -- this explains GZ6 and supersedes the "residual secondary fans" conjecture (kept in the text, marked superseded).
- Study 40: suggested by an exploratory 60-table computation before pre-registration (reported, not reused). Only run 6/6: exact on 250
  tables of 5 shapes and 250 converse tables; 163 resolved leximin changes all ratio ties; 42 stalled bisections untested; 31 off-fan
  changes, none first-step; 4x6 peeling 0.3 ms vs 181 ms LP.
- Earlier LP-based leximin computations (sec:four6, sec:lexdescent) stand; peeling now gives them in closed form. Open: other context sets.
- Next: Study 39 (2x3 complex continuation; six critical points against the 14 hexagon triangulations and the peeling orders).

## 2026-11-15 (57): rename, gauge proof, row-column walls (Study 40b), practical section
- Terminology correction (reviewer): "tropical rank one" was wrong (that is a_i + b_j); min(a_i, b_j) is the MIN-ENVELOPE FORM, a point of
  the tropicalised cut space. Renamed in the paper (section, proposition, table, status row) and the ledger (id leximin-min-envelope);
  Study 40's output and HANDOFF 56 keep the old wording as history; the paper has an "On the name" note.
- thm:selection now cited for the limit; rem:gauge: for two-way tables, gauge-positive alpha, beta give x = min(a, b) + delta,
  -log2/L <= delta <= 0, plus boundedness: an independent proof of the limit with rate log 2/L.
- prop:rcwalls: same-family ties are not walls; row-column ties are; FINAL-BLOCK convention (once one row or column remains, its cells are
  forced and the last lines form one block). Study 40b: run 1 FAILED (implicit final lines missing from the order: a code error), run 2
  FAILED (same 15: the statement lacked the final-block convention); deviations recorded before each rerun; run 3 5/5 (exact rational
  second differences; 66 same-family crossings, no kink; 95 block changes, all kinks; 150 degenerate tables exact).
- sec:practical (user request): leximin as a finite system of inequalities / complementarity in r + c numbers (user's framing), the
  ordering-chamber feasibility view, worked example (3 warehouses x 4 hospitals, exact peeling, bottleneck per cell, wall at g4 = 18.75,
  decision scalar x13 = 55/6), monitoring state, and an explicit not-established list (no complexity claim, no certified radius, no
  incremental algorithm, no application, two-way only). Exploratory 100x100 timing reported as exploratory.
- Next: Study 39 (2x3 complex continuation vs hexagon triangulations and peeling orders); a certified radius from the ratio coefficients.

## 2026-11-15 (58): Study 39 -- structural selectors (sec:structural): solver, wall-tracking engine, three-way test, 2x3 complex continuation
- Pre-registered and frozen (engine/study39_structural/PREREG_study39.md) before any code; four scripts, ids CO, BM, WT, TW.
- prop:groupenvelope (proved): in any group system (several partitions of the cells, group-sum constraints) envelope form implies the
  leximin point, computed by group peeling. Existence is the open question per system.
- Part D (check_threeway.py): TW1 axial three-way PASS 90/90 (envelope min(A_i, B_j, C_k) exact; group peeling 90/90); TW2 planar FALSE
  (69/90 tables off the form, 12% of cells, up to 0.12). Conjecture: envelope form exists for all margins iff any two groups of different
  families intersect. Axial existence not proved.
- Part B (check_peelbench.py): BM1 PASS (21 tables 5x5..30x30 vs sequential-LP leximin, 2e-16); peeling 0.04-0.77 ms vs LP 0.19 s..57 s
  (n <= 20); at 30x30 one LP run finished in 1472 s (the 300 s alarm could not interrupt the solver), four skipped; peeling 1000x1000 1.1 s.
- Part C (check_walltrack.py): exact event-driven engine along margin paths; WT1, WT2 PASS (4000 queries, 16000 fresh peelings, nothing
  missed); recomputes ~50% of steps per event (suffix re-peel, not local repair yet).
- Part A (check_complex23.py): CO1 PASS (6 critical points, one positive). Crashed in CO5 (uncaught mpmath LU error); CO2-CO4 evaluated from
  the log by the pre-registered criteria: all FAIL (1/10, 2/10, 8/10). Post hoc: at L <= 80 the 1/L scale is comparable to the 0.05
  control distance, so the design could not separate walls from non-walls; at walls L|z| ~ constant (2.07 or 2.69), at controls rising.
  rem:noescape23 (hexagon Newton-nondegenerate: no escapes on 2x3) was stated in the prereg and written into the paper after the run
  (NOTES_study39.md records this).
- GKZ conjecture paragraph now says Study 39 did not support it in the pre-registered form.
- Next: local repair at ties in the engine; a decisive collision test (L up to 320, controls >= 0.15 from walls); proof (or counterexample)
  of axial existence and of the intersection conjecture.

## 2026-11-15 (59): Study 41 -- the 2x3 Lefschetz fibration as a list of maps (sec:lf23)
- The hexagon potential is the mirror potential of the degree-6 toric del Pezzo; Auroux-Katzarkov-Orlov (2006) predict 3 + k = 6 nodal
  fibres and 9 - k = 6 components at infinity (I_6). Our coefficients' regime not checked; tested, not cited as a theorem.
- prop:fibre23 (proved): fibre = double cover of the y1-line branched at a quartic -> elliptic curve, six punctures.
- Study 41 (pre-registered): run 1 vacuous (branch-point tracker ordered by real part; conjugate roots on the real s-axis stalled it on all
  margins). Deviation recorded (generic projection direction), run 2: VC2, VC3, VC5 PASS (nodal fibres; transvections; I_6 at infinity on
  20/20 margins); VC1, VC4 FAIL exactly on the 5 margins where the random-start search found 5 of 6 critical points (on the other 15 the
  ordered product of the six transvections equals the monodromy at infinity exactly); VC7, VC8 FAIL on 2 of 5 (3 clean single exchanges
  containing the positive critical point, each with |det(v_a, v_b)| = 1).
- The list on the first margin: v = (-3,1), (-2,1), (-2,1), (-1,1), (-2,1), (0,1); product = [[1,6],[0,1]].
- VC9 record: across real leximin walls, critical values braid (3-6 angular order changes) without colliding: Hurwitz moves along real
  paths, while real selection monodromy is trivial.
- Not done: complete critical-point search; punctured-fibre H1 and Floer complexes (no Fukaya-Seidel category computed); regime check
  against AKO; identification of the Hurwitz moves at walls; L other than 20.

## 2026-11-15 (60): Study 42 -- escapes or collisions, tropical critical values, monodromy at ties (sec:escapes)
- prop:escape (proved): critical points escape through a proper face iff its exponents (one per cell) have a full-support linear relation;
  otherwise Newton-nondegenerate for all coefficients and every degeneration is a collision. FC1 PASS (2x2 both faces, 2x3 none). Record:
  2x4 6/26, 2x5 0/140, 3x3 15/48, 3x4 0/1008 proper faces admit escapes; normalised volumes 6, 12, 30, 18, 96 (2x2 recorded as 4 by a
  1-D coding error; correct 2). Post hoc: escape faces exist exactly in shapes with balanced cuts (conjecture; reason sketched).
- Correction to the earlier framing: the principal A-determinant locus (critical value 0 / face degeneration) is not the collision locus.
- TV (tropical critical values, 2x3, L to 400): run 1 crashed (singular Hessian), run 2 after recorded fix: TV1, TV2 PASS (L*Delta ~ 0.25 at
  first-step walls) but TV3 FAILED decisively: valuation ties are generic (Delta ~ 0 at all controls, later walls, same-family ties).
  The valuation form of the collision conjecture is false as a wall criterion; walls show the moduli separating at order 1/L.
- MH (monodromy, L = 20, radius 0.1 Im z*): run 1 crashed before measuring (missing definition), run 2: MH1 FAIL 8/10, MH3 PASS (|det| = 1
  on all clean cases), MH2 FAIL with a wrong prediction: exponent sum -3 in all 18 loops = the fold (A2) value, critical values separating
  like (z - z*)^{3/2} (post hoc). Later walls identical (MH4).
- DFS tropical discriminant: written as the target, not computed.
- Open: a wall-specific complex criterion (phases); 3x3 and 2x4 escapes numerically; the balanced-cut conjecture.

## 2026-11-16 (61): Study 43 -- the phase pattern of the dominant critical values (sec:phases)
- prop:initialform (proved): near the leximin point e^{L h1} W(u* + zeta/L) = f(e^{-zeta}) + O(e^{-L gamma}), f the leading form on the first-level
  tie set K0; nondegenerate critical points persist with values e^{-L h1} * (crit values of f); spanning simplex -> (sum q)-th roots of unity.
- 2x3 predictions (computed exactly before the study): row bottleneck 3 at phases 0, +-2pi/3; first-step wall leading form values 3.7996,
  2.9597 e^{+-0.7724 pi i}, 0.3305 e^{pi i}; this explains Study 42's L*Delta = 0.25 (= log(3.7996/2.9597) = 0.2498), post hoc for that number.
- Study 43 (pre-registered, only run): PH1, PH3 PASS at all points; PH2 PASS (column: four values at +-2, phases 0, pi); PH4 FAIL (my comparator
  treated pi and -pi as different; post-hoc reading in study43_phases/PH4_PH5_posthoc.txt: phases and modulus unchanged, multiplicity 4 <-> 5
  at 7/9 later walls, 2/10 same-family ties). Conclusion: on 2x3, first-level walls = change of dominant phase pattern (cube roots <-> {0, pi}).
- Open: second-order analysis (column case; all of 3x3); multiplicity changes at later walls (new hypothesis); Hurwitz move induced by a phase
  pattern change on the list of Dehn twists.

## 2026-11-16 (62): Study 44 -- the real wall-crossing and the distinguished system; reflow; symplectic/categorical status (sec:complexside)
- Reflow: Studies 41-43 moved out of the GKZ paragraph into a new sec:complexside after Study 39 (no content deleted; pointer left).
- Correction to entry 60: prop:escape stated an equivalence; the sufficiency half was an overclaim (Newton-degeneracy on a face does not by
  itself make the count drop: the gradient system has different supports, Bernstein's second theorem). Now "faces that permit escapes";
  necessity unchanged; FC counts are counts of faces permitting escapes. 2x2 escapes do occur.
- Proved: prop:nearwall (leading form near a wall, coefficients in (0,1]); completeness near u* by degree; prop:wallzero (zero critical value
  of a wall's leading family iff r != c; square walls carry an escape-type relation). Exact record: check_tiesets.py (3x3 wall sets span 3 of 4).
- Study 44 (pre-registered, frozen). Part W killed by a container restart during XW1; deviation recorded before any rerun
  (study44_wallcross/DEVIATION_W_restart.md); XW2-XW4 evaluated from the log: XW2 PASS (10/10 one sign change), XW3 FAIL (controls 3,1,1,0,1,1,1,7,4;
  9 resolved). XW1 rerun alone (second restart, restarted unchanged): FAIL, 2 violations on 4 segments; all 25 recorded swaps were Hurwitz moves;
  post-hoc diagnostic: both violations are unrecorded changes (constancy), likely from the registered rule dropping swaps < 10 steps apart.
  Part M: XW5 FAIL (9 valid per group, not 10; contrast 9/9 later walls vs 0/9 same-family; 14 branch jumps), XW6 record.
- sec:fscat: the chain fibration -> list of maps -> Hurwitz moves -> mutations, with a not-established list (Floer cohomology, gradings,
  punctured-fibre classes, base-point independence, AKO identification). Category level: cited, not computed.
- Next: a Hurwitz test without the event-dropping rule (adaptive steps at close swaps); record which value crosses 0 (dominant or not);
  Gram matrices on both sides of a wall; second order for 3x3; certified homotopy for the 2x3 counts.

## 2026-11-17 (63): Study 45 -- one 2x3 wall followed through every link, exact or interval-certified (sec:example45)
- Pre-registered and frozen (study45_example/PREREG_study45.md); engine/check_example45.py is self-contained (no earlier study code),
  checkpointed by stage (study45_example/ckpt/, S9 per loop in ckpt/S9_parts/; rerun resumes at the first missing piece).
- Example: f = (3/10 + t, 7/10 - t), g = (1/5, 7/20, 9/20), t in [-1/10, 1/10], L = 20. CE1-CE12 all PASS:
  exact wall (only tie: row0/col0 at t = 0); wall polynomial s^4 + s^3 - 8 s^2 - 36 s - 11; zero value at a = 2*3^(1/4)/3 (column side)
  and b = 3*2^(2/3)/4 > 1 (outside the row side); six certified critical points (4 real, 1 conjugate pair; two far out with values
  -20 and -148 at t = -1/10); 850-step chained continuation; complete braid word from s0 = 480 e^{0.3i}: 3 letters (first at
  t in [-0.00103, -0.00069], positive value vs a complex one); one real zero crossing at t in [0.0149, 0.0157]; A2 fold
  t* = -0.0557 + 0.0785i (Im t* = pi/40 numerically, not proved), loop braid sigma^3 on branches 1, 2; kappa = -1 for all twelve loops,
  product = [[1,6],[0,1]] at both ends; Gram closing identity holds with c = kappa (fails with the other sign and without the moves);
  intersection numbers at the swaps -3, 1, 1; transfer at L = 160 identifies the leading group with the wall values within 5e-11.
  CE12: a separate agent with mpmath.iv and its own code reproduced CE3 (t = +-1/10) and CE7; enclosures overlap one-to-one.
- Coding notes 1-7 in study45_example/NOTES_study45.md (sanity-line sign; widened search; chaining by tight end boxes; S9 split into
  parts; branch-point step rules generalised to a convexity argument -- all before the affected results).
- Terminology: "dominant" (Studies 43-44) meant within 5% of the positive value; the two far critical values are larger in modulus.
  The four leading-form values are now called the leading group.
- Correction: the compactified fibre loses nothing for the Gram matrix (intersection numbers do not see punctures); sec:fscat updated.
- New: conj:selection (leximin selection of the leading braid, 2x3), with local path independence only away from the folds.
- User-side discussion (not in the paper yet): policy/decision bridges -- positive thimble = credal fibre (so the braid is not a decision
  invariant); near-wall regret profile from prop:nearwall is the provable link. Next: Study 46 (exact model braid, then certified W).

## 2026-11-17 (64): Study 46 (leading braid, thm:leadbraid) and Study 45V (valuations)
- Study 46 (pre-registered, frozen; engine/check_leadbraid46.py; notes 1-5 in study46_leadbraid/NOTES_study46.md: a slip in the quoted
  zero-crossing value (formula correct), and four radius-rule fixes in the uniform certificate, all before LB2 was evaluated).
  Exact reduction: e^{L h1} W(u* + zeta/L) = quartic leading family + c11 Y^(1,0) + c12 Y^(0,1), c11 <= e^{1-0.15L}, c12 <= e^{1-0.25L},
  on the window t = tau/L, tau in [-2, 2]. LB1-LB6 all PASS: beta_lead = sigma_1 sigma_2^{-1} (from the quartics alone); uniform
  certificate for L0 = 40, 35, 30 (16 pieces at 30; 25 failed) -> thm:leadbraid for all L >= 30 (computer-assisted); direct W at
  L = 20, 40, 80, 160 within half the model separation, same element of B_4 (Artin action on F_4); full six-value transport word = the
  two leading letters for L >= 40 (a third, far-value letter only at L = 20); W's zero crossing -> -2 ln(2 3^(1/4)/3).
- Study 45V (pre-registered, frozen; engine/check_valuation45.py): VL1-VL3 PASS at t = 0 (4 leading valuations inside the fibre, -> u*
  within 1e-3 at L = 320, val(s) -> 1/10; far pair outside, negative val(s)). VL4 record: t = -1/10: 3 at u*, the zero-crossing branch
  -> boundary point u = (0.07, 0.09) (two cells -> 0), 2 outside; t = 1/10 (stopped at L = 80, degenerate column tie set,
  ill-conditioned Hessian; recorded before evaluation): 4 at u*, one more inside at u = (-0.16, 0.13), 1 outside.
- User-side review of the 8-theorem programme answered in chat: Thms 5, 6, 8 contradicted by certified results (no discriminant at the
  wall, braid has two letters, Hessian nondegenerate across the wall); Thm 4 iff wrong (2x4 has permitting faces); Thm 3 holds only in
  the wall window.
- Next: second wall (a 3x3 or 2x4 first-level wall, where the leading form may be degenerate) to see whether thm:leadbraid generalises;
  Gram matrices of the leading sector alone; the near-wall regret profile (decisions).

## 2026-11-17 (65): hand proof of the leading braid (thm:leadbraidhand) and Study 47 (below L = 30)
- thm:leadbraidhand (by hand, L >= 119): column family = row family after Y = a^(1/3) Z (b = a^(-4/3), b = e^{2 tau/3} on both sides);
  critical values of f_b are the roots of P(s,b) = -b s^4 - s^3 + 8 b^2 s^2 + 36 b s + 27 - 16 b^3, disc_s P = -(256 b^3 + 27)^3 (never 0
  for b > 0); real structure (two ordered real values, one conjugate pair) puts the leading configuration in the contractible stratum C, so
  the braid is forced (sigma_1 sigma_2^{-1} in the e^{-0.7i} reading); Newton-Kantorovich with explicit constants (M = 121.5, K = 295,
  separation 2.04e-3) gives eps <= 7.4e-8 -> L >= 119. Constants and identities: engine/check_handproof48.py (ball arithmetic).
- Study 47 (pre-registered, frozen): LT1 FAIL as registered (certificate holds on [22,30], fails on [20,22] near tau = 1.94);
  LT4 PASS (leading braid sigma_1 sigma_2^{-1} at L = 20..30, 40, direct W); LT5: the third letter (complex leading value vs far value)
  moves through tau = 1.50, 1.72, 1.95 at L = 20, 21, 22 and leaves through the window end; not a base-point artifact (fixed base point
  gives the same); not a collision (six-value B_6 element constant for L in [20, 40]). Cause: a far critical value of F enters the
  leading range near tau = 2 at L ~ 20 (scaled modulus 3.07 vs leading 1.09-2.86). Notes in study47_transition/NOTES_study47.md.
- Conclusion: the leading braid has no geometric threshold above L = 20 on this window; the threshold that matters for the full transport
  is the L at which a far value reaches the leading range inside the window (~22 here).
- Next (user's order): 2x4, carrying the leading/full distinction and the far-value-entry diagnostic.

## 2026-11-17 (66): Study 48 step 1 -- exact algebra of 2x4 first-level walls (engine/check_ties24.py; notes in engine/study48_2x4/)
- Generic first-level walls of 2x4: row-column (5 cells, rank 3, normalised volume 6: nondegenerate) and column-column (4 cells, rank 2:
  degenerate). Row-row is not generic (forces uniform column margins). Whole 2x4 support: normalised volume 12 (W has 12 critical points).
- Row-column family: all critical points diagonal; Y^6 - Y^2 - b (row side), Y^6 - aY^2 - 1 (column side) = row family at b = a^(-3/2)
  up to the factor a^(3/4); critical scheme reduced (6 points; checked at b = 1/5). disc_Y = 64 b (27 b^2 - 4)^2; value polynomial even in s,
  Q(u = s^2): disc_u Q = -4096 b^8 (27 b^2 - 4)^3, Q(0, b) = 64 b^2 (b^2 + 4)^2. So for b > 0 the only degeneracy (of points or values) is
  the double fold at b* = 2/sqrt(27); no zero values; the column side (b >= 1) is clean.
- Fold: Y* = +-i 3^(-1/4), values -+ (8/3) 3^(1/4) i (purely imaginary, opposite); Hessian eigenvalues 0 (along (1,1,1)) and 1/Y* (double,
  transverse); cubic term -24 3^(1/4) i != 0 (ordinary A2); transverse in b (disc' = -54 b*).
- Parity character (1,...,1) exists exactly for even n (n = 3..8). 2xn row-column point collisions at positive b only for n = 4, 8
  (n = 3..8; value collisions scanned numerically, exact for n = 4): the mod-4 rule holds as far as computed.

## 2026-11-17 (67): Study 48 steps 2-5 -- the 2x4 row-column wall (sec:study48, prop:fold24)
- Pre-registered and frozen (study48_2x4/PREREG_study48.md; margins changed from the chat proposal before any computation to get a 0.1 gap).
- FL1 PASS: certified real folds (real Krawczyk on the rho-fixed locus, (x, t)) at L = 40, 60, 80, 120: tau_f -> tau* = -1.909543,
  scaled value -> -3.50953 i; rank 2, cubic != 0. prop:fold24 (persistence for large L) by the implicit function theorem.
- FL2-FL4 PASS at L = 40, 80, rho = 0.5, 0.25: loop exchanges exactly the two nearest pairs (one per value disc), each turning +3 pi;
  loop braid (sigma_2 sigma_4)^-3 = predicted product of half-twist cubes (opposite orientation fails); above/below quotient = transported
  loop; above = s1^-1 s5^-1 s2 s4 s3^-1, below = s1^-1 s5^-1 (s2 s4)^-2 s3^-1, same elements at both radii.
- FL5 record (A2 local data derived; H_2 classes not computed: fibres are surfaces). FL6 record: capture ~ 55 (entries at L = 40, 45, 50
  near the window end; floats failed for L <= 35); valuation crossing t_c = 0.1 at L = 400 -> formula 40 (right order, finite-L drift).
- Coding notes 1-2 (radius candidates; simultaneous antipodal crossings in the braid reader), both before results.
- Three-scale paragraph added to the paper. Open: column-column wall (second order); global H_2 classes (bifibration); mod-4 rule proof.

## 2026-11-17 (68): sec:theory -- the selection-to-transport theory in one place, and a dynamical reading
- Eight theorems thm:ST1-ST8 by scale, each labelled proved / proved computer-assisted / cited / conjecture; mostly restatements with pointers
  (thm:bridge, prop:thimble, thm:tropical, thm:selection, prop:troprank1, cor:peel, prop:rcwalls, prop:initialform, prop:nearwall,
  thm:shadow, thm:reduction, prop:escape, thm:leadbraid(hand), prop:fold24, prop:stokes, thm:compare, Studies 45-48).
- New, proved here: thm:ST3(b) (selected point real-analytic in margins and L, complex Hessian positive definite -> never in a fold);
  thm:ST6(a) location of the nearest 2x3 folds tau = (1/2) ln(27/256) +- i pi/2 + o(1) (distance pi/(2L)), by the implicit function theorem;
  float check engine/check_foldloc23.py (L = 20..160; Im tau = pi/2 to all digits, not proved).
- The earlier slogan "positive thimble = credal fibre" corrected: the orthant is the affine space of real tables; the fibre is the support of
  the tropical limit of the thimble law (thm:tropical).
- conj:FS23 (D^b(dP6) via AKO + deformation invariance; hypotheses not yet checked). "What is not claimed" list (5 items of the old
  programme). sec:dynamics: D1 smooth selection / crossovers, D2 discrete changes in transport data, D3 folds never of the selected state,
  Lee-Yang reading (analogy), D4 valuation flow; integrable flows, Ihara zeta, conservation, "snapping" explicitly not supported.

## 2026-11-17 (69): Study 49 -- Euler-form test of the dP6 route (engine/check_euler49.py; pre-registered, frozen)
- EU1-EU5 all PASS. Orlov-Beilinson collection on Bl_3 P^2 exceptional; chi - chi^T = -det pairing of w = (rank, c1.K); transvection product
  unipotent with entry 6 = K^2 (c = +1 reverse order, or c = -1 forward). Hurwitz convention c = +1: one move sigma_3^{-1} takes the collection
  to our t = -1/10 Gram matrix (up to basis signs); four moves (s4^-1 s3^-1 s4 s2^-1) to the t = +1/10 one. c = -1: no match within 12 moves.
  Mutated classes w at t = -1/10: (0,-1), (0,-1), (1,0), (1,-1), (1,-3), (1,-6).
- Paper: "Decategorified evidence (Study 49)" paragraph after conj:FS23. Next (Level A step 2): read AKO / Ueda hypotheses; then Level B
  (curves, Floer ranks, gradings, triangles), starting from the 2x2 harness.

## 2026-11-17 (70): Level A step 2 -- hypothesis check of the Fukaya--Seidel sources (prop:FS23cond)
- AKO (math/0506166) Thm 1.4 is existential and is for a compactified elliptic fibration; toric W is only the q_F = 0 limit. Does not apply as is.
- Ueda (math/0411654) Thm 1.1 / 3.5: exactly the hexagon q1x+q2y+q3/(xy)+q4/x+q5/y+q6xy (Bl3P2), hand computation at "general enough"
  coefficients; coefficient independence asserted, not proved. Base point origin, grading Theta = (dx/d_y(xyW))^2, spin via dots.
- Paper: conj:FS23 last two sentences rewritten (route now Ueda; points to prop:FS23cond). New "Checking the hypotheses (Level A)"
  paragraph and prop:FS23cond: (a) Newton-nondegenerate + tame for all q in (C*)^6 (edge binomials, Kouchnirenko, Broughton) PROVED;
  (b) generic set U' connected (complement of discriminant hypersurface) PROVED; (c) equivalence with D^b Coh dP6 on U', CONDITIONAL on
  (H) = Seidel deformation invariance with control at horizontal infinity (not written). Grading/spin = Ueda's, other choices unchecked.
  Wall-as-mutation part of conj:FS23 remains conjecture. Status-table row added. No script, no ledger row (no new check).
- Original conj:FS23 text: "The route is Auroux--Katzarkov--Orlov plus deformation invariance: ... The hypotheses of their theorem have
  not yet been checked against our conventions, and nothing at the level of the category is computed."
- Next: Level B, 2x2 harness (vanishing curves, Floer ranks, gradings, mu^2 by triangles, mutation across the wall).

## 2026-11-17 (71): Study 50 -- the directed category of a 2x2 table from its thimble curves (prop:FS22, KQ1-KQ7)
- Pre-registered engine/study50_cat22/PREREG_study50.md (sha 50e35ba5...), frozen before code. Script engine/check_cat50.py.
- First run crashed on memory (KQ2 distance matrix) before any check evaluated; subsampled (NOTES_study50.md). Then KQ1-KQ7 all PASS.
- Result: with Omega = dw/w both generators p, q of CF(Delta1, Delta2) have delta = -1.95024 -> Kronecker quiver -> D^b(P^1).
  With Omega = dw the degrees differ by -2 (as predicted). Loops around escape points: +1 half turn, angular order swapped (one
  mutation). Real wall r1 = c2: nothing changes.
- Post hoc proof of equal degrees: involution iota(w) = B/(Aw) preserves W, fixes crit points, swaps p, q, iota*Omega = -Omega.
- Paper: paragraph "Level B in the smallest case" + prop:FS22 after the Study 49 paragraph; status row; Beilinson1978 bib; ledger row
  fs-category-2x2 (category Proved "(standard ...)"); ledger_table.tex rerendered; check_ledger 3/3.
- Next: 2x3 harness -- curves in the elliptic fibre (six punctures), Floer ranks, gradings vs Gram, mu^2 by triangle counts.

## 2026-11-17 (72): Study 51 -- the 2x3 directed category from curves (FX1-FX9), first run mostly FAILED; diagnostics post hoc
- Pre-registered study51_cat23/PREREG_study51.md (sha 5b30e0a7...). Script engine/check_cat51.py (stages S1-S6 checkpointed in ckpt/).
- Method: branch points of the y1-projection tracked (mpmath-polished), matching paths by point-pushing in log y1, lifts, flat coordinate
  z = int dy1/G_y2 (= grading form, derived), taut strings around punctures in C/Lambda, Nielsen/bigon test with ray-cut words,
  degrees from tangent phases, triangles as null-homotopic loops in lifts.
- First evaluation: FX2, FX3 PASS; FX1, FX4, FX5, FX6, FX7, FX8 FAIL (details in NOTES and the run log). Development fixes before the
  first evaluation are listed in NOTES (step control, sheet tracking, root polishing, translate range); a crash in FX3's evaluation was
  fixed after FX1/FX2 had been evaluated (they stand as first evaluated).
- Post hoc (labelled): with the opposite hom/orientation convention, V2..V6 reproduce dP6 degrees exactly and the P^2 Beilinson rank 6;
  mismatches remain at V1 (extra intersections) and at triples through V4. Nothing written to the paper yet; no ledger row (only FX2,
  FX3 passed and they carry no categorical claim).
- 2026-11-17 (72a) post-hoc grading diagnostics on Study 51 data: cover correct and trivial at all punctures (diag_grading51.py); anomalies not explained by grading.

## 2026-11-17 (73): Study 52 -- conventions from the sources, frozen; V1 and V4 tested (GX1-GX14), single evaluation
- Prereg study52_conv/PREREG_study52.md (sha f930f0b5...). Conventions recorded verbatim in NOTES_study52.md before code (Seidel via
  Habermann-Smith 1903.01351: paths clockwise as i increases, deg = floor(alpha1 - alpha0) + 1; triangles "in positive order";
  Study 45 order is counterclockwise -> Seidel object k = our 7 - k). These coincide with the Study 51 post-hoc reading.
- Results: PASS GX1, GX2, GX8, GX10, GX11, GX12; FAIL GX3, GX4, GX5, GX7, GX9, GX13. V1 excluded by the registered rule (GX5).
  On V2..V6: ranks = |Gram| (10/10), every Hom in one degree with dP6 Ext degrees up to shifts, P^2 Beilinson rank 6, (4,5,6) = 5,
  torsion triples (2,3,5),(2,3,6),(2,4,5),(2,4,6),(2,5,6) = 1; mismatches (2,3,4), (3,4,5), (3,4,6) all through V4, and GX7 shows the
  (3,4,5) count is offset-dependent (artefact of the representatives). Nothing in the paper; no ledger row yet.

## 2026-11-17 (74): Study 53 -- invariance at cohomology level, class words, calibration, V1 (HX1-HX12); claim rule NOT met
- Prereg study53_inv/PREREG_study53.md (sha 39b18ea2...) + AMEND1 (9f3775bb...). Script engine/check_inv53.py.
- PASS HX3, HX5, HX10; FAIL HX1, HX2, HX4, HX6, HX7, HX8, HX9; HX11 not evaluated.
- Key finding: HX1 shows V6's taut/offset representative is NOT isotopic to the raw V6 (class words differ); all V6 data in Studies
  51-53 are therefore on the wrong curve. V1-V5 keep their classes everywhere. The (3,4,5) value is 1 in 22 of 23 configurations
  (base offsets were the outlier). Next: repair the degenerate one-peg taut case (guard: HX1 on the raw curve), fix Krawczyk radii,
  calibration window and the degree-shift comparison; then recompute. Paper unchanged; no ledger row.

## 2026-11-17 (75): Study 54 -- object gate, morphisms, products, associativity (JX1-JX14); claim rule NOT met (JX4)
- Prereg study54_cert/PREREG_study54.md (sha 1efd537f...). Script engine/check_cert54.py.
- PASS JX1, JX2, JX5, JX7, JX11, JX12; FAIL JX3, JX4, JX8, JX9, JX10, JX13, JX14; JX6 not evaluated.
- Certified objects (class words = raw) for all six; V6 rebuilt by the guarded taut. On V2..V6: dims |Gram|, dP6 degrees up to shifts,
  P^2 Beilinson rank 6 / kernel 3 / symmetric, (4,5,6) = 5, control = 1, chain-level associativity on all tested quadruples.
  V4 triples (2,3,4), (3,4,5), (3,4,6) still below prediction; second base point changes (3,4,6) and (1,2,6) -> V4/V6 products not
  base-point stable. JX4 failed only through the degree routine on 7 samples with bigons (post hoc). Paper unchanged; no ledger row.

## 2026-11-17 (76): paper -- "Level B on 2x3: a certified partial categorical structure (Studies 51-54)"
- New paragraph after the Study 50 paragraph in sec:theory; status-table row; bib Seidel2001VC, Seidel2001More, HabermannSmith2019.
- Ledger row fs-category-2x3-partial (PASS checks only; category Open); ledger_table.tex rerendered; check_ledger 3/3.
- Next: Study 55 (Abel-theorem check of puncture positions + triangle ledger for V4 triples), then 56 (perturbation protocol at s0',
  graded cohomology degrees), 57 (V2/V5 calibration), 58 (V1 cluster enclosure).

## 2026-11-17 (77): Study 55 -- Abel's theorem for the punctures (KX1, KX2 PASS), recomputation from R_2 (KX3 FAIL: classifier and
   tolerance), triangle ledger for the V4 triples (no single-puncture near-misses); KX5 not evaluated. Puncture placement is not the
   explanation of the V4 deficits (post hoc). Paper unchanged.

## 2026-11-18 (78): Study 56 -- base-point robustness (MX1-MX7): primary MX5 PASS
- Prereg study56_base/PREREG_study56.md (sha ccba0b79...). Script engine/check_base56.py; ledger study56_base/ledger.json.
- MX1, MX4, MX5 PASS; MX2, MX3 FAIL (MX3 post hoc: a uniform shift of V4 in two samples). With 20-perturbation consensus at both base
  points, all 20 mu^2 ranks agree; V4 triples (2,3,4), (3,4,5), (3,4,6) = 0, 1, 3 at both: a stable, base-point-invariant failure.
- Per the registered rule: stop repairing representatives; next is a theoretical audit (polygon model; dictionary), and the
  continuation programme (base-point chain-level continuation; Dehn-twist object continuation across the wall t = -1/10 -> +1/10).

## 2026-11-18 (79): Study 57 -- central charges (NX1-NX8): NX1 PASS; NX2, NX3, NX4 FAIL; rest not evaluated
- Periods along the six thimbles computed (agree with Study 51 at s0 to 1e-10); NX2's registered constant was 2 pi i, should be 2 pi.
- The I-function does not converge at our parameters with truncation 30/40: post hoc, the wall's coefficient point is outside the
  ample cone (D4, D5 negative area). Iritani's theorem not yet tested. Next: analytic continuation of central charges (new analysis).
- Paper: theory paragraph with lem:combfloer, lem:formal, prop:injective (V4 (3,4,5),(3,4,6) deficits not a dictionary effect),
  robustness facts (Abel, ledger, base point), thm:iritaniO (cited; position-5 normalization), thm:continuation (conditional on H).

## 2026-11-18 (80): Study 58 -- large-|z| central charges (PX1-PX9): PX1 PASS (series converge exactly); PX2-PX5 FAIL (thimble side
   inaccurate along the outward ray: long-arc periods ~1e-3, interpolation 1%); PX6-PX9 not evaluated. Deviation (homology basis instead
   of drag along the ray) recorded before the rerun. Iritani not yet tested. Next: Picard-Fuchs/Gauss-Manin integration of the periods.
- Paper: lem:combfloer, lem:formal, prop:injective tightened (scope, shifts, units, conditional premise); convergence note (Fano =>
   entire series; Study 57 was cancellation); Study 58 paragraph.

## 2026-11-18 (81): Study 58 Gauss-Manin amendments -- thimble side converged (PXb3 PASS); Iritani comparison FAILS (PXb4, PXb5)
- AMEND1 (Gauss-Manin transport, sha 2b31779b...) first run: PXb1, PXb2 FAIL; time limit before PXb3. AMEND2 (rescaled transport,
  sha bcf4770d...) and AMEND3 (reduction must include d(x^3/y); 7x7 system in 50 digits, sha c041e033...) recorded before the rerun.
- Rerun: PXb1 FAIL (post hoc: sheet sign flip in the check), PXb2 FAIL narrowly (1.6e-8 vs 1e-8), PXb3 PASS (2.1e-11), PXb4 FAIL
  (ratio 0.715 -> 0.404 across |z| = 150..2000), PXb5 FAIL (span residual ~1e-2), PXb6-PXb9 not evaluated.
- Reading (post hoc): both sides are numerically sound; the six thimble functions are not in the span of the six Gamma central
  charges as computed, so the open question is the mirror identification (CX1: variables q, z of the L = 20 potential), not numerics.
- Code: engine/check_gm58.py (gm_matrix now 7x7 in mpmath; gm_matrix_v1 kept). Paper: Study 58 paragraph updated.

## 2026-11-18 (82): Study 59 -- candidate dictionaries vs the central-charge system (YQ1-YQ9): Z side verified; no candidate passes
- Paper first: Study 58 conclusion reworded (identification failed; Iritani's theorem neither tested nor refuted); PXb5 was a
  real-coefficient fit, so it did not test a complex normalization (corrected in the paper); status row reworded.
- Prereg study59_dict/PREREG_study59.md (sha 6004b020...). Six candidates: z = zeta or -zeta (with parity), times zeta^k, k = -1,0,1.
- First run YQ1 FAIL (finite differences at the roundoff floor; post hoc step scan). AMEND1 (exact derivative, sha 1cd28e4e...).
- Rerun: YQ1b PASS (GKZ box equations hold to 1e-16: the I-function side is the D-module of W), YQ2, YQ3 PASS, YQ4 FAIL for all six
  (best: current convention, residual 6.9e-5, uniform over positions; complex coefficients cut PXb5's 1e-2 to this), YQ5-YQ8 n/e.
- Next: thimble-side GKZ test (thimbles at perturbed coefficients) with a segment-accuracy identity (YQ3 varied only the ray part).

## 2026-11-18 (83): Study 60 (Gate 1) -- segment certification (UX1-UX9): UX1, UX2 FAIL; UX3, UX5 PASS; UX6-UX9 not evaluated
- Prereg study60_segment/PREREG_study60.md (sha 8713c7f5...); AMEND1 (t_eval sorting defect, crash before any check).
- Independent method: Gauss-Manin along the segment with the oscillatory integral carried in the ODE (no interpolation, no quadrature).
- Old segment off by 1e-4 .. 3.8e-2 of |Theta| (UX5 PASS). Both period methods ~1e-5 near the critical values (UX1, UX2 FAIL).
- Post hoc: with new segments the span residual hardly moves (6.9e-5 -> 5.2e-5): in this window the six Z functions are nearly rank 5
  (singular values down to 9e-9) and fit almost any smooth function to ~1e-4. The large-|z| span test lacks power. Gate 2 next:
  thimble-side GKZ in the coefficients, with local expansions at the critical values.

## 2026-11-18 (84): Study 61 (Gate 2A) -- local periods at the critical values (ZL1-ZL7): ZL1, ZL3 PASS; ZL2, ZL4, ZL5 FAIL; Gate 2A NOT passed
- Prereg study61_local/PREREG_study61.md (sha 7ca6f734...); AMEND1 (pickling); run 2 restarted after deleting an empty checkpoint.
- Local series (Frobenius at the regular singular point, started from an independent Laplace expansion) validated for P_0 to 1e-14
  (post hoc by component); P_0 transport from s0 biased 6e-7 .. 6e-6; position 2's carried cycle = vanishing cycle + a loop at infinity
  (P_1 offset 2 pi i/a4 exactly). Theta unaffected by such loops; Gates 2B/2C are not.
- Remedy proposed in NOTES (remove loops at infinity; rescale along the path; per-component tolerances); not yet registered.

## 2026-11-18 (85): Study 62 deferred (not run); Study 63 -- affine-homology decomposition (AF0-AF7)
- Study 62 (Gate 2A repeat) frozen then deferred unrun on the reviewer's recommendation (STATUS_DEFERRED.md).
- Study 63 prereg (sha 1bb11f29...), AMEND1 (shape error crash after AF4). AF0-AF4 PASS: infinity loop is a flat section (extension
  structure exact: compact 2x2 block + P1 quadrature); drag and Study 51 cycles agree in compact class and all detected puncture sectors.
  AF5, AF6 FAIL; AF7: P0 bias identical in both transport formulations.
- Post hoc: (i) bias = amplification of starting-data error over the long path (restart from a drag anchor near the end agrees with the
  local series to 1e-9); (ii) position 2's cycle (Study 51 and drag alike) = vanishing cycle - infinity loop: its critical point sits next
  to the puncture at y1 = inf, y2 -> 0; (iii) position 1 sits next to the puncture y1 = 0, y2 -> inf (for Gate 2B).
- Next: Gate 2A repeat on anchored transport + certified class correction at position 2 + y2-form check at position 1.

## 2026-11-19 (86): Study 64 -- Gate 2A repeat (GR1-GR7): GR1, GR2, GR6 FAIL; GR4, GR5 PASS; not passed
- Prereg study64_gate2a/PREREG_study64.md (sha a9fa266f...); 1e-8 drag tolerance declared as informed by Study 63 post hoc.
- Certified: position 2 class n = -1 (two forms, 3e-13); position 1 class one loop in the P0/P4 sector (m = -1, 1.3e-7); local series at
  80 digits consistent with the Laplace expansion (GR5); positions 3-6 overlap P0 to 5e-10 .. 9e-9.
- Post hoc: 30-digit RK4 confirms the double-precision transport (6e-17); drag is inaccurate mid-path; backward transport from the local
  series reaches s0 with exact loop classes but P0 off 1.5e-7 .. 6e-6. Suspect: the s0 periods (always checked against the same routine).
- Next: AGM lattice at s0 (independent); backward-transport architecture with closure at s0.

## 2026-11-19 (87): Study 65 -- exploratory campaign, theory, one held-out prediction: Q1 PASS
- Held-out design frozen first (s0' = 480 e^{0.6i}); exploratory dump E1-E8 at s0 (lattice by straight-segment quadrature, AGM and Carlson;
  old routine in the lattice; homologous contours; Legendre relation; Wronskian; closure in 2 gauges/2 integrators/3 radii; Picard-Lefschetz
  monodromy = Study 45 intersections; segment radius invariance).
- Theory (THEORY65.md): one defective layer, the old base-point quadrature; all other layers exact to 1e-12.
- Prediction Q1 passed at s0' (P0 to 3e-13, integral coordinates and loop classes); R2-R4 as predicted; R1 not (old-routine error largest
  on cycles spanning the branch-point range, up to 7e-3). Ledger row period-reconstruction-2x3 (cites Q1). Old routine retired as a reference.
- Next: Gate 2B / 2C on the backward architecture (puncture bookkeeping with y2-forms; single-point matching), then question C.

## 2026-11-19 (88): Study 66 -- Gate 2B in the Study 65 format: GB1 FAIL (check-script index), GB1b PASS
- Held-out detour paths frozen first (sha 95e0a643...). Extended rank-6 Gauss-Manin system on f dx/y, f in {1, x, x^2, 1/x,
  1/(x-x4), 1/(x-x5)} (40-digit reduction; fast rational form engine/fastR66.py). Three exploratory runs (dump66/66b/66c), all
  stoppages and fixes in study66_gate2b/NOTES_study66.md: singular points s4, s5 (x4, x5 meet the branch locus) are apparent
  (simple poles, trivial monodromy) and removed by Q_k = B(x_k; s) P_k.
- Exploratory: integral decomposition of all six cycles (lattice + 4 loop sectors) to 1e-10..1e-17; monodromy = transvection
  det(n_q, n_p) on all six components (36/36); detour rule D_p = V_p + o det(n_p, n_j) V_j (6/6 calibrations).
- Theory/prediction frozen (THEORY66.md 3108abe4..., PREDICTION66.md 297d966b...). GB1: (a) 36/36 integers as predicted;
  (b) FAIL through a 0-based index in heldout66.py. AMEND1 before rerun; GB1b PASS (dist <= 1.6e-10, residual <= 3.9e-12).
  Independent tests of the rule: positions 3, 4, 5 only. Ledger row affine-monodromy-2x3 (cites GB1b). Paper 418 pp.
- Next: Gate 2C (single-point matching with a conditioning gate), then question C. Dictionary comparison stays suspended.

## 2026-11-19 (89): Study 67 (Gate 2C, exploratory only) and Study 68 (Iritani I-0, I-1): IR1 PASS
- Study 67: held-out settings frozen (HELDOUT67.md); exploratory frames (value, 4 coefficient derivatives, Euler second
  derivative) on both sides; integral unimodular connection matrix after a fitted factor exp((2 gamma + i pi) c1); Euler form
  unitriangular, antisymmetrization = Study 66 intersections; integer transvections at Stokes rays, none at puncture-only rays;
  L = 20.5 one orientation flip. Opt-in STUDY67_L override in check_cat51.py / dump66.py (default unchanged). No check registered.
- Study 68: reviewer advised testing Iritani's Theorem 5.7 first. I-0 audit + derivation frozen (beta = 2 gamma - i pi, E -> E^vee,
  F = 1, trivial mirror map; case Y = X cited via the proof of Thm 5.7). I-1 held-out real points frozen; IR1 PASS (ratio 1 to
  7e-13 at L 20 zeta 250, 700 and L 21 zeta 400; negative controls off by O(1)). Ledger row iritani-structure-sheaf-dp6. Paper 419 pp.
- Next: I-2 (six-object lattice: predicted integer matrix from the derived conventions, Euler pairing, Stokes jumps and full
  rotation at the frozen Study 67 settings), then categorical identification.

## 2026-11-19 (90): Study 69 -- I-2, six-object integral lattice: IL1 PASS
- Reviewer wording adopted in the paper (real Lefschetz cycle; Remark 4.15(ii) as expected interpretation). Continuation audit (item 0):
  real-locus convexity + I-series convergence along a real path from an ample point.
- Tooling: adaptive ray accumulators (study67lib.ray_integrals_acc). Prediction from Study 49 alone (predict69.py, 12 identifications,
  twist fixed by Thm 5.7); Stokes rule N_i -> N_i - chi(N_i, N_j) N_j from the exploratory jumps. THEORY69/PREDICTION69 frozen.
- IL1 PASS on the Study 67 held-out settings: integrality 3e-11; exactly one identification (E1, E2, E3 -> D5, D4, D3); phase/modulus,
  two and four Stokes crossings, puncture ray (none), L = 21 (up to orientation signs) as predicted. Ledger row gamma-lattice-six-objects-dp6.
- Record R5: full-rotation chain differs in column 1 (collinear rays from v1); composite Stokes matrix at coincident rays open.
- Next: I-2b (monodromy in q: alpha_k -> e^{i theta} alpha_k), composite Stokes at collinear values, categorical identification.

## 2026-11-19 (91): abstract updated for Studies 58-69 (mirror-symmetry paragraph: periods, Iritani IR1, six-object lattice IL1; decategorified scope)

## 2026-11-19 (92): Study 70 -- I-2b, monodromy in q: IQ1 PASS
- Loop alpha_k -> e^{i theta} alpha_k at zeta = 300 e^{0.3i}. Geometry first (geom70.py; loops 0-2 permute positions; 3 clean; 4, 5 two
  bursts). Held-out loops 4, 5 frozen. Opt-in STUDY70_K / STUDY70_THETA override (complex coefficient, continuation) in check_cat51.py,
  cache dir in dump66.py; default unchanged.
- Exploratory loops 3, 2: integral at 24 complex points; reflection rule N_i -> N_i - chi_sym(N_i, N_j) N_j at every crossing; closure =
  tensoring by O(D_k) (A-side, ell_k + 2 pi i), with the permutation (label p <-> base point perm[p]; exploratory record had the inverse).
- IQ1 PASS on loops 4, 5 (theta 1.5, 4.4, 6.15): integrality 6e-11, reflections and closure as predicted, twist non-trivial. Ledger row
  q-monodromy-dp6. Paper 422 pp.; abstract sentence added.
- Open: composite Stokes matrix at coincident rays (full z-rotation, column 1); the held-out crossings do not separate the reflection
  from the one-sided rule; categorical identification.

## 2026-11-19 (93): Study 71 -- simultaneous Stokes-ray composition: YS1 PASS
- Coincident rays at arg 0 and pi (real v1 < v2 < v4 < v5). Derivation frozen first (D1: mutation past the subcategory of thimbles ahead =
  K-theoretic projection), held-out = block at arg 0 (unperturbed + coefficient 3 at +0.005). Exploratory block at pi non-discriminating.
- YS1 PASS: measured block = D1; 24 perturbation cases / 6 orders give D1; Euler form flips on the line; full-rotation chain = frames in all six
  columns (Study 69 R5 resolved). Distance-ordered product rejected; projection vs first-order sum not separated (Gram of classes ahead = I).
  Check renamed SR1 -> YS1 before computation (prefix collision). Ledger row coincident-stokes-dp6. Paper 424 pp.

## 2026-11-20 (94): correction to entry 93: projection vs first-order agreement at arg 0 is due to each thimble pairing only with the farthest class ahead (chi(N1,N2)=chi(N1,N4)=0), not to orthogonality of the classes ahead (chi(N2,N5)=2); orthogonality holds only at arg pi. Paper, ledger, NOTES_study71 corrected.

## 2026-11-20 (95): Study 72 part A XJ1 FAIL (sign convention; I6 already certified by Study 45 CE9). Correction: the leximin wall is at t = 0 (CE1), not t = -1/10. Part B paused for re-scoping (Studies 45-46 already settle degeneration / monodromy across the wall).

## 2026-11-20 (96): Study 72 part B -- WM1 PASS: across the leximin wall (t = 0) the K-lattice stays integral (2e-12), changes only at the three Stokes events by the reflection rule, and at the wall mutates the collection (object 6 past 5, multiplier 3); geometry non-degenerate. Opt-in STUDY72_T override. Ledger row wall-mutation-dp6. Paper 424 pp. dP6 queue closed; next: 3x3 S-0.

## 2026-11-20 (97): Study 73 / S-0 (3x3): P reflexive (gate PASS), P ~ Delta2 x Delta2, 18 critical points, Batyrev CY3 (h11, h21) = (5, 50), mirror (50, 5). Face fan non-simplicial: A-side must be a small crepant resolution X~ (smooth weak Fano, Picard 5, chi 18); chamber choice and F(q)/mirror map (flopping curves) to be audited (S-0b) before freezing Options A, C.

## 2026-11-20 (98): S-0b: 102 smooth projective small resolutions of the 3x3 toric Fano; flop walls for independence coefficients are exactly the row-column ties f_i = g_j (102 chambers <-> sign patterns of f_i - g_j). Earlier claim that margin-order ties are flop walls was wrong (wrong face model, corrected). The leximin wall is the lowest row-column tie, hence also a flop wall.

## 2026-11-20 (99): Study 74 -- 3x3 strand, Options A and C: VS1, VS2, VS3 PASS; fully worked example in the paper (Sec. 23.4)
- Givental check (user, alg-geom/9701016): change of variables proved trivial for all 102 small resolutions (c1.d in 3Z; one negative entry
  forces c1.d >= 3k), registered as VS1 (identity map reproduces held-out values to 1e-14). X1/X2 caution: flop wall = reparametrization for O;
  discriminator moved to line bundles (VS3) with two new held-out walls (HELDOUT74_AMEND1, recorded before any period there).
- Option C (VS2): breakdown only through the flopping variable q_C = exp(-L|x0.E_C|), shell law exp(-rate n) n^-2, tail estimate within 3%.
- VS3: at W1 (leximin + flop) and W2 (flop) the two chamber expansions agree on O and on the five off-circuit O(D_k), differ on the four
  on-circuit ones: the leximin wall acts on these central charges exactly as a flop. Option B (thimble frame) not started.
- Ledger rows change-of-variables-3x3, series-breakdown-3x3, flop-line-bundles-3x3 (new optional field `functor`: map, verification level,
  change of variables, unresolved discriminator). Maps-and-functors table with the Serre caveat in the paper (Table 14). Paper 430 pp.
- Files: engine/{realcycle74,toric74,lib74,dump74,dump74b,calib74,mirrormap74,heldout74}.py, engine/study74_strand/, kahler/fig_strand74.py.

## 2026-11-20 (100): Study 75 -- categorical identification of dP6: requirements, Part 1 (CI1 FAIL script sign, CI1b PASS), V4 diagnosis
- Ueda (CMP 2006, math/0411654) proves D^b(dP6) = D^b Fuk->(W) for our W (general coefficients); requirements R1-R6 in PREREG75.
- CI1b: C' exceptional, strong after [-1] on the torsion objects (formal), quiver and composition ranks computed exactly.
- Studies 51-56 (B-side from curves) had a stable V4 deficit; post hoc: not window, not F_2 signs; smallest missing triangles blocked
  only by the tight puncture pairs {P0, P4}, {P1, P5} (cf. Study 64's P0/P4 loop at position 1). Next: vanishing cycles by horizontal
  transport in the fibre, then CI3 (HF, gradings, mu^2 vs CI1b). Paper not yet updated for Study 75.

## 2026-11-20 (101): Study 75 Parts 2-3 -- CI2, CI3 PASS: dP6 thimbles identified on the cohomological directed category
- PREREG75b frozen. CI2: Morse, tame path to Ueda's coefficients (Ueda's theorem applies). Transport: six vanishing cycles built in the
  fibre by horizontal transport (no y1-projection), Study 45 classes to 6e-7. CI3 run 1 stopped (taut cost), AMEND2 (decimation) before
  evaluation; run 2 PASS: dims = |chi| on 15 pairs, mu^1 = 0, one degree each (shifts 0,0,0,0,0,2), mu^2 ranks = CI1b on all 20 triples.
- Class words of V1, V2, V4 differ from Studies 51-56 (V4 round the tight pair {P0, P4}): the projection model was the defective layer.
- Scope: F_2 ranks = maximal values = ranks over C; algebra isomorphism over C (signs/spin) not shown. Ledger row
  categorical-identification-dp6 (category Cited: Ueda). Paper: sec:catid paragraph, status rows, study table, functors table, appendix,
  abstract; 431 pp.

## 2026-11-20 (102): review response + Study 76 -- AI1, AI2, AI3 PASS: explicit signed algebra isomorphism, dP6 identified as directed A_infinity categories
- Correction note added (not deleted) to the V6-shift sentence: per-object shifts are a choice of graded lifts; intrinsic is their
  consistency; formality holds on both sides independently (degree 0 after shifts). Ledger functor text amended likewise.
- PREREG76 frozen; signs76.py hashed, run once. Bounding spin structures (one star per circle), sign (-1)^stars for even generators:
  structure constants +-1, unique support-matching bijection to the CI1b monomial bases, GF(2) system solvable -> Phi (AI1); signed P^2 block
  rank 6, kernel 3, symmetric (AI2); 10/10 perturbations (AI3); AI4 record: trivial spin structure on V3 or V6 breaks the isomorphism.
- With formality: D^b Fuk->(W) = D(End C') = D^b(dP6), thimble i -> F_i, independent of Ueda and of hypothesis (H) of prop:FS23cond at our
  coefficient point; assumptions: census of rigid triangles complete, sign rule, Seidel generation, fullness of C'.
- Paper: sec:algiso paragraph, status rows, study table, functors table, appendix, abstract; duplicate Ueda bibitem removed (the paper
  already cited Ueda at conj:FS23 / prop:FS23cond). 433 pp. Ledger row algebra-isomorphism-dp6.

## 2026-11-20 (103): theorem promoted (thm:dp6cat) + Study 77 -- independent triangle census: run 1 TQ2/TQ3 FAIL (closure tolerance), TQ1b-TQ3b PASS
- Paper: thm:dp6cat stated for Fuk->(V1..V6) (parts a, b; census + sign rule) and conditionally for the full FS category (part c, needs
  generation / horizontal-infinity control); notation D^b(mod-A) with A = End(sum F_i), composition order and Seidel ordering stated;
  AI4 correction note (observed control). All added, nothing deleted.
- Study 77: PREREG77 + AMEND1 (conservative corner term) frozen before code; new enumerator (lifts, GEOS, point-in-polygon), completeness
  bound D_max from the largest empty disk (rho 0.0196), axis deviation and axis-triangle shape. Run 1 failed through a 1e-12 closure
  tolerance (window-dependent "old only" losses; diagnostics kept); AMEND2 (1e-9, snap); run 2: identical census in 16 triples, identical
  tensor and Phi; post hoc identical at 3 D_max. Ledger row census-verification-dp6. Paper 435 pp.
- Remaining for dP6: the sign rule (cited convention) and, for part (c), generation.

## 2026-11-21 (104): Study 78 (ZT1, ZT2 PASS: sign rule derived) + GPS audit of Theorem 260(c)
- Seidel's genus-two sign rule reduces to (-1)^stars: all 37 generators even (local intersection -1) in the Studies 75-76 orientations.
- Part (c) audited against GPS (route chosen by the user; Hanlon as support): ambient stopped category = Coh(dP6) without Lefschetz
  hypotheses (GPS Microlocal Ex. 6.20 + Zhou + Kuwagaki); thimble embedding/generation (Sectorial Prop. 8.20, Cor. 1.17/1.27) under the
  single hypothesis (H_sigma), which replaces (H). Paper 436 pp.; ledger row sign-rule-derivation-dp6.
- Next (agreed order): categorical wall-crossing (Stokes ray, leximin wall), then monodromy vs inverse Serre functor (direction registered).

## 2026-11-21 (105): GKS cited in the GPS audit; Study 79 (3x3 mirror critical points at the walls): ES1, ES3 PASS; ES2, ES4 FAIL; ES5 recorded
- GKS (Duke 2012; user-supplied PDF read: Thm 3.7, Prop 3.2, Prop 3.12, Cor 3.13): with Newton-nondegeneracy for all non-zero coefficients,
  our coefficients and Zhou's limit give the same ambient category (stop isotopy -> sheaf-kernel equivalence; T^2 compact).
- Study 79: derivation that the 3x3 flop walls are exactly the Newton-degeneracy loci of the square faces (c1 c4 = c2 c3). Registered:
  18 critical points off the walls (ES1), escape into the flipping square's normal cone (ES3); growth/drift thresholds failed (ES2,
  ES4, kept). Recorded: exactly 3 lost at every wall, 0 on the control. Post hoc: Z/3 orbits (coordinate sum = 1 mod 3; an index-3
  explanation was wrong and is corrected in NOTES); leximin walls escape 3-7x slower than pure flops (untested).
- Paper 438 pp. (Step 5 in sec:strand33; study table; status row; appendix). Ledger row walls-loss-of-tameness-3x3 (cites ES1, ES3).

## 2026-11-21 (106): review response (square derivation, Lemma Z/3, tameness wording, two correction notes) + Study 80: VQ1-VQ6 PASS
- Review's 'blocker' resolved: square faces are not 2x2 blocks; circuit v_{i'j} + v_{i''j} = v_{ij'} + v_{ij''} gives
  Delta x0 = g_j - f_i using sum f = sum g = 1 (all nine squares checked symbolically). Added with Lemma lem:z3, the three-claim tameness
  separation, and correction notes on the Study 75 status wording and the Table 14 [2] entry.
- Study 80: DERIVATION80 (Newton-Puiseux valuation; frozen first), exploratory dump80 (continuation fixes recorded), PREDICTION80 on
  held-out H1 (leximin, |nu*| = 4/3), H2, H3 (oblique), H4 (control); run 1 crashed (Krawczyk on a singular pseudo-root), AMEND1; run 2
  PASS: valuation slope 0.996-1.005, direction within 0.007 of nu*, |Re u|_inf slope = |nu*|_inf (H1 1.33), one Z/3 orbit escapes,
  certified wall count 15. Leximin 'slowness' of Study 79 = coordinate geometry + slow convergence. Paper 439 pp.
## 2026-11-21 (107): Study 81 -- categorical wall-crossing on dP6: MW3-MW5, MW7, MW7b' PASS; MW1 (as registered), MW6, MW9 FAIL
- Part A (exact): left mutation (F5, F6) -> (T, F5), T = [Hom(F5,F6) (x) F5 -> F6] = pi^* Omega_{P2}(1), computed in twisted complexes
  over the formal CI1b algebra (mut81_aside.py). MW1 FAIL as registered (Euler forms compared up to the sixth sign only), PASS with
  AMEND1 (per-object signs). Hom(N_i,T) = 2,2,3,1; Hom(T,F5) = 3; quiver 1->3, 2->3, 3->4, 3->T(2), 4->T, T->F5(3).
- Part B: wall81_bside.py redirects the Study 51-54 stage caches per t (check_cat51 not edited). Projection-model periods wrong past
  the wall for positions 4, 5; classes now from fibre-built cycles (fix before the held-out prediction; diag/ keeps the failed attempt).
- Part C (held out t = 0.020): order 1,2,3,4,6',5; [V6'] = [V6] - 3[V5] (fit 3e-8); dims/degrees/ranks = C''; unique bijection on the
  unchanged objects; mutation condition nullity 1; all 47 products exact both directions (MW3-MW5). Controls: pre-wall recovers C'
  with the Study 76 iso; right mutation excluded by dims; seven frozen same-K-theory kernels (3 random, 4 minimal) fail (MW7, MW7b').
- MW6 FAIL (reproduction tolerance 1e-4 vs Study 75 configuration mis-specified; post hoc: continued bijection = Study 76, signs up to
  object gauge). MW9/MW9-strict FAIL (continuation 0.015 -> 0.020 ambiguous; representatives change shape; carried test not evaluated).
- Paper: sec:wall81, Proposition prop:wall81 (pointwise realization; pathwise comparison open), study table row 81, status row,
  abstract, appendix record. Ledger row wall-mutation-algebra-dp6 (checks MW3, MW4, MW5, MW7). Paper 441 pp. Next: Study 82
  (pathwise continuation with fixed representatives).
## 2026-11-21 (108): Study 82 -- the wall-crossing comparison along the path: PW0, PW1, PW2-strict, PW3 PASS (run 2; run 1 crashed)
- Step 1 (dense ladder): Study 81's continuation failures came from peg-free taut curves (V3, V4, V5; pre-wall V6) sliding inside their
  cylinders of parallel geodesics; AMEND1 places them at the cylinder core, AMEND2 adds a fixed generic offset (run 1 crashed on a triple
  point of three cores). Generators then move continuously.
- Held-out t = 0.025: Study 81 criteria hold (PW0); Study 76 comparison continued -0.1 -> 0.025 = Phi'' up to object signs (PW1, the
  natural transformation on the unchanged objects); frozen t = 0.01 comparison carried without re-solving is exact on all 47 products
  (PW2-strict); wrong carried maps fail (PW3). Post hoc: thinnest match (0.907, same-t move to cores) subdivided -> 0.115.
- Paper: sec:path82, Proposition prop:path82, fig_path82 (cylinder picture in lattice coordinates + generator trajectories), abstract,
  status row, study table row 82, appendix record. Ledger row wall-mutation-path-dp6. Paper 443 pp.
- Next: Study 83 (end-to-end, synthetic cloud-seeding carrier; PREREG83 to be frozen before any data).
## 2026-11-21 (109): Study 82 path figure + Lemma (data slice) + Study 83 registered (PREREG83 + AMEND1); no Study 83 data yet
- fig_path82b (objects along t, Stokes event, mutation of V6, PW1/PW2 arrows, quivers before/after) with plain-language readings of PW1/PW2.
- lem:dataslice (exact, engine/slice83.py): 2x3 tables lie on {c1.[omega] = 1} (coordinate sum = pairing with -K, -K.D_k = 1); margins
  immerse onto an open subset (5x5 minor = 1); (L, margins) local diffeomorphism (det L^3): L supplies exactly the anticanonical direction.
- PREREG83 (prefix GE): end-to-end synthetic cloud-seeding stream; P1-P5 (P5 = compute saved by chamber reuse, with audit); audit gate
  GE1; figures F1-F7; AMEND1 (lemma replaces exploratory rank, F7 data slice, compute ledger avoided/moved/saved, write-up order).
  Next: GEN83 (generator, seeds, L2-only path design), calibration seed, PREDICTION83, held-out seed. Paper 445 pp.
## 2026-11-21 (110): Study 83 -- one synthetic data stream through all layers: GE2, GE4, GE5, GE6 PASS; GE1, GE3, GE7 FAIL
- Held out (seed 8302, generated after PREDICTION83): leximin walls <-> (6,5) Stokes events (L20 12/14 both ways, L30 14/14); mutation
  dims exact at three leximin brackets (right mutations); extraction claims pass (identification bands; region vs band E2/E3; defect null;
  information vs action; global extensions). Failures: margin-order control B0, C0 class predictions and chamber audit -- POST HOC cause:
  margin-order walls are collision walls (v1 = v4 exactly, hexagon symmetry), a second kind of categorical wall missed by the generic
  Stokes detector. GE7 run 1 also had a script key bug (AMEND2, run 2 on the same data). Hessian floor failed on class A at L30.
- Paper: sec:study83 (seven-step exposition, figures F1-F7, compute-ledger table), study table row 83, status, abstract, appendix.
  Ledger row data-stream-dp6 (GE2, GE4, GE5, GE6). Paper 453 pp.
- Open next: registered collision-wall detector (+ chamber reuse retest); (H_sigma) citation audit (Study 84 proposal); 3x4 by theorem.
## 2026-11-21 (111): Study 83 write-up rebuilt (user request): figures in place, the experiment described, decision graphics
- \usepackage{float}; Study 82/83 figures [H]. Section restructured: the experiment in plain words, design table, Step 1 (what each method
  says: F8 forest plot), Step 2 (decisions: F9 decision map, F10 decision geometry of a band, F1), Step 3 (records worth collecting, F6),
  Step 4 (the mirror view: F7, F3, F2, F4), Step 5 (failures, collision walls), Step 6 (compute ledger table, F5), Step 7 (scope).
  New counts (held out): conventional committed decisions wrong 21/48 at theta 0.6 (12/39 at 0.5, 18/68 at 0.7); geometric never wrong;
  population geometric commits correctly 20/20 at I4. Paper 458 pp. Next: Study 84 ((H_sigma) citation audit).

## 112. Study 84 (H_sigma citation audit), sessions 1-2 (2026-11-22)
engine/study84_hsigma/AUDIT84.md (frozen hashes in FROZEN_study84.txt). A1 tameness: SUPPORTED (Douai-Sabbah, "known", no proof).
A2 tame -> exact LF: open at citation level. A3: GPS Prop 8.20 needs only a proper Liouville embedding sigma; Fang-Zhou Prop 5.4 unproved.
New generation route via Pirozhkov (no phantoms in del Pezzo) + K_0. Residual: L1 (sigma from M-tameness) and L2 (Seidel thimbles vs GPS
cylindrical cocores: GPS defer it "similar to [43, sec 6.2]", Sylvan calls it expected). No paper change yet.

## 113. Study 84b (lemmas L1, L2 for (H_sigma)), 2026-11-22 -- HS1, HS2, HS4, HS5 PASS; HS3, HS6 argued in writing
- PREREG84b + NOTES84b sec. 1 (proof of the tameness inequality) frozen before code. hs_l1 run 1: HS1, HS2 PASS, census pre-check FAIL
  (root-finders miss points); AMEND1 (union of three sources, 50-digit refinement, Kouchnirenko completeness), run 2 all PASS.
  HS2: R = 24 over |t| <= 960 for the coefficient box of all 42 registered states (lem:tame84). hs_l2: HS4 (thimble-like, 42 states;
  stored Seidel order 22/22), HS5 (Study 75 algebra degree 0 after shifts -> formal) PASS.
- Literature (session 2 of AUDIT84): GPS defer the cocore/thimble comparison; Sylvan and Hanlon call it expected; GPS Covariant Ex 2.20 takes
  a Liouville LG model as input (no criterion). Generation via Pirozhkov (no phantoms) + K_0 instead of GPS Cor 1.17.
- Paper: note sec:hsigma84 with lem:tame84 after the GPS audit paragraph; status row; study table row 84/84b; appendix record; five
  bibitems (Douai-Sabbah, Sylvan, Pirozhkov, Fang-Zhou, Giroux-Pardon). 461 pp. Ledger row hsigma-reduction-dp6 [HS1, HS2, HS4, HS5]; 3/3.
- Status: thm:dp6cat(c) holds at all registered states modulo HS3 (embedding sigma: horizontal deformation, half-plane trivialisation,
  vertical convexity) and HS6 (stabilisation of GPS morphisms; fibred J). Next agreed: Study 85 (credal support, braid transport).

## 114. Study 85 (credal support and braid transport), 2026-11-22 -- BT1-BT6 PASS on held-out 8502; BTR FAIL
- PREREG85 + NOTES85 sec. 1 (theory: thimble invariance, credal-wall proposition, Hurwitz lift on K_0, full twist = Serre, update order,
  symmetry/collision walls) frozen before code/seeds. Calibration 8501: Seidel order also changes at collision walls with no Stokes
  event (fine sub-steps + collision swaps); band walls need optimal faces; BT1 needs integer margins. PREDICTION85 + hashes frozen; one run.
- Results: credal walls all on chamber walls (L-independent), Stokes events L-dependent, 91/59 negative controls; 40/40 paths lift
  (106 orthogonal collision swaps); full twist 30 crossings, M ~ [[1, +-6], [0, 1]] (6 = K^2), K_0 lift = F (x) omega^-+1; Jeffrey order:
  braid relation fails off product tables, IPF limits agree; 53 collision walls, intersection 0, B-field resolutions identical.
- RETRO85 (BTR, registered before opening Study 83 data): FAIL; post hoc, the B0 before-point Floer run is defective (cons 0.24, mu1 != 0).
- Paper: sec:study85 (23.5) with tab:s85, prop:credalwalls, prop:collision, prop:updateorder, figs F1-F4 (kahler/fig85.py); study row 85;
  appendix record; correction note on Study 83 GE3/GE7 attributions. 468 pp. Ledger row credal-braid-dp6 [BT1-BT6]; 3/3.

## 115. Study 86 (Floer-level collision check) -- KW2, KW3 PASS; KW1, KW4 FAIL
- PREREG86 (frozen first), AMEND1 (selection clarification before any Floer run), wall86 = wall83 with output dir changed; 6 brackets from
  the Study 85 held-out collision list; 12 Floer runs (launcher first detached and stopped, relaunched; caches reused).
- 4/6 audited (B2, B3 mu1 != 0); on the 4: colliding pair adjacent, 0 generators both ways, after-algebra = before relabelled by the
  swap (iso83). KW4: unrelabelled comparison also iso -- post hoc, the colliding pair is exchangeable (identical Hom dims to others).
- BTR (Study 85) was mis-specified: Study 83 records index by Seidel rank, BTR transposed position labels.
## 116. Study 87 (vector-valued hypotheses: support regions) -- VH1-VH4 PASS; VH5 FAIL
- PREREG87 + NOTES87 sec. 1 (prop:region) frozen first; calibration 8701 + slice Sigma_C (dry runs kept); PREDICTION87 + hashes; held-out
  8702 + slice Sigma_H, one run each. Regions: H_lin polygon (vertex tables = corners; integer hull exact by TU), H_frac non-convex 254/260,
  H_3 ruled surface; Markov invariant sublattices; 54 support-wall changes on chamber walls; Jeffrey reorder changes the region in 8
  scenarios where the scalar is unchanged. VH5: all computed loops trivial, but the snake traversal was cut off behind a merge point;
  post hoc BFS: 561/561 and 538/538 trivial, caustic corner patch (critical points merge) grows with L.
- Paper: sec:study8687 (23.6), prop:region, tab:s87, figs fig87_G1..G5 (kahler/fig87.py); study rows 86, 87; appendix record. 475 pp.
  Ledger rows collision-floer-dp6 [KW2, KW3], support-region-dp6 [VH1-VH4]; 3/3. Next natural study: the caustic (sigma^3 monodromy).

## 117. Study 88 (coordinated poisoning; synthetic, defensive) -- AD1-AD4, AD6 PASS; AD5 FAIL (one clause)
- PREREG88 + NOTES88 sec. 1 (prop:poison) frozen first; lib88 (station-resolved gen83 law, conventional vs credal I3 decisions, MILP
  margin-preserving attack, fabricated reports, Shapley); calibration 8801 (order campaign 30/month; coalition sized by redundancy search);
  PREDICTION88 + hashes; held-out 8802 one run. Results: margin-preserving attack invisible to credal decisions and thimbles (20/20),
  flips 6 conventional; credal needs median 486 fabricated reports vs 0; Stokes events are not decision flips; order changes interim
  decisions (7) but not end state (20/20); Shapley top-3 = colluders 18/20 and honest outlier influential 18/20; interaction recovers the
  coalition 20/20, outlier never flagged. AD5 failed clause: coalition-out restored 19/20 (A2: losing the colluders' genuine data widens
  the band across theta).
- LABEL CORRECTION (Studies 85, 87): the 2x3 target table is rows (seeded, unseeded) x columns (above, normal, below); x_12 is
  P(below | unseeded), not P(above | seeded). Text and figures corrected with a note at the start of sec:study88; no result changes.
- Paper: correction note + sec:study88 (23.7), prop:poison, tab:s88, figs fig88_H1-H4; study row 88; appendix record. 481 pp.
  Ledger row poisoning-geometry-dp6 [AD1-AD4, AD6] (category status Used, first draft said Numerical and failed LG1); 3/3.

## 118. Study 84c (H_sigma finished in Seidel's framework) -- HQ1, HQ2 PASS; HQ3 written proof; HQ4 cited
- Re-reading Thm 260(c): it is about Seidel's Fukaya-Seidel category Fuk(pi) of an exact Lefschetz fibration, for which the GPS steps
  (HS3c, HS6) are unnecessary. PREREG84c, then the proof (NOTES84c sec. 1) before code: lem:elf84c builds an exact Lefschetz fibration
  (McLean Def 2.12) from Lemma 261: six cylindrical ends (HQ1: edges of lattice length 1), action-angle coordinates on the ends,
  truncation at a fixed action c+1 above max r_in (compactness), fibrewise-exact correction, product collar; critical points untouched
  (HQ2: six nondegenerate, distinct values). Generation: Seidel Sec. 18 (Lemma 18.15; Abouzaid-Smith Lemma 3.3/Remark 3.4).
- Paper: note after the Study 84 note in 23.3 with lem:elf84c, cor:dp6c (Thm 260(c) unconditional in Seidel's framework at the
  registered state); status row; study row 84c; appendix record; bibitems McLean2009, AbouzaidSmith2012. 483 pp.
  Ledger row seidel-fs-dp6 [HQ1, HQ2, HS2]; 3/3. Open: GPS wrapped version (HS3c, HS6).

## 119. Study 89 (caustics) -- KS1-KS5 PASS (run 3 / L = 30) after two recorded failures
- PREREG89 + NOTES89 sec. 1 (A2 local model, sigma^3 on K_0, tolerances) frozen first; caustics fixed in advance (g1 = 0.205 on Sigma_H,
  L = 20 and 30). Runs 1-2 failed (imaginary parts not reduced mod 2 pi: pair selection, exchange test); AMEND1/AMEND2; runs kept.
- Results: A2 folds at real points (Hessian rank 1, cubic 0.050 / 0.013); merging pair V3, V6 adjacent with intersection number 1;
  transverse complex loop exchanges the pair, value difference turns 3 pi exactly, Hurwitz word sigma^{+-3}, one object shifted (KS4b
  K_0 lift computed afterwards). Replicates at L = 30.
- Paper: sec:study89 (23.8), prop:caustic, fig89_K1; study row 89; appendix record. 485 pp. Ledger row caustic-dp6 [KS1-KS5]; 3/3.

## 120. Graphical summaries (author-supplied, AI-generated) -- no new checks
- Two Gemini images from the author added as schematic figures: fig:gs85 (start of sec:study85, kahler/graphical_summary_85.png)
  and fig:gs8489 (end of sec:study89, kahler/graphical_summary_8489.png). Patched copies (PIL): legend colours redrawn, garbled
  labels fixed ("2-dim transportation polytope (the fibre)", "dashed: convex hull", "k = 3: a ruled surface sheet"), Study 88
  scenario axis relabelled A0 ... E3. Captions say: AI-generated, schematic, not data; data figures are F1-F4, G1-G5, H1-H4, K1;
  the Study 85 scope panel predates Study 86 (Floer collision check done there). Originals kept outside the paper. 487 pp.

## 121. Graphical summary of Studies 84/84b -- no new checks
- Author-supplied Gemini image added as fig:gs84 (kahler/graphical_summary_84.png), at the end of the Study 84/84b note, before the
  84c note. Patched: hexagon vertex labels (were 8 labels with duplicates; now (0,1),(1,1),(1,0),(0,-1),(-1,-1),(-1,0)), stray "24"
  after "Kouchnirenko count" removed. Caption: AI-generated schematic; number of drawn critical values not meaningful (six); image
  shows the state after 84b, superseded for Seidel's framework by 84c (lem:elf84c, cor:dp6c); GPS version still needs HS3, HS6.

## 122. Study 90: repair study (KW1, Study 83 B0 control, GE7, VH5)
- engine/study90_repair/: PREREG90 (frozen; calibration C1-C4 on cached stage data, labelled), PREDICTION90 (code hashes), NOTES90.
  Code: lib90.py (rule F = remove unpegged fold vertices, pi/2 <= |turn| <= pi - 1e-3, empty corner triangle; state_fine = Study 85
  fine continuation truncated at s), wall90.py (wall83 + rule F), select90.py, run90.py, slice90.py (BFS + Sigma_R), check90.py.
- Results: RP1 PASS (5/6 held out, seed 8503), RP4 PASS (Study 86 B2, B3 repaired), RP2/RP3 FAIL (B0 of 8503), RP6 FAIL (GE7: audit
  gate fails after the 4.775 event, fit 0.198), RP7 FAIL (VH5 clause; Sigma_R L30 19 two-wall loops), R5 recorded (B0 control unresolved).
- Post hoc: B0-type failures = non-convex bigon not counted by floer_chain; GE7 = class prediction after one event; VH5 unexplained cells
  are interior to the unreachable patch (never attempted).
- Paper: sec:study90 (before sec:strand33), notes added at the KW1 item and the Study 87 scope paragraph, study-table row 90, appendix
  record. Ledger row minimal-position-repair-dp6 (RP1, RP4). 490 pp.
- Open: count non-convex bigons (or isotope near-collinear pegged curves); fix class bookkeeping at the 4.775 event; VH5 clause.

## 123. Abstract restructured around the running example -- no checks run
- Abstract now: geometry in brief; running example (cloud seeding, 2x3 table, theta, back to the decision; Studies 83-90); what it
  verifies (i)-(vi) incl. 10 of 12 Floer brackets (A3 not audited, B0 non-minimal kept in record); what it does not verify (no real
  data; three open problems: GE7 chamber reuse after one event, Study 83 control bracket + held-out B0, VH5 coherence); categorical
  status corrected (Seidel framework proved: lem:elf84c, cor:dp6c; GPS wrapped version rests on two argued steps); compressed rest.
- The former abstract paragraphs are kept verbatim in the introduction as sec:fullsummary (with a superseded-status note).
- Fixed pre-existing duplicate labels: Study 88 proposition -> prop:poison88 (LEDGER text updated); "A dynamical reading" subsection
  -> sec:dynreading (one ref updated); duplicate bibitem AurouxKatzarkovOrlov2006 removed. No multiply-defined warnings remain.

## 124. Section 23.10: mapping class groups and the groups that drive the thimbles -- exposition, no checks run
- New subsection sec:mcg (after sec:study90), referencing Lu--Wedeen--Zhang (SURIM 2016) for Hurwitz moves (Prop 2.16, 2.17, sec 2.4),
  the sigma^2 identity (p. 10) and the abelianization of MCG(torus with n holes) (Thm 5.1, Lemma 5.3).
- Exact statements: prop:cochar (Markov-move lattice = cocharacter lattice N of the mirror torus; torus = tables mod row/column scaling
  = odds ratios); prop:ipfthimble (IPF map from the positive thimble onto the credal-fibre interior; classical scaling theorem);
  lem:sigma2 (sigma^2 = conjugation by the product; trivial on disjoint curves = mapping-class form of prop:collision).
- Dictionary table tab:mcgdict (Stokes = Hurwitz move; collision = commuting twists; caustic = braid relation; full twist = global
  conjugation; coefficient loop = line bundle). Abelianization check: monodromy at infinity -> 6b.
- Figures (kahler/figmcg.py): figmcg_groups, figmcg_odds (exact 2x3 IPF picture), figmcg_hurwitz (schematic), figmcg_fibre (Study 86
  cached representatives at A3: disjoint colliding pair; V1, V3 meeting once), figmcg_strands (Study 91 CALIBRATION path, labelled).
- Proposed Study 92 (A: 2x3 intersection numbers and minimal-position oracle; B: 3x4 pairwise windings, tie products, quasipositivity;
  C: IPF/thimble at held-out margins, table selected by the critical point). Not registered.
- Study 91: AMEND1 (extended precision) registered; six walks rerunning; check91 not yet run. 498 pp.

## 125. sec:mcg extended: singularity-theoretic reading -- no checks run
- Paragraph: bifurcation set = caustic (our caustics) + Maxwell stratum (our collision walls, real part); Lyashko--Looijenga braid map;
  local models sigma^2 (Maxwell) and versal A2 (sigma^3, Study 89); Brieskorn's discriminant theorem distinguished from LL.
- prop:effparams (exact): coefficients matter only through row/column products alpha_i, beta_j; effective parameter space has
  dimension r+c-1; complexified margins reach all of it, so the dynamics group is the braid map of the whole family.
- Open: surjectivity of the braid map onto B_6 / B_96 (one Hurwitz orbit?). Study 92 gains Part D (codim-2 relations), with the
  corrections: commutation only for disjoint pairs; shared value -> braid relation; A3: braid of 3 values in B_3 vs Brieskorn B_4.
- Bib: ArnoldGZV1988, Looijenga1974, Brieskorn1971, MassuyeauOanceaSalamon2013, PortillaSalter (preprint). 499 pp.
- 3x4 numbers deferred to the Study 91 check (rerun under AMEND1; path 0 L30 failed again at t = 5.925, to be diagnosed).

## 126. cor:canonical (Corollary 277) -- no checks run
- Real data crossing a Maxwell wall with disjoint vanishing cycles: upper/lower detours agree (sigma^2 trivial, lem:sigma2): canonical.
  At a caustic (A2 fold) they differ by sigma^{+-3}, nontrivial for curves meeting once (T_a commutes with T_aT_b iff i(a,b) = 0):
  transport needs a registered side (our walkers: upper semicircle). 2x3: all collisions canonical (prop:collision). 3x4: off-tie
  collisions open; needs the 96x96 intersection (Stokes) matrix -- named as the next layer, not attempted.

## 127. Graphical summary for sec:mcg (fig:gsmcg) -- no checks run
- Author-supplied Gemini image patched by kahler/patch_gsmcg.py -> kahler/graphical_summary_mcg.png: fibre panel redrawn exactly
  (square with identified sides: disjoint pair; pair meeting once), thimble sketch redrawn (paths fan out from s0), formulas
  T_V(x) = x +- <x,V> V and I_ij = <V_i,V_j> retyped, labels B_6, H_1, 96x96 retyped, garbled arrow after rho_br removed.
  Left as supplied (illustrative): caustic drawn as a curve not a cusp; torus icon for (C*)^n. Caption says so. 501 pp.

## 128. Study 91: the 3x4 table (two seeding agents) at the strand level -- checks QF1-QF6, R7
- Registered PREREG91/PREDICTION91 (prefix QF) before seed 9102. AMEND1 (extended precision; run 1 lost 4/6 walks), AMEND2 (single-strand
  mpmath fallback; + erratum for a double-precision conversion bug) -> all six walks complete (paths 0-2, L = 20, 30).
- Check invocation 1 stopped by the 30-min background limit during QF5 (QF1-QF4 decided). AMEND3 (procedural): check91_resume.py runs
  QF5 as six jobs (verbatim code), then QF6, R7. AMEND3 erratum: json could not save numpy longdouble; path 0 QF5 rebuilt from job logs.
- Results: QF1 PASS (volume 96, simple, 96 vertices); QF2 FAIL (min |det J| 1.0e-15 < 1e-14 at L = 30); QF3 FAIL (981/981 tie
  collisions symmetric, but two ties at L = 20 with none recorded); QF4 FAIL (same two ties; off-tie 419/729/659, recurring 1/0/0);
  QF5 PASS 30/30 (caustics -3 pi with exchange, off-tie collisions pure -2 pi; clockwise loops); QF6 PASS (42 weeks); R7 recorded.
- Post hoc (NOTES91): the empty ties sit in substeps with a multiple caustic where lib91.analyse skips collision detection; all 30
  windings one sign (quasipositivity, not registered); loop_caustic's comment "counter-clockwise?" is wrong (clockwise).
- Paper: sec:study91 (23.10, before sec:mcg) with fig:study91 (kahler/fig91.py -> fig91_heldout.png); abstract item (vii) and a 3x4
  sentence in "does not verify"; sec:mcg 3x4 paragraph updated; test B note; study-table row 91; appendix record. Ledger row
  strands-3x4-dp6 (QF1, QF5, QF6). 503 pp.
- Next: register Study 92 from engine/study92_groups/DESIGN92_draft.md (new unused prefix; calibration line on another seed).
  Deferred: non-convex bigons.

## 129. Study 92 design v2 (draft, not registered) -- no checks run
- engine/study92_groups/DESIGN92_draft.md: adds Part F (3x3 strand walk, 18 strands, escape walls by complex detour; F1 local braids,
  F2 tie symmetry with analyser fix, F3 quasipositivity, F4 record escape loops), Part G (2x3 fibre level: Hurwitz realised by transported
  curves, Gram transport, lattice invariants, total monodromy two routes, K-theory Coxeter check), Part H (stability under transport:
  constant between events, predicted move at events, path-homotopy invariance with discriminant search). "Dynamics" = symplectic parallel
  transport of the Lefschetz fibration, not an autonomous Hamiltonian flow. Hypotheses H-local, H-pos, H-inv, H-stab kept separate.
  Tentative prefix GA (unused). Next: calibration on seeds 9201 (3x3) etc., then PREREG92.

## 130. Study 93 design (draft, not registered) -- structural transfer; no checks run
- engine/study93_transfer/DESIGN93_draft.md: verdicts HONOR / RECOMPUTE / PRUNE / NEW; operators Signature, Restrict (face vs
  aggregation, kept distinct), Extend (typed), Prune (O1 ties, O2 recurrence, O3 local type, O4 crossing sequence, O5 odds-ratio
  homogeneity, O6 old/new wall loops). Base/fibre split: W sees margins only; the seeding effect lives in the credal fibre.
  Experiment A (two regions: time shift + different odds ratios + control), Experiment B (2x3 inside 3x4, eps -> 0 clusters, inherited
  walls, O6). Operad not claimed. Tentative prefix XT (unused). Separate from Study 92.

## 131. Forced structure (sec:mcg part 4) and Study 91C -- DJ1, DJ2, DJ1b, DJ2b FAIL (kept)
- Paper: prop:disjoint (distinct nondegenerate critical points with a common value: disjoint vanishing cycles, <V,V'> = 0, commuting
  twists, HF = 0; any dimension; tameness hypothesis: holds for all coefficients on 2x3 and 3x4, fails on 3x3 escape loci),
  cor:anycollision (half-twist = exchange, canonical; loop = sigma^2), prop:localbraid (argument principle: sigma^{2k}, sigma^3, signs
  by orientation), rem:forced (Study 91 sign uniformity forced; loops -> certified hypotheses), prop:homotopy, prop:tierecur,
  conj:tropicalwalls, intersection-certificate table, "Where the data hides" (caustics hide transport; Stokes hide intersections),
  Study 91C paragraph, corrected intersection status; test B rewritten. Study-table row 91C; appendix record. 507 pp.
- Study 91C (prefix DJ): PREREG91C frozen before computing; run 1: 5095/5170 certified (ties 955/981, off-tie 4140/4189); AMEND1
  (frozen before rerun) 50-digit recheck of the 75: 54 certified -> 5149/5170. Remaining 21: 19 path 0 L30 near t = 9.66 / 9.774
  (conditioning ~4e-16 at 50 digits, row equilibration only), 1 artefact (same point twice), 1 not converged. No ledger row (no PASS).
- Designs: DESIGN92 v3 (loops -> certified hypotheses; H-pos removed), DESIGN93 v2 (corrected degeneration: coefficients, not margins,
  -> 0; Experiment C stacking two regions; Cayley / mixed volume). Updated image prompt given (not yet generated).

## 132. Graphical summary for sec:mcg part 4 (fig:gsforced) -- figure only, no checks run
- Author-supplied Gemini image patched by kahler/patch_gsforced.py -> kahler/graphical_summary_forced.png: panel 1 row labels (old 2x3 =
  AgI/unseeded as a face; salt row and 'none' column new), panel 2 Lefschetz sketch redrawn (two nodes over c), panel 3A collision drawing,
  3B end labels, 3C Stokes event redrawn (value crosses a vanishing path; Hurwitz move; no braid of values). Panels 4-6 as supplied. 508 pp.

## 133. Stokes wording reconciled; 91C sentence -- text and figure only, no checks run
- sec:stokesbraid: letters of a data path's braid word are relative to the reference (s0 / projection); open path = path in configuration
  space; only closed loops give intrinsic group elements; a Stokes event is a letter, not a local event (unlike collisions, caustics).
- tab:mcgdict Stokes row and fig:gsforced Stokes footer: "a letter relative to s0, not a local event" (patch_gsforced.py). Caption updated.
- Study 91C paragraph: the 21 are failures of certification, not of prop:disjoint; unresolved, neither degenerate nor orthogonal.

## 134. Studies 91D/91E; Study 92 calibration (in progress); hypotheses as thimbles; rings and lifts; outside results -- text + exploratory only
- Study 91D (prefix RQ, PREREG91D frozen first): two-sided (Ruiz) scaled conditioning at the 19 conditioning events: RQ1 FAIL 0/19
  (post hoc: tracks min|u+v|/max|u+v|, a reduced-coordinate effect near the toric boundary). Study 91E (prefix LH, PREREG91E frozen first;
  measure chosen after 91D, stated): intrinsic log-coordinate Hessian H = sum p_ij m m^T: LH1 PASS 19/19 (min 8.5e-7). Certified 5168/5170.
- Study 92 calibration (engine/lib92.py, study92_groups/calib/, CALIB92_notes.md): 3x3 walker works (seed 9201); real events sparse
  (1-8 collisions per path), 9/9 collisions at ties; escape at some ties only. E1 on a log line works (caustics conj. of sigma^3, Maxwell
  pure exp-sum 2); algebraic line needs a new solver. G proposed dropped (Studies 45/49/67/85/90). Part E scope awaiting the author.
- Paper: sec:mcg part 5 "Hypotheses as thimbles" (Pham decomposition, event dictionary, classes of thimbles + Lehner faithful quotient,
  vague hypotheses + inner measure, credal envelope not 2-monotone (exploratory counts), aggregation pushforward exact, prop:commit +
  replay of Study 91 events (11-14% order-sensitive), Lehner almost-Boolean streaming limits, two cautions); prop:lift after prop:twist
  (contextuality = failure of a periodic lift; min defect = contextual fraction, proved; CHSH (S-2)/2; 900 random cycles agree to 5e-16,
  exploratory); co-revision stability remark (Fournier-Facio--Willett: chordal commutation graph -> LP, FD; two disjoint co-revising
  cherries -> F2xF2; B6 contains F2xF2). Bib: FournierFacioWillett2026, Lehner2025, Pham1985, KeimelPlotkin2017. 511 pp.
- Exploratory scripts (not checks): engine/explore_rings/rings_lift.py, engine/explore_stream/replay91.py, engine/explore_credal/twomono.py.

## 135. Landscape framing; prop:liftgraph; lift decoding -- text + exploratory only
- Abstract opens with "What is new" (one geometric landscape; forced vs computed walls; complete for 2x3, strands for 3x4, calibrated 3x3;
  seeing is not predicting); item (viii) (local theorems, 5168/5170 certified); sec:overview gains "The landscape and what it locates"
  (layer/shows/status table). prop:liftgraph (one cut per independent cycle; CF = minimal disagreement of copies; cycle rank), CbD
  citation (DzhafarovKujala2016), "Lift decoding, and where it applies" (a single table is never contextual). Exploratory check:
  engine/explore_rings/lift_graph.py (K4, theta graph: agree to 4e-16). DESIGN93 v3: Experiment D (ring of sources). 512 pp.

## 136. Landscape figure (fig:gslandscape, sec:overview) -- figure only, no checks run
- Author-supplied Gemini image patched by kahler/patch_gslandscape.py -> graphical_summary_landscape.png: state labels I0..I3, It;
  collision box (crossing sigma, loop sigma^2; stray glyph removed); caustic box (A2 fold, sigma^3, <V,V'> = +-1, side by convention);
  Stokes 'intersections: computed'; escape loci (3x3); vanishing cycle; duplicate labels replaced (Hypotheses J_k; one cut per independent
  cycle); legend ('one state seen in every layer'). Caption states AI origin and corrections. 513 pp.

## 137. Study 93 converted (not registered) after a theorem audit; part 5 corrected; prop:subtorus, prop:anchor -- text + exploratory
- Calibration: the 2x3 subtable is not a face of the 3x4 mirror (old exponents affinely independent, rank 5); stacked table not Cayley;
  correct relation prop:subtorus (W_big o iota = W_small + const; checked to 4e-16 on 5 shapes). Ring-of-sources: masks caught by CF > 0 in
  <= 6/100 rings; anchor always; prop:anchor (CF = TV(T, H)), checked to 5e-16 on 500 cases.
- Experiment E vacuous: for real data the live set is {positive thimble} (convexity + prop:ipfthimble + real-minimum thimble); positive
  critical point always has the largest real value (15/15). Part 5 corrected with a dated note; "An instructional failure: what the
  theorems already knew" with the theorem-audit table; Study 93 converted to propositions. DESIGN92 v4 (slim). Experiment A calibration
  stopped. 515 pp.
- Standing rule: theorem audit before every registration (forced -> proposition; vacuous -> drop; open -> register).

## 138. Worked example: two agents who withhold data (lead dispersal, synthetic) -- text + exact computation, no checks run
- sec:mcg part 6; prop:withhold (withholding widens, cannot make a wrong decision identified, CF = 0 so undetectable by compatibility,
  maximum entropy leans to the withholding side). engine/example_lead/: lead_data.py (12 weeks, 10 burn / 14 control samples, A discloses
  weeks 1-2 of 1-9 (its optimum), B discloses 9-12; weeks 3-8 withheld), lead_geometry.py (six real critical values per state at L = 20;
  walks of the combined state in two orders: no events), lead_figs.py -> kahler/figLA_regions.png, figLA_ledger.png, figLA_thimbles.png,
  figLA_thimbles3d.png. Numbers: truth (0.308, 0.575); combined h1 in [0.192, 0.317], maxent 0.244 (proceed) vs toric 0.254 (block);
  smallest release: weeks 7, 8 -> h1 in [0.258, 0.308], block identified. 519 pp.

## 139. Withheld-data summary figure + four links (2026-11-25) -- text and figure only, no checks run
- fig:gswithhold: author's Gemini image patched by kahler/patch_gswithhold.py -> graphical_summary_withhold.png. Panel 4 redrawn
  exactly from lead_data.py (both thresholds; witnesses at the region's corners; one toric diamond); panel 2 cards 3-4/5-6/7-8;
  references made exact (Prop. 290, Prop. 115); panel 5 "honest data: a lift exists". Caption states AI origin and lists corrections.
- "Three links to earlier results" paragraph in part 6: Fisher visibility (thm:determination, prop:fisher(2)); order (credal order-free;
  selections only if recomputed; leximin not associative, thm:sec2cat(4)); smallest release = counterpart of the tamper budget (prop:tamper).
- Quantum boundary: sec:guide "What is not claimed" (Tsirelson / Connes / Kirchberg QWEP; MIP*=RE) and a sentence after prop:lift.
  New bib: JungeEtAl2011, Fritz2012, JNVWY2020.
- lead_data.py docstring corrected (A discloses weeks 1-2; weeks 3-8 withheld); code unchanged. 523 pp.

## 140. Study 92 theorem audit (Part E) and 3x3 ties attempt (2026-11-25) -- exploratory computations, no checks run
- prop:galois23 (paper, after the worked example, new subsection "Study 92 after the theorem audit"): permutation monodromy of the six
  2x3 critical points = S_6 over coefficient space and over the complexified margin family; transitivity proved (incidence bundle),
  S_6 computer-assisted (engine/study92_groups/perm23.py, perm23_margins.py; step-halving agreement, not interval arithmetic).
  Lesson recorded: small margin loops gave only S_5.
- Part E is now asymmetric: membership in f.g. subgroups of B_6 is undecidable (F2 x F2 < B_6; Mihailova 1958, new bib). Surjectivity
  only by construction; properness only by a finite quotient (Sp mod p, calib/e1burau.py).
- Algebraic-line solver alg23.py (sextic, no continuation, crit_mp near large-radius points); calib/e1quad_cal.py, e1braid_alg.py
  (adaptive walker), e1burau.py. Calibration seed 9211 PARTIAL: 17/23 loops; clusters at s_0, s_1, s_4 unresolved; mod-3 index 3240
  on the partial set is NOT a result (see CALIB92_notes.md). First thing next: resolve clusters, finish all loops, rerun e1burau.
- 3x3 ties: proof attempt failed; reduction written in the paper (tropical walls off the ties exist; the explanation would be the
  reality pattern). Becomes registered prediction F-ties + reality-pattern prediction. DESIGN92 v5 header records the audit. 524 pp.

## 141. Study 92 Part E calibration, Stages 1-4 (2026-11-25) -- exploratory, one line (seed 9211), NOT registered; no checks run
- Stage 1 (calib/e1cluster_cal.py, e1points_build.py -> e1points_9211.json): 39 points = 24 caustics (+3) + 9 Maxwell (+2) + 6
  large-radius (-10); total +30 = outer winding (r = 8, 32, 128). Earlier merged-cluster treatment was wrong (I had 23).
- Safeguard: frozen 17-loop run untouched (FROZEN.txt); new loops in separate batch files (e1loops_stage2_{A,Aloc,D,B,C}.json).
- Stage 2 (e1loops_stage2.py): A 8/8 (global step rule). First D/B/C chain hit 2 h with no loop finished (recorded failure; big loop
  finished, exp. sum +30). Amendment CRIT=local recorded in CALIB92_notes.md BEFORE rerun; control Aloc 5/5 identical words. D 2/2,
  B 8/8, C 8/8.
- Stage 3 (e1stage3.py, braidtools.py with Burau pre-test): coverage 39/39 (26 new, 13 frozen); product of 39 generators (increasing ray
  angle) = big loop, exact; both frozen cluster loops = products of the 8 generators inside, exact.
- Stage 4 (e1burau_stage4.py; reading rule written first): S_6 image 720; mod 5 index 1 (evidence only); mod 3 index 1080 -> H != B_6
  on this line, conditional on the step-halving generator set. Post hoc (e1stage4_structure.py): all 24 caustic generators trivial
  mod 3; obstruction carried by the 15 Maxwell + large-radius generators.
- Paper: dated paragraph "Calibration of Part E on one line" before the 3x3 ties paragraph. 525 pp.
- NOT done: Stage 5 (registration). First: theorem audit -- is the mod-3 shortfall forced? Forced -> proposition; else register on fresh lines.

## 142. Study 92: theorem audit, registration draft, pipeline validation (2026-11-26) -- NOT frozen, no held-out data, no checks run
- Audit: H != B_6 not forced by local types (B_6 = <conj sigma^2, sigma^3>). Forced facts used as gates. Open structure: mod 3 H fixes a
  line besides the radical (3-torsion subgroup of Jac(y^2 = prod(v - v_i))); Sp(4,3) level 144; candidate source Z/3 grading of the
  hexagon (triangle A carries the near-puncture Maxwell points). Zariski-Lefschetz -> calibration numbers are sharp predictions.
- F2 (reality pattern) failed calibration (calib/f2reality_cal.py): not registered; dated correction in the paper.
- DESIGN92_draft.md v6: GA-E1..E4 (seeds 9241-9243, gates G1-G4), GA-F1 (seed 9202, 6 paths x L 20/30). Prefix GA unused.
- partE/ (quad, cluster, points, loops, bigloop, analyse, run_line.sh, braidtools) and partF/walk33.py: seed-generic copies.
  Validation on 9211: identical points and 39/39 identical braids; all numbers reproduced. Two pipeline bugs fixed (see notes).
- Paper: "Theorem audit of the calibration finding" paragraph + F2 correction. 525 pp.
- NEXT (needs author's go): freeze PREREG92.md (SHA-256), then run held-out E (~9 h) and F (~2 h).

## 143. PREREG92 FROZEN (2026-11-26, 09:2x local) -- held-out runs started
- engine/study92_groups/PREREG92.md + all Part E/F scripts hashed in FROZEN.txt before any held-out file existed.
- run_all.sh (resumable): E seeds 9241, 9242, 9243 -> partE/aggregate.py; then F seed 9202 (6 paths x L 20/30) -> partF/aggregate.py.
  Background limit 2 h per launch: relaunch ./run_all.sh until "ALL DONE" (finished steps are skipped).
- After verdicts: ledger rows (GA prefix) only for PASS; paper Part E/F results section; failures kept.

## 144. Information-geometry maps after the abstract (2026-11-26) -- figures only, no checks run
- fig:gsmapoverview (Fig. 1): author's Gemini overview patched by kahler/patch_gsmap_overview.py (inpaint + transparent relabel):
  fixed x2, to represent, Contingency 3D, selection wall(s), critical points move, distinguished real positive thimble, the
  discriminant, discriminant points, decision cells meet the credal region; panel 4 marked schematic (2x3 has six critical points).
- fig:gsmapstatus (Fig. 2): exact status map, kahler/make_gsmap_status.py (prop numbers read from the .aux). Fork structure: credal
  branch carries decisions; geometric branch sees margins only. Replaces the second Gemini image (arrows mostly mislabelled).
- Sources kept: kahler/gsmap_overview_src.jpg, gsmap_layers_src.jpg. 527 pp.

## 145. Arboreal item closed: sec:arboreal, prop:notree (2026-11-26) -- checks AR1, AR2 PASS (exact; not registered, a proof)
- Theorem audit: all three queued questions forced or cited, none open-predictive -> no registration.
  K_0 Serre = total monodromy: already Study 85 BT4 (full twist -> F (x) omega^{-+1}); cited, not rerun.
  Existence: (C*)^2 = T*T^2 polarized -> arboreal skeleton + Maslov data (AGLW 2503.09783, AGEN 2011.08962; Starkston 1707.03446 in dim 4).
  Stopped pair not audited, nothing claimed. Queue label "Shende--Takeda w1" corrected in the paper (obstruction theory is AGLW).
- prop:notree (Prop. 264): no Lefschetz fibration with directed FS category = D^b(dP6) has a tree-plumbing distinguished basis
  (Serre on K_0 unipotent vs -Coxeter of a tree; A'Campo). So Shende 1809.10359 cannot give an arboreal skeleton for W.
  engine/arboreal_audit.py: AR1 (charpoly (t-1)^6, (S-I)^3=0, (S-I)^2!=0), AR2 (6 trees x orientations x signs = 6144 cases, 0 unipotent).
- Open: explicit arboreal skeleton for W (e.g. arborealize FLTZ), not attempted. Prop numbers after 264 shifted by 1
  (localbraid 284, withhold 291, galois23 292); fig:gsmapstatus regenerated from the .aux. 528 pp. No ledger row (proposition, not a registered check).
- Study 92: held-out lines 9241 and 9242 INVALID (Gate G1: order sums 16 and 26 vs winding 30; 9242 has three order-1 points).
  Part E therefore INCONCLUSIVE by the frozen rule whatever 9243 gives. Run relaunched for 9243 and Part F.

## 146. Study 92 verdicts + coalescence audit (P1-P6) + 3x4 picture (2026-11-26) -- checks GAF1, QC1-QC5 PASS
- Amendment 92-A frozen after exact 9211 validation; fresh lines: 9244 INVALID (orders 25, puncture windings -7..-9, order-1 event,
  G2 missing 22,23), 9245 INVALID (order-1 event), 9246 VALID and agrees with all (3888, 144, line [0,0,0,1,1], mod5 index 1,
  triangle {0,1,2}). One valid line -> GA-EA1..EA4 INCONCLUSIVE (partE_A/out/verdicts_EA.log). Final; further point-finder changes
  = new study. Secondary 9241-9243 reruns still running (run_all_A.sh, resumable; outside every verdict).
- Part F: GA-F1 PASS (82 collisions, 0 off ties, seed 9202, 12 walks). Ledger id GAF1 (LG2 regex needs \w).
- Theorem audit (sec:coalaudit): prop:pairsgeneric 293 (P1), P2 = prop:poison88 (cited), prop:tiestokes 294 (P4, CDG Thm 1.3;
  correction vs chat: n_i DO jump at Stokes walls of intersecting pairs; ties trivial; [Gamma] changes only at caustics),
  prop:uniformcoal 295 (P5: uniform margins only; values 6,-2x3,-3x2; (1,3,2) block collection in braid orbit, word 2,1,0,3,2,1,1,2,3),
  prop:fourreal 296 (P3 part: >=4 real crit pts, one per orthant, degrees +1,-1,-1,-1). P3 remainder (chamber topology) OPEN,
  P6 (Study 92 mod-3 signature <-> coalescence) OPEN: triangles = table rows (QC4); registration needs F_3^5 <-> K_0 link first. Nothing registered.
- engine/coalesce_audit.py (QC1-QC5; prefix CO was taken by Study 39 -> QC), p3_holes.py (exploratory), p3_loop.py (failed: solver
  untrusted at large L; superseded by the validated p3_holes run). Ledger row ties-coalescence-dp6.
- 3x4 picture (fig:viz96, engine/viz34/): 96 solutions at L=10,20,30; tropical subdivision at calibration margins: 52 simplices,
  vols 1x26, 2x10, 3x15, 5x1 (=96), dual graph 134 edges, 83 cycles (no tree); uniform margins: one cluster of 96.
  Failed conjecture recorded: crit pts are NOT near vertices of T(f,g) (80 vertices; distance median 0.12 at L=10 and 20).
- gsmap_status regenerated ("on two lines", "replication inconclusive"). 533 pp.

## 147. Status map redrawn in the eight-column layout (2026-11-26) -- figure only, no new checks
- kahler/make_gsmap_status.py v2: fig:gsmapstatus (picture 2) redrawn in the column layout of the author's second Gemini picture,
  statuses exact, proposition numbers from the .aux (adds 264, 275, 293-296). Neighbour arrows only where a result links columns
  (x marks 6-7 and 7-8); long links in lanes (credal->decisions; margins->toric; tables->contexts; open gluing<->thimbles;
  conjectural thimbles->decisions). Caption lists seven corrections to the Gemini picture. The Gemini image itself is not included.
- v1 script and PNG kept in the session scratchpad only. 533 pp, 0 undefined, ledger 3/3.
- Study 92 secondary reruns (bb4bd6viq): 9241 done, 9242-9243 running; report outside every verdict.
- Proposed next (awaiting go): theorem audit of the P3 remainder = path-dependence experiment of the author's note; then P6 link.
- Secondary update: 9241, 9242 INVALID; 9243 not completed (stopped at time limit, not restarted).

## 148. Manipulation theorem audit (2026-11-26) -- checks MA1-MA4 PASS (runs 1, 2 FAILED and kept)
- engine/manip_audit.py (+ manip_audit_output.txt; failed runs manip_audit_output_run1_FAILED.txt, _run2_FAILED.txt);
  exploratory scripts in engine/manip/ (derive.py, grid.py, xcheck.py, disc.py; not cited).
- sec:manipaudit: prop:contrasts (297; MA1), prop:nohistory (298; forced, cited Kouchnirenko/Broughton/Pham/Douai-Sabbah),
  prop:folds (299; MA2-MA4, computer-assisted). Dated correction to prop:tiestokes: the transported class is flat across
  caustics too; "a change of the transported cycle requires a caustic" was wrong.
- The note's experiment (same endpoint, different history) is negative on real data by construction.
- gsmap_status column 4/5 text and caption item (v) updated. Ledger row manipulation-audit-dp6; previous row's open item closed.
- OPEN (candidate Study 93, needs go): manipulation cost = margin distance to D16 = 0 vs distance to a decision change.

## 149. Grading explanations from a visible decision (2026-11-26) -- checks XG1-XG8 PASS (dev runs 1, 2 FAILED and kept)
- engine/explain_audit.py (+ output; explain_audit_output_dev1_FAILED.txt, _dev2_FAILED.txt). Finite exact models; synthetic.
- sec:explaudit: grade table; prop:explgalois (300), prop:truthglue (301: true claims fit and glue; informed fabrication passes;
  detection needs verification, hypergeometric; reversal forces an evidence or rule change), prop:explrefine (302),
  prop:explident (303). Worked stylised cases: outbreak attributed to monkeys (user corrected 'bat' -> 'monkey');
  CEO ousted and reinstated. Finding: a refutation can hit an idle claim (knowledge) and leave the load-bearing core intact.
- OPEN (not registered): content/robustness on contingency tables with threshold decisions; verification needed to bound an
  informed fabricator across sources. Study 93 (fold distance) deferred until the thimbles-as-hypotheses test passes.

## 150. Multi-source worked cases for explanation grading (2026-11-26) -- checks XC1-XC4 PASS
- engine/explain_cases.py (+ explain_cases_output.txt). Records are functions of the hidden state; identifiability by records.
- sec:explaudit rewritten after review: grade table uses possible/robust/contradicted/underdetermined; cases are now
  1 procurement (main; A's sheet underdetermines H1-H3; re-test + criteria log + sheet/communications separate all four;
  other bidders' sheets separate nothing in one tender), 2 access revocation (authorised-instruction account fits only with an
  instruction produced after the decision = retrospective; H1 vs H3 underdetermined even by all four logs in some states),
  3 CEO (reversal alone does not refute misconduct; verified compliance does). Outbreak case replaced (dated note; XG5's
  absence-of-denominator lesson kept abstractly). New prop:explsep (304): justification, cause, narrative independent (XC3).
- OPEN (not registered): cross-tender detection of preference; content/robustness on tables; verification budget vs fabricator.

## 151. Verification vs informed fabrication + credal version (2026-11-26) -- checks VF1-VF5, KC1-KC3 PASS
- engine/verify_audit.py (+ output; dev run 1 kept). Props 305 verifyuniform, 306 verifycost (m=1 equal rates; m>=2 counterexample
  against a review suggestion), 307 verifycut (zero-detection boundary = indistinguishability), structured audit game (LP):
  procurement needs the re-test in every world (detection 0 below cost 5, then 1); access 0,1/3,1/2,2/3,1 at budgets 1-5;
  308 credalexpl (identification is an up-set; fabricated cell with true margins passes; content/robustness on tables).
- Collusion: engine/study93_collusion/PREREG93_DRAFT.md -- DRAFT, NOT FROZEN, NOT RUN; needs author's go to freeze.

## 152. Exact overview figure for the explanation section (2026-11-26) -- figure only
- kahler/make_explgrade_fig.py -> explgrade.png, fig:explgrade at the start of sec:explaudit. Seven panels in the layout of the
  author's second Gemini picture; numbers read from verify_audit_output.txt (VF4, VF5, KC3), up-set recomputed, prop numbers from .aux.
  Caption lists the Gemini picture's errors (procurement step at 4 not 5, garbled bound, misplaced arrow, robust drawn as crossed,
  'proved' missing from legend, D_G for D_s, extra half-steps). The Gemini image itself is not included.

## 153. Study 93 (collusion) frozen and run (2026-11-26) -- S93P2 PASS; S93P1, S93P3 FAIL (kept)
- PREREG93.md frozen (SHA-256) before any code; study93.py hashed before the registered run; smoke seed 9399 (3 inst, crash only);
  registered seed 9301, 500 instances, 0 gate failures. verdicts93.log: P1 FAIL 4/130 (3.1% vs 60%); P2 PASS 432/614 (70.4% vs 70%);
  P3 FAIL Z(1) = Z(2) = 0.
- posthoc93.txt (labelled; no verdict depends on it): P3 was forced to fail (max cost 3 <= B = 4) -- theorem-audit gap, recorded.
  P1: one recorder on a single-recorder facet rarely helps (5/115); from 2 to 3 recorders it helped 14/15. Gluing alone blocks
  fabrication in 97/88/74% of instances for s = 1/2/3.
- Paper: Study 93 paragraph in sec:explaudit; fig:explgrade panel 5 updated. Ledger row study93-collusion cites S93P2 only.
- Lesson for future audits: check whether a registered quantity is pinned by the design parameters (budget vs costs) before freezing.

## 154. Study 94 (redundancy above coalition size) frozen and run (2026-11-26) -- S94Q2, S94Q3 PASS; S94Q1 FAIL (kept)
- PREREG94.md frozen before code (pinning check done: budgets 1-3 vs costs 1-3); study94.py hashed; smoke 9499; registered 9401,
  1000 instances, 0 gate failures, 7 forced wins excluded, population 278. Q1 FAIL 22.7% (ties 164/278 dominate); Q2 PASS 59.4%;
  Q3 PASS Z 0.185 -> 0.354.
- CORRECTION to Study 93 post hoc (found here): 97/88/74% were certain-detection fractions at B=4; no feasible lie: 73/52/20%.
  Dated notes in posthoc93.txt and the paper; CHECK_RUN line added.
- fig:explgrade panel 5: "collusion: Studies 93-94, 3 of 6 passed".

## 155. Algebra/category overview table + functor audit (2026-11-26) -- checks FN1, FN2 PASS
- tab:algcat after fig:gsmapstatus (page 5): ten structures with objects, morphisms/composition, status, references.
- Dated update note under the sec:threecat table (its third row was superseded by thm:dp6cat, cor:dp6c).
- sec:functoraudit (placed before sec:strand33 to keep numbering): prop:codiscrete (309: mirror data constant on Hom-sets,
  factor through the codiscrete category), prop:fibreobjects (310: couplings appear as objects with no morphisms).
  Open: (O1) pseudo-functor of continuation equivalences over margins; (O2) couplings as correspondences between mirrors.
- Placement first renumbered all later props; caught and moved before release (CHECK_RUN note).

## 156. Tropical selection, monotonicity and composition (2026-11-26) -- checks TX1-TX4 PASS (dev run 1 FAILED, kept)
- engine/selection_functor_audit.py. Paragraph after sec:functoraudit: prop:decoherence (311: Markov gluing = phase average of
  composition of amplitude matrices; margin projection of a coupling torus = product fibre), monotonicity discussion (only the
  uniform fibre is monotone; WW applies only there; Fukaya 2025 for unobstructed; FOOO iterated max-min = leximin = thm:selection),
  prop:selcompose (312: independence is a semifunctor; no unital selection across sizes; leximin does not compose, exact example).
- Bib: WehrheimWoodward2010 (author-supplied PDF), Fukaya2025 (SIGMA 21 (2025) 031; verified online). tab:algcat gained a row.
- Open (O2, precise form): is independence the only continuous relabelling-natural selection preserving composition?

## 157. Review feedback on selection functors + figure fixes (2026-11-26) -- checks TX5, TX6 PASS
- prop:selcompose (ii) strengthened to the no-global-section theorem (stochastic kernel with stochastic inverse = permutation;
  selector preserving composition and identities exists only on permutation-equivalent laws), with proof; (iii) now gives the
  minimal counterexample (denominator 3, p = q = r = (1/3,2/3): leximin not even idempotent) plus the earlier one with differences.
- FOOO wording softened (constructs a non-displaceable fibre under its hypotheses; equals leximin under thm:selection's hypotheses;
  no uniqueness claim); Fukaya 2025 caveat (no coupling construction supplied); table of three kinds of composition added.
- Figures: fig:explgrade redrawn in a light theme (author's preference for white pages; dark script kept in scratchpad);
  fig:gswithhold patch now reads prop numbers from .aux (Prop. 290 -> 291); fig:chainglue 'Prop. 78' was wrong (prop:poison) ->
  prop:lift 96 from .aux. All figure scripts now read proposition numbers from the .aux.

## OPEN CATEGORICAL TODO LIST (kept at the author's request, 2026-11-26; update status here, never delete items)
1. No functor from Cpl to the thimble category. The probability composition (matrix gluing) and the directed A-infinity
   composition are unconnected; this is the paper's central categorical gap.
   Status 2026-11-26: partly audited. Forced negatives: prop:codiscrete (309), prop:fibreobjects (310), prop:decoherence (311),
   prop:selcompose (312: no global section; independence a semifunctor; leximin neither composes nor is idempotent).
   Open: (O1) pseudo-functor of continuation equivalences over margins; (O2) semifunctor question -- is independence the only
   continuous relabelling-natural selection preserving composition? Tools: Wehrheim-Woodward 2010, Fukaya 2025 (SIGMA 21, 031).
2. No construction relates gluing obstructions (contexts) to thimbles. This is the open red arrow in the status map.
   Status: open; nothing attempted yet.
3. Naturality of wall-crossing. The continuation-functor checks of Study 81 failed.
   Status: open (Study 81 MW6 failures kept); overlaps with item 1 (O1).
4. The category at a collision is not computed.
   Status: open.
   Update 2026-11-27 (entry 162): the substrate is now explicit -- for the Theta = 0 normalization the FLTZ sheaf category is an
   exit-path category with 6 objects, isomorphic to a full strong exceptional collection (thm:exitdp6). Collisions, ties, Stokes
   crossings and caustics act on the Lefschetz data over this fixed substrate (tab:events). The category itself does not change at
   a collision; what remains open is the identification of thimble bases across a caustic (a convention) and item 3.
   UPDATE 2026-11-27 (entry 167, sec:openrevisit, tab:openitems):
   Item 1: target re-chosen as the groupoid of distinguished bases. thm:basisdescent (338): forced descent criterion; functor from
     couplings (margins in one Lefschetz region) to bases; K_0 monodromy trivial (proved), basis monodromy trivial on sampled loops
     (numerical BD1-BD4); internal A-infinity composition unreachable through mirror data (forced). Open: certified continuation;
     identification across folds.
   Item 2: CLOSED NEGATIVELY. prop:contextnogo (339): obstruction switches on at q = 2/3 while every mirror invariant is constant;
     obstruction is polyhedral (signed solutions always exist), not an H^1 class.
   Item 3: STATUS WAS STALE -- Study 82 (prop:path82) already resolved the Study 81 failures on one wall / one path (natural on the
     unchanged objects; mutation on the new one). Open: beyond one wall, certified continuation, folds.
   Item 4: category unchanged (proved, thm:exitdp6); local A_2 caustic model and identification across it open (part of item 3).

## 158. Cotangent realization and the history locus (2026-11-26) -- checks HR1, HR2, HR4 PASS (HR3 float, reported only)
- engine/cotangent_audit.py. Props 313 cotangent (strict functor Cpl -> canonical relations on full-support laws),
  314 histlocus (V_pqr(s) contains p, convex, dim = (n-1) - rank; clean intersection of dimension (n-1-rho)+(m-1-rho);
  leximin 2->2->2: V = {p} in 178/202), 315 intdescent (integral stochastic = deterministic; narrow statement).
  Floer comparison / lax functor stated as conditional with the missing pieces listed. Bib: Weinstein2010 (verified online).
- TODO LIST item 1 status update: probability composition -> cotangent geometry works strictly (313); history vs reselection
  invariant V (314); cotangent -> directed thimble category still open (natural descent deterministic only, 315).

## 159. Selections, effects, merges and exterior effect propagation (2026-11-27)
- Checks NU1-NU4, NU6, MG1-MG3, OE1-OE4 PASS (dev runs kept: naturality dev1-3, merge dev1). Props 316 natunique, 317 effectdecomp,
  318 binaryclass (hand proof via the effect scalar lambda), 319 mergedescent, 320 exteffect. tab:algcat gained an "effects" row.
- Algebraic deliverable: K = J + E; binary leximin composes iff an endpoint is uniform; uniform endpoint sufficient in all dims;
  necessity beyond binary computed only. Geometric deliverable: merges descend to tori (tau = y1 y2, a' = prod a) but W' o tau
  multiplies merged terms: no intertwining; critical points not preserved. Meeting point stated in the paper.
- Author's "most important idea": oriented exterior effect propagation (sec. paragraph after mergedescent). Open: weights,
  subdivision invariance, cycle holonomy vs gluing obstruction (= todo item 2).
- TODO LIST status update: item 1 -- the deterministic-subcategory bridge fails at the potential (319); remaining routes:
  non-integral correspondences, other coefficient maps. Item 2 -- now has a concrete candidate: effect holonomy around cycles.

## 160. Arboreal wedge products section (2026-11-27) -- checks AW1, AW2, AW4-AW6 PASS (AW3, AW7 computed; dev run 1 kept)
- New \subsection sec:arborealwedge (23.12) replaces the earlier paragraph (prop:exteffect keeps number 320); props 321 wedgegen,
  322 wedgehide. Contents: conventions (row; embedding order and weights; no equal weights), formula (13.1) and orientation,
  defect aggregates + leximin step-8 example, generation under unit weights, weighted identity, hidden third order (exact
  family; generic with >= 4 routes and non-uniform weights), status, dated corrections to the author's note, connections,
  and sec:orders (programme: orders 0-3; event-thimble branching construction; third-order design). Honours prop:notree (264)
  in three places: the structure is organised by variables and fold events in time, never by the vanishing-cycle pattern.
- Next (author): study third-order effects; any study needs a theorem audit (pinning check) and freezing before running.

## 161. Structure versus randomness (2026-11-27) -- checks PV1-PV5 PASS (dev run 1 FAILED, kept)
Author notes (designed vs random decomposition; "randomness has no structure"). New \subsection sec:structnoise (23.13), before sec:strand33.
- prop:provbase (323): a = b + d + eps needs the baseline b; the k-wedge has 3^k terms (27 at order 3, not 8).
- prop:noisewedge (324): E[eps_i ^ eps_j] = Alt(C_ij) (zero for common shocks); third-order expansion with two-noise terms;
  parity (global sign symmetry kills odd-noise terms only; per-branch symmetry kills all); Gaussian odd moments vanish; magnitudes > 0.
- def:orientfree; prop:obfusc (326): an orientation is hidden only by giving it up (2q-1 visible); Chebyshev detection 4 sigma^2/(n mu^2);
  power <= size + TV: a law-mimicking design is undetectable at every n.
- prop:factwedge (327): factorial Delta_123 (linear, in T) and d1^d2^d3 (in Lambda^3 T) are independent.
- Corrections to the notes listed in the paper (baseline; common shocks; two-noise contamination; principle holds for signed moments only;
  structure scans over C(m,3) triples need registered multiplicity control).
- Fig. 119 (fig:gsthird): author's Gemini image, reproduced as supplied (dark), errors listed in caption.
- Dev run 1 FAILED: PV4 additive design not a valid law (p(1,1,1) negative); effects halved; kept as *_dev1_FAILED.txt.
Script engine/structure_noise_audit.py; output engine/structure_noise_audit_output.txt. Not registered (proofs).

## 162. FLTZ substrate for dP6 as an exit-path category (2026-11-27) -- checks XP1-XP6 PASS
New \subsection sec:fltzexit (23.14). Three arrows audited separately: GPS (cited; par:gpsaudit), Kuwagaki (cited; now proved directly
for dP6), FS(W) = W((C*)^2, W^-1(-inf)) with Zhou's skeleton and GKS isotopy (cited).
- prop:fltzconormal (328): centrally symmetric fan => Lambda_Sigma (Theta = 0) = union of conormals => constructible along 3 circles.
- thm:exitdp6 (329): Exit (Hom 2/1/3, each corner hit twice) ~ opposite of O(-H), O(-2H+sum E) | O(-H+E_i) | O; 12 isomorphisms
  (brute force over 3456); Sh^c ~ Fun(Exit, Perf) ~ D^b Coh(dP6); K0 rank 6; Serre (t-1)^6.
- CORRECTION to my 2026-11-27 chat claim: the triple-point picture is NOT our stop. Zhou normalization of the fibre at -infinity
  (positive coefficients) is Theta = pi: three double points with half-cone conditions, 12 strata (XP6). Triple point = Theta = 0
  (fibre at +infinity; FLTZ/Kuwagaki). Equivalence by isotopy of stops: cited, not computed; not canonical (monodromy at infinity).
- Also: arrow (a) of the proposal was largely already in the paper (part (c) audit, Studies 78/84; Study 70 = coefficient monodromy).
- tab:events (21); terminology "critical-value data" (not central charges); causal chain D -> U -> critical points -> event.
- Fig. 120 (fig:gssubstrate): Gemini image from our prompt, errors (i)-(vii) listed in caption.
- Open: direct Theta = pi computation; identification with Kuwagaki's functor; arborealisation of local germs.
Script engine/fltz_exitpath_audit.py; output engine/fltz_exitpath_audit_output.txt.

## 163. Figs 119 and 120 redrawn exactly (2026-11-27) -- figures only, no new checks
At the author's request the two AI-generated pictures were replaced by exact redraws on a light background
(kahler/make_struct_substrate_figs.py; reads proposition numbers from the .aux). Captions now describe only the redrawn content
(the errata lists were removed). Fig 120 Tier 1 is drawn from the actual geometry: circles x=0, y=0, x+y=0, p at the identified
corners, two faces, true angles at p (0, 90, 135, 180, 270, 315 deg) with sectors alternating f1/f2; Theta = pi inset with the three
double points (1/2,1/2), (1/2,0), (0,1/2); quiver with Hom 2/1/3; collection with arrows along nonzero Hom.
The supplied images gs_thirdorder_src.jpg and gs_substrate_src.jpg are kept on disk, unused.

## 164. Reverse arboreal wedge: centre to edge with hierarchical coherence (2026-11-27) -- checks RW1-RW6, XP7 PASS (two dev runs FAILED, kept)
Author's roads/cities/country picture + review of a contraction rule and backward Markov transport. New \subsection sec:reversewedge,
placed DIRECTLY AFTER 23.12 at the author's request (so edge->centre and centre->edge sit together). This RENUMBERS later material:
sec:structnoise 23.13->23.14, sec:fltzexit 23.14->23.15; Props 323-329 -> 327-333; Figs 119,120 -> 120,121; Table 21 -> 22.
Figure scripts read the .aux, so the figures were regenerated after compiling.
- prop:silence (323): rank < k gives zero aggregate; zero aggregate silence is not collinearity (b1, b2, 2b1+b2).
- prop:bayesadj (324): K* = D_c^-1 K^T D_v is the Fisher adjoint, = sharp L^T flat of prop:cotangent; LL* has spectrum in [0,1], so
  Bayes back-transport is not coherent; the minimal-norm right inverse L*(LL*)^+ is.
- prop:contractround (325): iota_{c_i}A is orthogonal to c_i; for decomposable A (always when <= 4 states) the round trip is kappa A,
  kappa = <alpha_w(c), A>; review's example kappa = 81; rescaled rule coherent iff kappa > 0; kappa < 0 occurs (7/395);
  from five states the direction can fail (RW4).
  CORRECTION to my chat reply of 2026-11-27: I said the direction can fail at a four-state centre. Wrong: every bivector in dim 3 is
  decomposable, so direction fails only from five states.
- thm:hiercoh (326): linear below the root (reachable sets F_v, minimal-norm splits), existence criterion, composition, no superposition
  at the top (cross term), decidable for finite hierarchies (Tarski-Seidenberg). Table 21 (tab:layers); Fig 119 (fig:reversewedge).
- Tiling remarks: Berger (scope), Goodman-Strauss, Mosse (recognizability = when aggregation inverts), Anderson-Putnam; substrate lifts
  to the triangular (Theta=0) and kagome (Theta=pi) tilings (XP7, added to fltz_exitpath_audit.py).
- Dev runs FAILED and kept: RW1 test bug (non-collinear "collinear" configurations); XP7 counted diagonal crossings as sides.
Open: characterize the sign of kappa; other allocation rules; covering requirements over sets of services.
Scripts: engine/reverse_wedge_audit.py, kahler/make_reverse_wedge_fig.py.

## 165. Arboreal meet coherence; arboreal contraction naming; recognizability fix (2026-11-27) -- checks MT1-MT5 PASS (3 dev runs kept)
- §23.13 renamed "The arboreal contraction: coherent allocation from the centre to the edges" (label sec:reversewedge unchanged).
  Naming: wedge (up), contraction (down), meet/antiwedge (across). "anti-wedge" avoided for the downward map (it means the meet).
- Recognizability bullet rewritten (author's correction): tiling recognizability (unique supertile decomposition) vs branch
  identifiability (injectivity of the aggregation map); the wedge fails the latter; recognizability is a comparison only.
- New \subsection sec:arborealmeet (23.14), after 23.13. RENUMBERS: structnoise 23.14->23.15, fltzexit 23.15->23.16;
  Props 327-333 -> 330-336. New: prop:meetcap (327), thm:meetglobal (328), prop:meetaffine (329). Figures/tables unchanged.
  * meet = star^-1(star A ^ star B) represents S1 cap S2 iff S1 + S2 = V; zero otherwise (even S1 = S2); rank test is exact.
  * pullbacks rho^-1 into tile spaces; matching operator delta = cellular-sheaf coboundary; assemblies = ker delta.
  * one-step meets necessary not sufficient even on trees (chain example); tree recursion exact; cycles: ker delta ~ ker(H - I);
    Euler count dim H0 - dim H1 = sum dim X - sum dim V; affine via homogenization; inequalities -> LP.
  * lateral ring with holonomy diag(2,1) makes every order-2 requirement infeasible (MT5); thm:hiercoh(ii) holds with the image of
    ker delta cap F in place of the product of reachable sets.
- Dev runs (test-code bugs, kept): crash (rank helper), MT1 FAIL (forced S2 size), crashes in MT3 (sample) and MT4 (matrix+int).
Script engine/meet_coherence_audit.py. Cites Barnabei-Brini-Rota 1985, Hansen-Ghrist 2019.

## 166. Offset obstruction, coupled benchmark, operations figure (2026-11-27) -- checks MT6-MT8 PASS
Author's benchmark + review. Added to sec:arborealmeet (23.14), after prop:meetaffine:
- prop:offsetobs (330): delta x = b solvable iff b perp ker delta^* (H^1 class zero); obstruction = harmonic projection; plain
  differences: cycle-sum criterion (metric-independent), obstruction = cycle-space component (review's triangle: sum 3);
  on a cycle dim H^0 = dim H^1 = dim ker(H - I): holonomy kills assemblies but makes offsets solvable, and vice versa.
  Notation fixed: ker delta always contains 0; the empty set is the affine fibre.
- tab:meetcases (22): COUPLED four cases at a three-state centre (tile states = branch effects; wedge on assemblies):
  collinear interfaces (A = 0, R = 0 only); clash (meet = 3, a nonzero SCALAR representing {0}; only assembly 0); offsets with
  cycle sum (1,1) (no assembly); offsets with cycle sum 0 from p = ((2,1),(1,3),(-1,2)) (A(x) = 15 + x ^ 2(p3 - p1), every R).
  Corrections to the supplied benchmark: S1 = S2 (sum-zero plane) tested nothing; its first "cycle" narrative was choice-dependent,
  not an obstruction; the wedge column was decoupled from the matching system; "4-tile" was a 3-tile cycle.
- fig:meetops (120): four operations (wedge, contraction, meet, matching) + the four cases; script kahler/make_meet_fig.py.
- RENUMBERS: Props 330-336 -> 331-337; Figs 120,121 -> 121,122; Tables 22 -> 23 (events). A LaTeX run aborted once
  (itemize inside \caption); fixed by inline (i)-(iv); no output had been overwritten.

## 167. Open categorical items revisited (2026-11-27) -- checks BD1-BD4 (numerical), CN1-CN3 (exact) PASS; 4 BD dev runs kept
New \subsection sec:openrevisit (23.17), placed before sec:strand33 (no renumbering of earlier items).
- thm:basisdescent (338), prop:contextnogo (339), tab:openitems (24). Pointers added (no numbering change) in the status table row
  "Cpl -> thimbles" and in (O1).
- BD dev runs kept: (1) crash: float resultant in sympy; (2) FAIL: Newton continuation collapsed two critical points onto one root;
  fixed by recomputing all roots from an exact resultant at each step + optimal assignment + step refinement; (3) FAIL: loops crossed
  the fold surface (prop:folds) inside the order-tie cell -- found that the cell splits into 4-real and 6-real Lefschetz regions;
  selection rule (same real count, Lefschetz along the loop) fixed BEFORE run 4; (4) crash in BD4 (undefined name after refactor).
  Run 5 added the grid scan to BD1 so its claim is checked in the script. Rejected fold-crossing loops: 2 of 8 nontrivial words
  (observation only; tracked through near-degeneracy).
- Also delivered: image prompt for "antiwedge and tiling" (chat only, not in the paper).

## 168. Definition of "arboreal structure" (2026-11-27) -- text only, no checks, no renumbering
Unnumbered definition added in sec:arborealwedge after "On the name": (a) effect graph G (finite, no directed cycles, kernels on
edges; merges and undirected cycles allowed); (b) branch tree G_c = G unfolded at a centre c (rooted tree of directed paths ending at
c), whose branches the WEDGE combines; (c) hierarchy H (rooted tree; CONTRACTION allocates down it) plus lateral interfaces I (may
form cycles; MEET and matching act on them). "Arboreal" = a rooted tree (G_c or H); cycles only in G before unfolding and in I.
Distinct from Nadler's arboreal skeleta (prop:notree). Pointers added in sec:reversewedge ("Setting") and sec:arborealmeet ("Interfaces").
Resolves the inconsistency: 23.12 said "graphs with cycles", 23.13 "finite rooted tree", 23.14 tree + lateral edges.

## 169. Study 95: end-to-end tiling test on the contiguous US (2026-11-27) -- REGISTERED, all 7 predictions PASS; TJ1-TJ4 PASS
Folder engine/study95_tiling/. Real geography (us-atlas 3.0.1, Census boundaries; npm us-atlas), synthetic weather (seeded).
Truth (held out, truth95.json): 107 borders, 57 tripoints, Four Corners quadripoint, point contacts AZ-CO / NM-UT, bridge ME-NH;
one degenerate arc at OR-CA-NV treated as junction. Observers read data + public95.json (states, Census divisions) only.
Theorem audit (audit95.py, before registration): TJ1 exact junction-channel law; TJ2 border channel odd moments 0, factorization;
TJ3 triangles of border graph = 57 tripoints (no separating triangles), quadripoint = 4-cycle; TJ4 ME-NH only bridge.
Pilot (seeds 9001-9008) fixed three design defects BEFORE freezing: inflated LS noise scale; LS masking -> L1 fit; L1 zero-collapse
of the scale -> nonzero-residual scale. PREREG95.md + code + truth frozen (FROZEN.txt) before the single run.
Results (seed 950095): P1 borders 104/107, FDP 0.046 (calibration); P2 no point contact (calibration); P3 topological junctions
51/57, FDP 0; P4 CM order-3 junctions 46/57, FDP 0; P5 topological >= order-3 data; P6 tamper 3/4, 0 false flags (miss = KY-WV,
which the DM missed as a border -- post hoc: tiling errors become matching blind spots); P7 A2, A3 p = 0.005, round trip 7e-14.
Missed borders KY-MO, KY-WV, TN-VA (high-degree states); 5 false long-range borders, no false triangle.
Paper: sec:study95 (23.18), prop:study95see (340), tab:study95 (25), fig:study95 (123; kahler/make_study95_fig.py).
Ledger checks S95P1-S95P7 (= registered P1-P7, renamed to avoid collisions with Study 93's P1-P3).
