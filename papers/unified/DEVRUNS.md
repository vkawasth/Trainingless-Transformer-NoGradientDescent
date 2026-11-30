# HS3 development runs (2026-11-28, before registration; kept)
- hs3_far.py 24 30 40 (base state): 7200/7200 arcs, min lb 3.26e-7 / 3.55e-7 / 3.89e-7.
- validate_far.py: first ratio 0.999517829 < 1, traced to lb printed with 3 significant digits (2.35e-03 vs true 0.0023498); fixed to
  full precision: 8088 Milnor points, ratio 1.001122852.
- hs3_far.py box 24 30 40 60: 7200/7200 arcs each, min lb 7.445e-8 .. 1.037e-7.
- low-R_c runs (box 6..20, state 4..16): stopped unfinished, not needed.
- hs3_core.py base state, T = 960: R_lo 6 (0.6 s), 8, 12, 24 (9,913,254 boxes, depth 12, 32 s): 0 unresolved each.
- validate_core.py: 60,000 random boxes, 0 enclosure failures.
