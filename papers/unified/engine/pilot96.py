#!/usr/bin/env python3
"""Study 96 design pilot (seeds 6001-6004; not the registered seed). Calibrates N, kappa and tau so that the country maker's
classification is informative but imperfect (pinning check). Output kept as pilot96_output.txt."""
import sys, json, numpy as np
from core96 import run_rounds
N, kappa, tau = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
CLOSED = 1e-9
for c in (0.0, 0.3, 0.6, 0.9, 1.0):
    acc, sens, spec, clos, persist = [], [], [], [], []
    for seed in range(6001, 6005):
        C, h = run_rounds(seed, c, N, kappa, tau)
        for r, H in enumerate(h):
            truth_open = H["true_vol"] > CLOSED
            acc.append(np.mean(H["cm_open"] == truth_open))
            if truth_open.any(): sens.append(np.mean(H["cm_open"][truth_open]))
            if (~truth_open).any(): spec.append(np.mean(~H["cm_open"][~truth_open]))
        clos.append(np.mean(h[-1]["true_vol"] <= CLOSED))
        to = h[-1]["true_vol"] > CLOSED
        persist.append(np.mean(~h[1]["cm_open"][h[1]["true_vol"] > CLOSED]) if (h[1]["true_vol"] > CLOSED).any() else np.nan)
    print(f"c={c}: accuracy {np.mean(acc):.3f}  sensitivity {np.mean(sens):.3f}  specificity {np.mean(spec) if spec else float('nan'):.3f}  "
          f"closure after round 2 {np.mean(clos):.3f} (perfect-detection forecast {(1-(1-c)**2)**3:.3f})  missed-at-round-1 {np.nanmean(persist):.3f}")
# final-round views and the ideal country (added after the first calibrated pilot, pilot96_output_dev1.txt)
from core96 import line_angle
for c in (0.0, 0.3, 0.6, 0.9, 1.0):
    cm, dm, ang, bv = [], [], [], []
    for seed in range(6001, 6005):
        C, h = run_rounds(seed, c, N, kappa, tau)
        to = h[-1]["true_vol"] > CLOSED
        cm.append(np.mean(h[-1]["cm_open"] != to)); dm.append(np.mean(to))
        ang += [np.degrees(line_angle(C.broadcast[v], C.ideal_line(v))) for v in np.where(~to)[0]]
        bv += [h[0]["true_vol"][v] for v in np.where(to)[0] if v not in C.broadcast]
    print(f"c={c}: final CM error {np.round(cm,3)}  DM error {np.round(dm,3)}  ideal-line angle median {np.median(ang) if ang else float('nan'):.1f} deg "
          f"max {max(ang) if ang else float('nan'):.1f}  blind junction round-0 true volume max {max(bv) if bv else float('nan'):.3f} n {len(bv)}")
