#!/usr/bin/env python3
"""Study 96 registered run (PREREG96.md): seed 960096, one run; verdicts96.log, results96.json.
Three countries per compliance level c: ideal (every junction closed along the best common line of the preferred planes),
emergent (the held-out true planes after two rounds), the country maker's view (its volume calls) and the decision maker's
view (every junction closes; it sees only that its borders work)."""
import json, os, sys, numpy as np
from core96 import run_rounds, line_angle, nvol, plane_normal_w
HERE = os.path.dirname(os.path.abspath(__file__))
SEED, N, RHO, TAU = 960096, 300000, 0.9, 0.10
CS = (0.0, 0.3, 0.6, 0.9, 1.0)
DRY = "--dry" in sys.argv                     # code check on a pilot seed with small N; writes *_dry files only
if DRY:
    SEED, N = 6001, 5000
SUF = "_dry" if DRY else ""
CLOSED = 1e-9
res = {}
for c in CS:
    C, h = run_rounds(SEED, c, N, RHO, TAU)
    rows = []
    for r, H in enumerate(h):
        t_open = H["true_vol"] > CLOSED
        rows.append(dict(round=r, n_open=int(t_open.sum()),
                         sens=float(np.mean(H["cm_open"][t_open])) if t_open.any() else None,
                         spec=float(np.mean(~H["cm_open"][~t_open])) if (~t_open).any() else None,
                         n_closed=int((~t_open).sum())))
    final = h[-1]; t_open = final["true_vol"] > CLOSED
    closed_idx = np.where(~t_open)[0]
    ang = [np.degrees(line_angle(C.broadcast[v], C.ideal_line(v))) for v in closed_idx]
    never = [v for v in range(len(C.J)) if v not in C.broadcast]
    blind = [v for v in np.where(t_open)[0] if v not in C.broadcast]          # open now, never broadcast: the CM missed it every time
    cost = sum(C.cost.values())
    vol0 = float(h[0]["true_vol"].sum()); vol2 = float(final["true_vol"].sum())
    cond = float(np.mean([(1 - (1 - c) ** 2) ** 3 if C.first.get(v) == 1 else c ** 3 if C.first.get(v) == 2 else 0.0
                          for v in range(len(C.J))]))
    res[c] = dict(rounds=rows, closure=float(np.mean(~t_open)), forecast=(1 - (1 - c) ** 2) ** 3, cond_forecast=cond,
                  dm_error=float(np.mean(t_open)), cm_error=float(np.mean(final["cm_open"] != t_open)),
                  n_broadcast=len(C.broadcast), n_never=len(never), n_blind=len(blind),
                  never_true_vol0=[float(h[0]["true_vol"][v]) for v in never],
                  ideal_angle_deg_median=float(np.median(ang)) if ang else None,
                  ideal_angle_deg_max=float(np.max(ang)) if ang else None,
                  fisher_cost=cost, vol_reduction=vol0 - vol2,
                  vol_per_cost=(vol0 - vol2) / cost if cost > 0 else None,
                  true_vol=final["true_vol"].tolist(), cm_vol=final["cm_vol"].tolist(), cm_open=final["cm_open"].tolist(),
                  vol0=h[0]["true_vol"].tolist(), cm_vol0=h[0]["cm_vol"].tolist())
    print(c, {k: v for k, v in res[c].items() if not isinstance(v, list)}, flush=True)
json.dump({str(k): v for k, v in res.items()}, open(os.path.join(HERE, "results96" + SUF + ".json"), "w"), indent=1)

# ---------------- verdicts (PREREG96.md)
R = res; V = []
def verdict(name, ok, msg):
    V.append(("PASS " if ok else "FAIL ") + name + ": " + msg); print(V[-1])
spec = [(x["spec"], x["n_closed"]) for c in CS for x in R[c]["rounds"][1:] if x["spec"] is not None]
pooled_spec = sum(s * n for s, n in spec) / sum(n for _, n in spec)
verdict("P1", pooled_spec >= 0.90, f"(calibration) CM specificity pooled over rounds 1-2 and all c: {pooled_spec:.3f} (>= 0.90)")
s0 = R[0.0]["rounds"][0]["sens"]
verdict("P2", s0 >= 0.75, f"(calibration) CM round-0 sensitivity: {s0:.3f} (>= 0.75)")
nv = R[1.0]["never_true_vol0"]
verdict("P3", all(x <= 2 * TAU for x in nv), f"every never-broadcast junction has round-0 true normalized Fisher volume <= 2 tau = {2*TAU}: "
        f"{len(nv)} junctions, max {max(nv) if nv else float('nan'):.3f}")
verdict("P4", all(R[c]["closure"] < R[c]["forecast"] for c in (0.9, 1.0)),
        "closure after round 2 below the perfect-detection forecast at c = 0.9 and 1: " +
        ", ".join(f"c={c}: {R[c]['closure']:.3f} < {R[c]['forecast']:.3f}" for c in (0.9, 1.0)))
verdict("P5", all(R[c]["cm_error"] < R[c]["dm_error"] for c in (0.0, 0.3, 0.6)),
        "the country maker's view is closer to the emergent country than the decision maker's at c = 0, 0.3, 0.6: " +
        ", ".join(f"c={c}: CM {R[c]['cm_error']:.3f} vs DM {R[c]['dm_error']:.3f}" for c in (0.0, 0.3, 0.6)))
ok6 = all(R[c]["ideal_angle_deg_median"] is not None and R[c]["ideal_angle_deg_median"] <= 5 for c in (0.3, 0.6, 0.9, 1.0))
verdict("P6", ok6, "median Fisher angle between the emergent closure line and the ideal line, over junctions closed after round 2: " +
        ", ".join(f"c={c}: {R[c]['ideal_angle_deg_median']}" for c in (0.3, 0.6, 0.9, 1.0)) + " deg (<= 5)")
open(os.path.join(HERE, "verdicts96" + SUF + ".log"), "w").write("\n".join(V) + "\n")
