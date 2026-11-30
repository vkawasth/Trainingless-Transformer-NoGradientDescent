#!/usr/bin/env python3
"""Study 95 design pilot (seeds 9001-9005, NOT the registered seed): calibrate N, sigma, pi_act, eps, tau, Delta so that the
registered finite-sample outcomes are neither certain nor hopeless (pinning check). Output kept as pilot95_output.txt."""
import sys, json, time, numpy as np
from core95 import generate, dm_pipeline, cm_pipeline, flag_tamper, compare
cfgs = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [dict(N=3000, sigma=1.0, pi_act=0.5, eps=0.3, tau=0.3, K_tamper=6, Delta=1.0)]
ZC = float(sys.argv[2]) if len(sys.argv) > 2 else 2.5
for cfg in cfgs:
    res = []
    for seed in range(9001, 9001 + cfg.pop("reps", 3)):
        t0 = time.time()
        data, hidden = generate(seed, **cfg)
        dm = dm_pipeline(data); cm = cm_pipeline(data, dm); fl = flag_tamper(dm, ZC, data)
        c = compare(dm, cm, hidden, fl)
        res.append((c["edges_dm"]["recall"], c["edges_dm"]["fdp"], c["junctions_cm_data"]["recall"], c["junctions_cm_data"]["fdp"],
                    c["junctions_dm_topological"]["recall"], c["junctions_dm_topological"]["fdp"], c["tamper"]["recall"], c["tamper"]["fdp"],
                    len(c["point_contacts_called_edges"]), len(c["quadripoint_triples_called_by_cm"]), float(np.mean(hidden["activation_rate"])), time.time() - t0))
    r = np.array(res)
    print(json.dumps(cfg), "\n  edge recall/fdp", r[:, 0].round(3), r[:, 1].round(3), "\n  CM junction recall/fdp", r[:, 2].round(3), r[:, 3].round(3),
          "\n  DM topological junction recall/fdp", r[:, 4].round(3), r[:, 5].round(3), "\n  tamper recall/fdp", r[:, 6].round(3), r[:, 7].round(3),
          "\n  point contacts called, quad triples called", r[:, 8], r[:, 9], " mean activation", r[:, 10].round(3), " sec", r[:, 11].round(1))
