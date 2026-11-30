#!/usr/bin/env python3
"""Study 96, POST HOC (requested 2026-11-27, after the registered run): country distances and correction success, read from
results96.json without rerunning anything. Distances count the junctions on which two countries disagree about closure.
Output posthoc96b_output.txt (also used for tab:study96posthoc)."""
import json, numpy as np
R = json.load(open("results96.json")); out = []
for c, r in R.items():
    tv = np.array(r["true_vol"]); cm = np.array(r["cm_open"]); op = tv > 1e-9
    row = dict(c=float(c), open_by_round=[x["n_open"] for x in r["rounds"]], vol0=round(sum(r["vol0"]), 2), vol2=round(float(tv.sum()), 2),
               I_E=int(op.sum()), DM_E=int(op.sum()), CM_E=int((cm != op).sum()), CM_DM=int(cm.sum()), I_DM=0)
    out.append(row); print(row)
json.dump(out, open("posthoc96b_output.txt", "w"), indent=1)
