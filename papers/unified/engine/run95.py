#!/usr/bin/env python3
"""Study 95 registered run (seed 950095). Generates the data, runs the decision maker (orders <= 2) and the country maker
(orders <= 3) on the data only, then the comparator against the held-out truth. Writes results95.json and verdicts95.log."""
import json, numpy as np
from core95 import generate, dm_pipeline, cm_pipeline, flag_tamper, hierarchy_stage, compare
SEED = 950095
CFG = dict(N=4000, sigma=1.0, pi_act=0.6, eps=0.2, tau=0.3, K_tamper=4, Delta=2.0)
data, hidden = generate(SEED, **CFG)
np.savez_compressed("data95.npz", X=data["X"], offsets=data["offsets"])
json.dump({"tampered": [list(map(int, e)) for e in hidden["tampered"]], "activation_rate": hidden["activation_rate"].tolist()},
          open("hidden95.json", "w"))
# ---- decision maker and country maker: data only
dm = dm_pipeline(data); cm = cm_pipeline(data, dm); flags = flag_tamper(dm, 3.0, data)
hd_dm = hierarchy_stage(data, 2, n_perm=200, seed=0); hd_cm = hierarchy_stage(data, 3, n_perm=200, seed=0)
# ---- comparator: held-out truth
c = compare(dm, cm, hidden, flags)
truth = json.load(open("truth95.json")); S = truth["states"]; nm = truth["names"]
quad_tri_in_G = [t for t in dm["triangles"] if set(S[i] for i in t) <= set(truth["quadripoints"][0])]
V = []
def v(name, ok, msg):
    V.append(f"{'PASS' if ok else 'FAIL'} {name}: {msg}")
e = c["edges_dm"]; v("P1", e["recall"] >= 0.90 and e["fdp"] <= 0.10, f"(calibration) DM borders: {e['tp']}/{e['true']} recall {e['recall']:.3f}, {e['found']} called, FDP {e['fdp']:.3f}")
v("P2", len(c["point_contacts_called_edges"]) == 0, f"(calibration) point contacts called as borders: {c['point_contacts_called_edges']}")
j = c["junctions_dm_topological"]; v("P3", j["recall"] >= 0.75 and j["fdp"] <= 0.10, f"DM topological junctions: {j['tp']}/{j['true']} recall {j['recall']:.3f}, {j['found']} triangles, FDP {j['fdp']:.3f}")
k = c["junctions_cm_data"]; v("P4", k["recall"] >= 0.60 and k["fdp"] <= 0.10, f"CM data junctions: {k['tp']}/{k['true']} recall {k['recall']:.3f}, {k['found']} called, FDP {k['fdp']:.3f}")
v("P5", j["recall"] >= k["recall"], f"DM topological recall {j['recall']:.3f} vs CM data recall {k['recall']:.3f}")
t = c["tamper"]; bridge_ok = all(tuple(b) not in set(map(tuple, map(sorted, flags))) for b in c["tampered_bridges"])
v("P6", t["recall"] >= 0.50 and t["fdp"] <= 0.50 and bridge_ok, f"tampering: {t['tp']}/{t['true']} recall {t['recall']:.3f}, {t['found']} flagged, FDP {t['fdp']:.3f}; tampered bridges {c['tampered_bridges']} (not flagged: {bridge_ok}); tampered = {[(nm[S[a]], nm[S[b]]) for a, b in hidden['tampered']]}")
rt = hd_dm.get("round_trip_rel_error", float("nan"))
v("P7", hd_dm["pvals"][2] <= 0.05 and hd_cm["pvals"][3] <= 0.05 and rt <= 1e-8, f"A^(2) p = {hd_dm['pvals'][2]:.4f} (DM), A^(3) p = {hd_cm['pvals'][3]:.4f} (CM), kappa = {hd_dm.get('kappa', float('nan')):.4g}, round trip {rt:.2e}")
V.append(f"REPORT quadripoint: CM triples inside Four Corners called {c['quadripoint_triples_called_by_cm']}; triangles of G_DM inside Four Corners {quad_tri_in_G}")
V.append(f"REPORT missed borders: {[(nm[S[a]], nm[S[b]]) for a, b in sorted(set(map(tuple, map(sorted, [(S.index(x), S.index(y)) for x, y in truth['adjacency']]))) - set(map(tuple, map(sorted, dm['edges']))))]}")
V.append(f"REPORT false borders: {[(nm[S[a]], nm[S[b]]) for a, b in sorted(set(map(tuple, map(sorted, dm['edges']))) - set((S.index(x), S.index(y)) for x, y in truth['adjacency']))]}")
open("verdicts95.log", "w").write("\n".join(V) + "\n"); print("\n".join(V))
json.dump({"compare": c, "hier_dm": {k2: (v2 if not isinstance(v2, dict) else {str(a): b for a, b in v2.items()}) for k2, v2 in hd_dm.items()},
           "hier_cm": {k2: (v2 if not isinstance(v2, dict) else {str(a): b for a, b in v2.items()}) for k2, v2 in hd_cm.items()},
           "flags": [list(map(int, f)) for f in flags], "dm_edges": [list(map(int, x)) for x in dm["edges"]],
           "dm_triangles": [list(map(int, x)) for x in dm["triangles"]], "cm_junctions": [list(map(int, x)) for x in cm["junctions"]]},
          open("results95.json", "w"), default=float, indent=1)
