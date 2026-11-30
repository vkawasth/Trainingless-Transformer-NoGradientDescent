"""Study 91 CALIBRATION (labelled): the same strand machinery on 2x3 paths (Study 85 seed 8501 margins and random walks) -- do real-value
collisions sit on margin-order walls in 2x3?"""
import sys, os; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np, lib91 as Q, gen83 as G, l2_83 as W2
S = Q.Sys(2, 3); tot = 0; on = 0
for d in G.build(8501)[:6]:
    P = d["paths_pop"]; FG = [W2.fg(x) for x in P]; Fw = np.array([f for f, g in FG]); Gw = np.array([g for f, g in FG])
    al, be = Q.params(Fw[0], Gw[0], 20.0); x, res, n = Q.solve(S, al, be, seed=1, target=6)
    if n != 6: print("solve", n); continue
    Wk = Q.Walker(S, Fw, Gw, 20.0).run(x, nsub=40); ev = Q.analyse(Wk)
    col = [e for e in ev if e["kind"] == "collision"]; wd = [Q.tie_distance(Wk, e["t"])[0] for e in col]
    tot += len(col); on += sum(w < 1e-6 for w in wd)
    print(d["params"]["cls"], d["params"]["k"], "collisions", len(col), "on walls", sum(w < 1e-6 for w in wd), "caustics", sum(e["kind"] == "caustic" for e in ev), [f"{w:.1e}" for w in wd])
print("total", tot, "on walls", on)
