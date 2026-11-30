"""Study 91 CALIBRATION (labelled): one calibration path (seed 9101, path 0) at L = 20: walk, events, wall distances, one caustic loop."""
import sys, os, time, pickle; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np, lib91 as Q
S = Q.Sys(3, 4); t0 = time.time(); Fw, Gw = Q.gen(9101)[int(sys.argv[1]) if len(sys.argv) > 1 else 0]; L = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
x0, r, n, ok = Q.start_solutions(S, Fw[0], Gw[0], L); print("start", n, ok.sum(), r.max(), f"{time.time()-t0:.0f}s", flush=True)
W = Q.Walker(S, Fw, Gw, L).run(x0, nsub=40); print("walk done", sum(W.det), "detours", f"{time.time()-t0:.0f}s", flush=True)
ev = Q.analyse(W); print("events", len(ev), f"{time.time()-t0:.0f}s")
for e in ev:
    d, w = Q.wall_distance(W, e["t"]); print(" ", e["kind"], round(e["t"], 6), e["pair"], "wall distance", f"{d:.1e}", w, {k: (f"{v:.1e}" if isinstance(v, float) else v) for k, v in e.items() if k in ("dv", "dx")})
pickle.dump(dict(T=W.T, V=W.V, det=W.det, ev=ev), open(os.path.join(os.path.dirname(__file__), f"walk_cal_{L:.0f}.pkl"), "wb"))
c = [e for e in ev if e["kind"] == "caustic"]
if c:
    wnd, perm = Q.loop_caustic(W, c[0]["t"], c[0]["pair"]); print("loop around first caustic: winding/pi", wnd / np.pi, "pair images", [perm[p] for p in c[0]["pair"]], "others fixed", all(perm[q] == q for q in range(96) if q not in c[0]["pair"]))
print(f"{time.time()-t0:.0f}s")
