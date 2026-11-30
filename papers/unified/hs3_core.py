#!/usr/bin/env python3
"""HS3 part (C): interval certificate on the compact core {|u| <= R_lo} x T^2 for one registered state (positive real coefficients).

Coordinates: z_k = exp(u_k + i th_k). W = sum_m c_m e^{<m,u>} e^{i<m,th>}, G = sum_m <m,u_perp> c_m e^{<m,u>} e^{i<m,th>} (u_perp = (-u2,u1);
G = 0 is the Milnor set, where the fibre of W is tangent to the sphere |u| = const), and
S = Re(conj(W) ZW) = sum_{m,n} <n,u> c_m c_n e^{<m+n,u>} cos<n-m,th>,  Z the radial Liouville field.
Claim certified: S > 0 at every Milnor point with |u| <= R_lo and |W| >= T.
Every box of the domain must be resolved by one of
  (O) the box lies in |u| > R_lo (covered by part (B), hs3_far.py, which holds for all r >= R_lo);
  (W) |W| < T on the box;   (G) G != 0 on the box;   (S) S > 0 on the box;
otherwise it is bisected. The run is complete only if no box remains unresolved at the depth limit.
Enclosures: naive interval evaluation intersected with the mean-value form f(c) + sum_k [sup |d_k f|] [-h_k, h_k]; derivative bounds are
termwise moduli (no cancellation assumed). All enclosure widths are inflated by a relative 1e-10 of the termwise magnitude (far above
double rounding at these sizes). Symmetry: coefficients are real, so (u, th) -> (u, -th) conjugates W and G and fixes S; the th-domain is
[0, 2pi) x [0, pi]."""
import sys, os, json, math, time
import numpy as np
M = np.array([(1, 1), (-1, 0), (0, -1), (-1, -1), (1, 0), (0, 1)], float)
REL = 1e-10
def exp_range(lo, hi, B):
    # exact range of <m,u> over the u-box: B = (N,4) [u1lo,u1hi,u2lo,u2hi]; returns min,max arrays (N,6)
    mn = np.minimum(M[:, 0] * B[:, [0]], M[:, 0] * B[:, [1]]) + np.minimum(M[:, 1] * B[:, [2]], M[:, 1] * B[:, [3]])
    mx = np.maximum(M[:, 0] * B[:, [0]], M[:, 0] * B[:, [1]]) + np.maximum(M[:, 1] * B[:, [2]], M[:, 1] * B[:, [3]])
    return mn, mx
def lin_absmax(v, B):
    # sup over the u-box of |<v,u>| for vectors v (6,2): (N,6)
    c1 = np.maximum(np.abs(v[:, 0] * B[:, [0]]), np.abs(v[:, 0] * B[:, [1]])); c2 = np.maximum(np.abs(v[:, 1] * B[:, [2]]), np.abs(v[:, 1] * B[:, [3]]))
    return c1 + c2
PERP = np.stack([M[:, 1], -M[:, 0]], 1)      # <m, u_perp> = -m1 u2 + m2 u1 = <(m2, -m1), u>
def evaluate(c, B):
    """B: (N,8) boxes [u1lo,u1hi,u2lo,u2hi,t1lo,t1hi,t2lo,t2hi]. Returns dict of arrays."""
    N = len(B); ctr = np.stack([(B[:, 0] + B[:, 1]) / 2, (B[:, 2] + B[:, 3]) / 2, (B[:, 4] + B[:, 5]) / 2, (B[:, 6] + B[:, 7]) / 2], 1)
    h = np.stack([(B[:, 1] - B[:, 0]) / 2, (B[:, 3] - B[:, 2]) / 2, (B[:, 5] - B[:, 4]) / 2, (B[:, 7] - B[:, 6]) / 2], 1)
    uc, tc = ctr[:, :2], ctr[:, 2:]
    pu = uc @ M.T; pt = tc @ M.T                                    # (N,6)
    E = c * np.exp(pu); ph = np.exp(1j * pt); t = E * ph            # terms at the centre
    mn, mx = exp_range(None, None, B); Emax = c * np.exp(mx)        # sup of |term| over the box
    Wc = t.sum(1); perp_c = uc @ PERP.T; Gc = (perp_c * t).sum(1); rad_c = pu.copy()
    ZWc = (rad_c * t).sum(1); Sc = np.real(np.conj(Wc) * ZWc)
    perp_max = lin_absmax(PERP, B); rad_max = lin_absmax(M, B)
    # |W|: mean value bound, d/du_k W = sum m_k t, d/dth_k W = i sum m_k t
    dW = [(np.abs(M[:, k]) * Emax).sum(1) for k in (0, 1)]
    W_up = np.abs(Wc) + (dW[0] * (h[:, 0] + h[:, 2]) + dW[1] * (h[:, 1] + h[:, 3]))
    W_up = np.minimum(W_up, Emax.sum(1)) * (1 + REL) + REL * Emax.sum(1)
    # G: d/du_k G = sum (PERP_k + <m,u_perp> m_k) t ; d/dth_k G = i sum m_k <m,u_perp> t
    dGu = [(np.abs(PERP[:, k] + 0 * M[:, k]) * Emax + perp_max * np.abs(M[:, k]) * Emax).sum(1) for k in (0, 1)]
    dGt = [(np.abs(M[:, k]) * perp_max * Emax).sum(1) for k in (0, 1)]
    G_rad = dGu[0] * h[:, 0] + dGu[1] * h[:, 1] + dGt[0] * h[:, 2] + dGt[1] * h[:, 3]
    G_ok = np.abs(Gc) > G_rad * (1 + REL) + REL * (perp_max * Emax).sum(1)
    # S = sum_{m,n} <n,u> E_m E_n cos<n-m,th>; derivative moduli termwise
    EE = Emax[:, :, None] * Emax[:, None, :]                       # (N,6,6) sup E_m E_n
    rn = rad_max[:, None, :]                                       # sup |<n,u>|
    dS_u = [(EE * (np.abs(M[None, None, :, k]) + rn * np.abs(M[None, :, None, k] + M[None, None, :, k]))).sum((1, 2)) for k in (0, 1)]
    D = M[None, :, :] - M[:, None, :]                              # n - m  (m index 0, n index 1)
    dS_t = [(EE * rn * np.abs(D[None, :, :, k])).sum((1, 2)) for k in (0, 1)]
    S_rad = dS_u[0] * h[:, 0] + dS_u[1] * h[:, 1] + dS_t[0] * h[:, 2] + dS_t[1] * h[:, 3]
    S_lo = Sc - S_rad - REL * (EE * rn).sum((1, 2))
    rmin = np.hypot(np.maximum(0, np.maximum(B[:, 0], -B[:, 1])), np.maximum(0, np.maximum(B[:, 2], -B[:, 3])))
    # splitting weights: which coordinate contributes most to the radius of the failing test
    wts = np.stack([dS_u[0] * h[:, 0] + dGu[0] * h[:, 0] * 0, dS_u[1] * h[:, 1], dS_t[0] * h[:, 2], dS_t[1] * h[:, 3]], 1) / (np.abs(Sc)[:, None] + 1e-300)
    wtg = np.stack([dGu[0] * h[:, 0], dGu[1] * h[:, 1], dGt[0] * h[:, 2], dGt[1] * h[:, 3]], 1) / (np.abs(Gc)[:, None] + 1e-300)
    return dict(W_up=W_up, G_ok=G_ok, S_lo=S_lo, Gc=Gc, G_rad=G_rad, rmin=rmin, wts=wts, wtg=wtg, Sc=Sc, Wc=np.abs(Wc), ctr=ctr)
def certify_state(c, T=960.0, R_lo=24.0, n_u=48, n_t=24, max_depth=40, batch=200000, log=None, hasher=None):
    c = np.asarray(c, float)
    g = np.linspace(-R_lo, R_lo, n_u + 1); tt1 = np.linspace(0, 2 * np.pi, 2 * n_t + 1); tt2 = np.linspace(0, np.pi, n_t + 1)
    boxes = np.array([[g[i], g[i + 1], g[j], g[j + 1], tt1[k], tt1[k + 1], tt2[l], tt2[l + 1]]
                      for i in range(n_u) for j in range(n_u) for k in range(2 * n_t) for l in range(n_t)])
    depth = np.zeros(len(boxes), int); stats = dict(O=0, W=0, G=0, S=0, evaluated=0, max_depth_used=0)
    minS_ratio = np.inf; unresolved = []; t0 = time.time()
    while len(boxes):
        B, d = boxes[:batch], depth[:batch]; boxes, depth = boxes[batch:], depth[batch:]
        r = evaluate(c, B); stats["evaluated"] += len(B)
        out = r["rmin"] > R_lo; wsmall = (~out) & (r["W_up"] < T); gok = (~out) & (~wsmall) & r["G_ok"]
        sok = (~out) & (~wsmall) & (~gok) & (r["S_lo"] > 0)
        stats["O"] += int(out.sum()); stats["W"] += int(wsmall.sum()); stats["G"] += int(gok.sum()); stats["S"] += int(sok.sum())
        if sok.any(): minS_ratio = min(minS_ratio, float((r["S_lo"][sok] / np.abs(r["Sc"][sok])).min()))
        bad = ~(out | wsmall | gok | sok)
        if hasher is not None:
            hasher.update(np.ascontiguousarray(B).tobytes()); hasher.update((out * 1 + wsmall * 2 + gok * 4 + sok * 8).astype(np.uint8).tobytes())
        if not bad.any(): continue
        Bb, db = B[bad], d[bad]; stats["max_depth_used"] = max(stats["max_depth_used"], int(db.max()) + 1)
        stop = db >= max_depth
        if stop.any(): unresolved += Bb[stop].tolist(); Bb, db = Bb[~stop], db[~stop]
        if not len(Bb): continue
        # split: if S is negative at the centre the S-test cannot succeed; split for the G-test, else for the S-test
        w = np.where((r["Sc"][bad][~stop] > 0)[:, None], r["wts"][bad][~stop], r["wtg"][bad][~stop])
        kdim = np.argmax(w, 1); lo = Bb[np.arange(len(Bb)), 2 * kdim]; hi = Bb[np.arange(len(Bb)), 2 * kdim + 1]; mid = (lo + hi) / 2
        L = Bb.copy(); R = Bb.copy(); L[np.arange(len(Bb)), 2 * kdim + 1] = mid; R[np.arange(len(Bb)), 2 * kdim] = mid
        boxes = np.concatenate([np.concatenate([L, R]), boxes]); depth = np.concatenate([np.concatenate([db + 1, db + 1]), depth])
        if log and stats["evaluated"] % (batch * 10) < batch:
            log(f"    ... evaluated {stats['evaluated']}, pending {len(boxes)}, depth {stats['max_depth_used']}, {time.time() - t0:.0f}s")
    stats["unresolved"] = len(unresolved); stats["min_Slo_over_Sc_on_S_boxes"] = minS_ratio; stats["seconds"] = round(time.time() - t0, 1)
    return stats, unresolved[:20]
if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import check_cat51 as c51
    R_lo = float(sys.argv[1]) if len(sys.argv) > 1 else 24.0
    st, un = certify_state(c51.a, R_lo=R_lo, log=print)
    print(json.dumps(st)); print("unresolved sample:", un[:3])
