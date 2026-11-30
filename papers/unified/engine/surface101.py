#!/usr/bin/env python3
"""Study 101: whole thimbles as surfaces. Transport of a Morse circle from a critical point to the base fibre and then out along the
ray (the methods of Studies 75 and 100), keeping a label s in [0, 1) on every point (refinement inserts circular midpoint labels) and
storing snapshots; a snapshot is resampled at fixed labels, so consecutive snapshots give a quad mesh of the thimble. The Arg map on
the mesh gives signed and unsigned preimage counts over points of T^2."""
import numpy as np
TWO_PI = 2 * np.pi

def _refine(lg, u, lab, s, gap):
    nxt = np.roll(u, -1, 0); dist = np.abs(nxt - u).max(1); idx = np.nonzero(dist > gap)[0]
    if not len(idx): return u, lab, 0
    mids = lg.project((u[idx] + nxt[idx]) / 2, s)
    l0, l1 = lab[idx], np.roll(lab, -1)[idx]; l1 = np.where(l1 < l0, l1 + 1, l1); lm = ((l0 + l1) / 2) % 1.0
    out_u, out_l = [], []; mid_of = dict(zip(idx.tolist(), zip(mids, lm)))
    for i in range(len(u)):
        out_u.append(u[i]); out_l.append(lab[i])
        if i in mid_of: out_u.append(mid_of[i][0]); out_l.append(mid_of[i][1])
    return np.array(out_u), np.array(out_l), len(idx)

def resample(u, lab, ns):
    """values of the loop at labels k / ns (linear interpolation in label order, circular)"""
    o = np.argsort(lab); l = lab[o]; uu = u[o]
    l_ext = np.concatenate([l - 1, l, l + 1]); u_ext = np.concatenate([uu, uu, uu])
    q = np.arange(ns) / ns
    return np.stack([np.interp(q, l_ext, u_ext[:, j].real) + 1j * np.interp(q, l_ext, u_ext[:, j].imag) for j in range(2)], 1)

def transport_with_snapshots(lg, u0, v, s_end, ns=400, snap_dtau=0.02, gap=0.02, dtau_max=0.02, du_max=0.01):
    """critical point -> s_end on the straight path; returns list of resampled snapshots (ns x 2), first = the Morse circle"""
    u, s, eps = lg.morse_circle(u0, v); lab = np.linspace(0, 1, len(u), endpoint=False)
    D_ = s_end - v; tau = np.log(eps / abs(D_)); steps = 0; snaps = [resample(u, lab, ns)]; next_snap = tau + snap_dtau
    def f(u_, t_): g = lg.grad(u_); return t_ * D_ * g.conj() / (abs(g) ** 2).sum(1)[:, None]
    dtau = 1e-3
    while tau < 0:
        dtau = min(dtau, -tau)
        k1 = f(u, np.exp(tau)); k2 = f(u + 0.5 * dtau * k1, np.exp(tau + 0.5 * dtau)); k3 = f(u + 0.5 * dtau * k2, np.exp(tau + 0.5 * dtau)); k4 = f(u + dtau * k3, np.exp(tau + dtau))
        du = dtau * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if np.abs(du).max() > du_max: dtau *= 0.5; continue
        tau += dtau; u = lg.project(u + du, v + np.exp(tau) * D_, 2); steps += 1
        if steps % 5 == 0: u, lab, _ = _refine(lg, u, lab, v + np.exp(tau) * D_, gap)
        if tau >= next_snap or tau >= 0:
            snaps.append(resample(u, lab, ns)); next_snap = tau + snap_dtau
        dtau = min(dtau * 1.3, dtau_max)
    u = lg.project(u, s_end, 3)
    for _ in range(6):
        u, lab, n_ = _refine(lg, u, lab, s_end, gap / 4)
        if not n_: break
    snaps[-1] = resample(u, lab, ns)
    return snaps, u, lab, float(np.abs(lg.W(u) - s_end).max())

def ray_with_snapshots(lg_of, u, lab, sa, sb, ns=400, snap_dtau=0.02, gap=0.02, dtau_max=0.01, du_max=0.01):
    """continue along the ray from fibre sa to sb (sb / sa real > 1); lg_of(s) gives a LG object (only grad/W/project/refine used)"""
    lg = lg_of(sb); T = np.log((sb / sa).real); tau = 0.0; dtau = 1e-3; steps = 0; snaps = []; next_snap = snap_dtau
    def f(u_, tau_): g = lg.grad(u_); s = sa * np.exp(tau_); return s * g.conj() / (abs(g) ** 2).sum(1)[:, None]
    u = lg.project(u, sa, 3)
    while tau < T - 1e-15:
        dtau = min(dtau, T - tau)
        k1 = f(u, tau); k2 = f(u + 0.5 * dtau * k1, tau + 0.5 * dtau); k3 = f(u + 0.5 * dtau * k2, tau + 0.5 * dtau); k4 = f(u + dtau * k3, tau + dtau)
        du = dtau * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if np.abs(du).max() > du_max: dtau *= 0.5; continue
        tau += dtau; u = lg.project(u + du, sa * np.exp(tau), 2); steps += 1
        if steps % 5 == 0: u, lab, _ = _refine(lg, u, lab, sa * np.exp(tau), gap)
        if tau >= next_snap or tau >= T - 1e-15:
            snaps.append(resample(u, lab, ns)); next_snap = tau + snap_dtau
        dtau = min(dtau * 1.3, dtau_max)
    u = lg.project(u, sb, 3)
    return snaps, u, lab, float(np.abs(lg.W(u) - sb).max())

def mesh_counts(snaps, pts):
    """signed and unsigned counts of triangles of the snapshot mesh whose Arg image (lifted per triangle) contains each point of pts
    (n x 2, in [0, 2 pi)^2), over all lattice translates. Triangles: (i, k), (i+1, k), (i+1, k+1) and (i, k), (i+1, k+1), (i, k+1)."""
    A = np.array([s.imag for s in snaps])                     # (m, ns, 2)
    m, ns, _ = A.shape; kk = np.arange(ns); kn = (kk + 1) % ns
    tris = []
    for i in range(m - 1):
        a, b, c_, d = A[i, kk], A[i + 1, kk], A[i + 1, kn], A[i, kn]
        tris.append(np.stack([a, b, c_], 1)); tris.append(np.stack([a, c_, d], 1))
    T = np.concatenate(tris, 0)                               # (ntri, 3, 2)
    base = T[:, 0:1, :]; T = base + ((T - base + np.pi) % TWO_PI - np.pi)   # lift each triangle near its first vertex
    T = T - TWO_PI * np.floor(T[:, 0:1, :] / TWO_PI)          # first vertex in [0, 2 pi)^2
    det = (T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 1, 1] - T[:, 0, 1]) * (T[:, 2, 0] - T[:, 0, 0])
    keep = np.abs(det) > 1e-18; T, det = T[keep], det[keep]
    sgn = np.sign(det).astype(int); signed = np.zeros(len(pts), int); unsigned = np.zeros(len(pts), int)
    lo, hi = T.min(1), T.max(1)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            P = pts + TWO_PI * np.array([ox, oy])
            for j in range(0, len(T), 20000):
                Tj, lj, hj, dj, sj = T[j:j + 20000], lo[j:j + 20000], hi[j:j + 20000], det[j:j + 20000], sgn[j:j + 20000]
                inb = (P[:, None, 0] >= lj[None, :, 0]) & (P[:, None, 0] <= hj[None, :, 0]) & (P[:, None, 1] >= lj[None, :, 1]) & (P[:, None, 1] <= hj[None, :, 1])
                pi_, ti = np.nonzero(inb)
                if not len(pi_): continue
                p = P[pi_]; t = Tj[ti]
                def cr(a, b, q): return (b[:, 0] - a[:, 0]) * (q[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (q[:, 0] - a[:, 0])
                c1, c2, c3 = cr(t[:, 0], t[:, 1], p), cr(t[:, 1], t[:, 2], p), cr(t[:, 2], t[:, 0], p)
                ss = np.sign(dj[ti]); inside = (c1 * ss > 0) & (c2 * ss > 0) & (c3 * ss > 0)
                np.add.at(signed, pi_[inside], sj[ti[inside]]); np.add.at(unsigned, pi_[inside], 1)
    return signed, unsigned
