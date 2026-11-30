#!/usr/bin/env python3
"""Study 100: transport of a closed loop on the fibre W = s_a outward along the ray to W = s_b (s_b / s_a real > 1), by the horizontal
lift of the Euclidean metric in log coordinates (as in Study 75): with s = s_a e^tau, du/dtau = s conj(grad W) / |grad W|^2, RK4 with
Newton projection onto the fibre and refinement by fibre-projected midpoints. No critical value lies on the ray, so this continues
each thimble beyond the base fibre."""
import numpy as np
def ray_transport(lg, u, sa, sb, gap=0.02, dtau_max=0.01, du_max=0.01, maxpts=600000):
    lam = sb / sa; assert abs(lam.imag) < 1e-12 * abs(lam) and lam.real > 1
    T = np.log(lam.real); tau = 0.0; dtau = 1e-3; steps = nref = 0
    def f(u_, tau_):
        g = lg.grad(u_); s = sa * np.exp(tau_); return s * g.conj() / (abs(g) ** 2).sum(1)[:, None]
    u = lg.project(u, sa, 3)
    while tau < T - 1e-15:
        dtau = min(dtau, T - tau)
        k1 = f(u, tau); k2 = f(u + 0.5 * dtau * k1, tau + 0.5 * dtau); k3 = f(u + 0.5 * dtau * k2, tau + 0.5 * dtau); k4 = f(u + dtau * k3, tau + dtau)
        du = dtau * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if np.abs(du).max() > du_max:
            dtau *= 0.5; continue
        tau += dtau; u = lg.project(u + du, sa * np.exp(tau), 2); steps += 1
        if steps % 5 == 0:
            u, n_ = lg.refine(u, sa * np.exp(tau), gap); nref += n_
        dtau = min(dtau * 1.3, dtau_max)
        if len(u) > maxpts:
            raise RuntimeError("too many points")
    u = lg.project(u, sb, 3)
    for _ in range(6):
        u, n_ = lg.refine(u, sb, gap / 4); nref += n_
        if not n_:
            break
    return dict(u=u, steps=steps, nref=nref, resid=float(np.abs(lg.W(u) - sb).max()))
