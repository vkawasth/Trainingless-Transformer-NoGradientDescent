#!/usr/bin/env python3
"""Study 99: vanishing cycles of a Laurent polynomial W(y) = sum_k a_k y^{v_k} on (C*)^2, transported from each critical value v to a
base point s0 along the straight path, by the horizontal lift of the Euclidean metric in log coordinates u = log y (the method of
Study 75, cat75_transport.py, re-implemented for a general W): du/dt = (s0 - v) conj(grad W) / |grad W|^2, RK4 in tau = log t with
Newton projection onto the fibre and refinement by fibre-projected midpoints. Produces closed loops u (n x 2, complex) in W = s0."""
import numpy as np

class LG:
    def __init__(self, a, V, s0):
        self.A = np.asarray(a, complex); self.VV = np.array(V, float); self.s0 = complex(s0)
    def terms(self, u): return self.A[None, :] * np.exp(u @ self.VV.T)
    def W(self, u): return self.terms(u).sum(1)
    def grad(self, u): return self.terms(u) @ self.VV
    def hess(self, u0):
        t = self.A * np.exp(self.VV @ u0); return np.einsum("k,ki,kj->ij", t, self.VV, self.VV)
    def project(self, u, s, it=3):
        for _ in range(it):
            g = self.grad(u); r = (np.broadcast_to(s, (len(u),)) - self.W(u)); u = u + (r / (abs(g) ** 2).sum(1))[:, None] * g.conj()
        return u
    def morse_circle(self, u0, v, eps_rel=1e-5, n=64):
        d = (self.s0 - v) / abs(self.s0 - v); eps = eps_rel * abs(self.s0 - v)
        H = self.hess(u0); h11, h12, h22 = H[0, 0], H[0, 1], H[1, 1]; det = h11 * h22 - h12 ** 2
        th = np.linspace(0, 2 * np.pi, n, endpoint=False); r = np.sqrt(2 * eps * d)
        w1, w2 = r * np.cos(th), r * np.sin(th); du2 = w2 / np.sqrt(det / h11); du1 = w1 / np.sqrt(h11) - (h12 / h11) * du2
        u = u0[None, :] + np.stack([du1, du2], 1); s = v + eps * d
        return self.project(u, s, 6), s, eps
    def refine(self, u, s, gap):
        nxt = np.roll(u, -1, 0); dist = np.abs(nxt - u).max(1); idx = np.nonzero(dist > gap)[0]
        if not len(idx): return u, 0
        mids = self.project((u[idx] + nxt[idx]) / 2, s); out = []; ins = set(idx.tolist()); mid_of = dict(zip(idx.tolist(), mids))
        for i in range(len(u)):
            out.append(u[i])
            if i in ins: out.append(mid_of[i])
        return np.array(out), len(idx)
    def transport(self, u0, v, gap=0.02, dtau_max=0.02, du_max=0.01, maxpts=400000):
        u, s, eps = self.morse_circle(u0, v); D_ = self.s0 - v; tau = np.log(eps / abs(D_)); steps = nref = 0
        def f(u_, t_): g = self.grad(u_); return t_ * D_ * g.conj() / (abs(g) ** 2).sum(1)[:, None]
        dtau = 1e-3
        while tau < 0:
            dtau = min(dtau, -tau)
            t0 = np.exp(tau); k1 = f(u, t0); k2 = f(u + 0.5 * dtau * k1, np.exp(tau + 0.5 * dtau)); k3 = f(u + 0.5 * dtau * k2, np.exp(tau + 0.5 * dtau))
            k4 = f(u + dtau * k3, np.exp(tau + dtau)); du = dtau * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            if np.abs(du).max() > du_max: dtau *= 0.5; continue
            tau += dtau; u = self.project(u + du, v + np.exp(tau) * D_, 2); steps += 1
            if steps % 5 == 0:
                u, n_ = self.refine(u, v + np.exp(tau) * D_, gap); nref += n_
            dtau = min(dtau * 1.3, dtau_max)
            if len(u) > maxpts: raise RuntimeError("too many points")
        u = self.project(u, self.s0, 3)
        for _ in range(6):
            u, n_ = self.refine(u, self.s0, gap / 4); nref += n_
            if not n_: break
        return dict(u=u, steps=steps, nref=nref, resid=float(np.abs(self.W(u) - self.s0).max()))
