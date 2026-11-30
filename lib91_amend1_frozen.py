"""Study 91: critical points of the r x c mirror W = sum_ij a_ij y^{m_ij}, a_ij = exp(-L f_i g_j), on the torus Hom(Z^{rc}/(rows, cols), C*).
Reduction (exact): dW = 0 iff p_ij = a_ij z_ij = u_i + v_j, and the torus condition is prod_j z_ij = 1, prod_i z_ij = 1, i.e.
    prod_j (u_i + v_j) = prod_j a_ij = exp(-L f_i)      (rows, when sum g = 1)
    prod_i (u_i + v_j) = prod_i a_ij = exp(-L g_j)      (columns, when sum f = 1)
with gauge (u + t, v - t) fixed by v_c = 0. Critical value W = sum_ij p_ij = c sum u + r sum v (c = number of columns, r = rows).
Solutions by monodromy (random parameter loops) and parameter homotopy; strands tracked along margin paths with complex detours."""
import numpy as np
RNG = np.random.default_rng

LD = np.clongdouble
def solve_ld(A, b):
    """batched complex Gaussian elimination with partial pivoting in extended precision; A (N, n, n), b (N, n)"""
    A = A.astype(LD).copy(); b = b.astype(LD).copy(); N, n, _ = A.shape; ar = np.arange(N)
    for k in range(n):
        p = k + np.argmax(np.abs(A[:, k:, k]), axis=1)
        A[ar, k], A[ar, p] = A[ar, p].copy(), A[ar, k].copy(); b[ar, k], b[ar, p] = b[ar, p].copy(), b[ar, k].copy()
        f = A[:, k + 1:, k] / A[:, k, k][:, None]
        A[:, k + 1:, :] -= f[:, :, None] * A[:, k, None, :]; b[:, k + 1:] -= f * b[:, k, None]
    x = np.zeros_like(b)
    for k in range(n - 1, -1, -1): x[:, k] = (b[:, k] - (A[:, k, k + 1:] * x[:, k + 1:]).sum(1)) / A[:, k, k]
    return x
class Sys:
    def __init__(s, r, c): s.r, s.c = r, c; s.n = r + c - 1
    def split(s, x): u = x[..., :s.r]; v = np.concatenate([x[..., s.r:], np.zeros(x.shape[:-1] + (1,), x.dtype)], -1); return u, v
    def P(s, x): u, v = s.split(x); return u[..., :, None] + v[..., None, :]          # (..., r, c)
    def F(s, x, al, be):
        P = s.P(x); return np.concatenate([P.prod(-1) - al, P.prod(-2)[..., :s.c - 1] - be[..., :s.c - 1]], -1)
    def J(s, x):
        P = s.P(x); R = P.prod(-1); C = P.prod(-2); N = x.shape[0]; Jm = np.zeros((N, s.n, s.n), x.dtype)
        for i in range(s.r):
            Jm[:, i, i] = (R[:, i, None] / P[:, i, :]).sum(-1)                        # d/du_i
            for j in range(s.c - 1): Jm[:, i, s.r + j] = R[:, i] / P[:, i, j]             # d/dv_j
        for j in range(s.c - 1):
            for i in range(s.r): Jm[:, s.r + j, i] = C[:, j] / P[:, i, j]
            Jm[:, s.r + j, s.r + j] = (C[:, j, None] / P[:, :, j]).sum(-1)
        return Jm
    def value(s, x): u, v = s.split(x); return s.c * u.sum(-1) + s.r * v.sum(-1)
    def rel(s, x, al, be):
        P = s.P(x); return np.concatenate([np.abs(P.prod(-1) / al - 1), np.abs(P.prod(-2)[..., :s.c - 1] / be[..., :s.c - 1] - 1)], -1).max(-1)
    def newton(s, x, al, be, it=8):
        """returns x and the RELATIVE residual max |prod / param - 1|"""
        x = x.astype(LD); al = np.asarray(al).astype(LD); be = np.asarray(be).astype(LD)
        for _ in range(it): x = x - solve_ld(s.J(x), s.F(x, al, be))
        return x, s.rel(x, al, be).astype(float)
    def track(s, x, path, n0=64, tol=1e-9):
        """each solution tracked on its own (adaptive step per path)"""
        out = np.empty_like(x); ok = np.ones(len(x), bool)
        for k in range(len(x)): out[k], ok[k] = s.track1(x[k:k + 1], path, n0, tol)
        return out, ok
    def track1(s, x, path, n0=64, tol=1e-9):
        """continue solutions x along params path(tau) = (al, be), tau in [0, 1]; adaptive steps; returns x(1), ok mask"""
        x = x.copy(); tau = 0.0; h = 1.0 / n0
        while tau < 1 - 1e-15:
            h = min(h, 1 - tau); a1, b1 = path(tau + h); a0, b0 = path(tau)
            x = x.astype(LD); a1, b1, a0, b0 = (np.asarray(q).astype(LD) for q in (a1, b1, a0, b0))
            xp = x + solve_ld(s.J(x), -(s.F(x, a1, b1) - s.F(x, a0, b0)))   # predictor (extended precision)
            xn, res = s.newton(xp, a1, b1, it=6)
            step = np.abs(xn - x).max(-1) / (1 + np.abs(x).max(-1)); corr = np.abs(xn - xp).max(-1) / (1 + np.abs(x).max(-1))
            if np.all(np.isfinite(res)) and res.max() < 1e-6 and step.max() < 0.02 and corr.max() < 1e-3:
                x = xn; tau += h; h *= 1.5
            else:
                h /= 2
                if h < 1e-12: return x[0], False
        return x[0], True
def params(f, g, L): return np.exp(-L * np.asarray(f, complex)), np.exp(-L * np.asarray(g, complex))
def solve(S, al, be, seed=0, target=None, max_loops=60):
    """all solutions at (al, be) by monodromy from a random start, then a straight parameter homotopy (gamma trick) to (al, be)"""
    rng = RNG(seed); x0 = rng.normal(size=S.n) + 1j * rng.normal(size=S.n); P0 = S.P(x0[None])[0]
    a0 = P0.prod(-1); b0 = P0.prod(-2); sols = x0[None].copy(); stale = 0
    def rnd():
        a = a0 * np.exp(2.0 * (rng.normal(size=S.r) + 1j * rng.normal(size=S.r))); b = b0 * np.exp(2.0 * (rng.normal(size=S.c) + 1j * rng.normal(size=S.c)))
        b[-1] = a.prod() / b[:-1].prod(); return a, b
    for loop in range(max_loops):
        A, B = rnd(), rnd(); seg = lambda p, q: (lambda t: (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        y, ok = S.track(sols, seg((a0, b0), A)); y, ok2 = S.track(y, seg(A, B)); y, ok3 = S.track(y, seg(B, (a0, b0)))
        y, res = S.newton(y, a0, b0); new = 0
        for z in y[(res < 1e-8) & ok & ok2 & ok3]:
            if np.abs(sols - z).max(-1).min() > 1e-6: sols = np.vstack([sols, z]); new += 1
        stale = 0 if new else stale + 1
        if (target and len(sols) >= target) or stale >= 40: break
    gam = np.exp(1j * rng.uniform(0, 2 * np.pi))
    path = lambda t: tuple(np.exp(np.log(p0) + (t + gam * t * (1 - t)) * (np.log(p1) - np.log(p0))) for p0, p1 in ((a0, al), (b0, be)))   # log-linear
    y, ok = S.track(sols, path, n0=256); y, res = S.newton(y, al, be)
    keep = []
    for k in np.where(ok & (res < 1e-8))[0]:                                # distinct converged endpoints
        if all(np.abs(y[k] - y[q]).max() > 1e-6 for q in keep): keep.append(k)
    sols = y[keep]; stale = 0; loops = 0
    while target and len(sols) < target and stale < 60 and len(sols):     # completion by monodromy based at the target
        loops += 1
        A = tuple(p * np.exp(1.0 * (rng.normal(size=p.shape) + 1j * rng.normal(size=p.shape))) for p in (al, be))
        B = tuple(p * np.exp(1.0 * (rng.normal(size=p.shape) + 1j * rng.normal(size=p.shape))) for p in (al, be))
        lg = lambda p, q: (lambda t: tuple(np.exp(np.log(a) + t * (np.log(b) - np.log(a))) for a, b in zip(p, q)))
        z, o1 = S.track(sols, lg((al, be), A)); z, o2 = S.track(z, lg(A, B)); z, o3 = S.track(z, lg(B, (al, be))); z, r = S.newton(z, al, be); new = 0
        for w in z[o1 & o2 & o3 & (r < 1e-8)]:
            if np.abs(sols - w).max(-1).min() > 1e-6: sols = np.vstack([sols, w]); new += 1
        stale = 0 if new else stale + 1
    y, res = S.newton(sols, al, be)
    return y, res, len(sols)

# ---------------------------------------------------------------- margins, walls, strands
def walls_on(fa, ga, fb, gb):
    """roots in [0, 1) of sum_I f - sum_J g along the straight segment (fa, ga) -> (fb, gb), I, J nonempty proper, up to complement"""
    import itertools
    r, c = len(fa), len(ga); out = []
    for nI in range(1, r):
        for I in itertools.combinations(range(r), nI):
            for nJ in range(1, c):
                for J in itertools.combinations(range(c), nJ):
                    if 0 not in I: continue                                          # (I, J) ~ (I^c, J^c): keep the one containing row 0
                    w0 = fa[list(I)].sum() - ga[list(J)].sum(); w1 = fb[list(I)].sum() - gb[list(J)].sum()
                    if w0 != w1:
                        t = w0 / (w0 - w1)
                        if 0 <= t < 1: out.append((t, I, J))
    return out
class Walker:
    """strands of the critical values along a weekly margin path (f_k, g_k), k = 0..K, at scale L, from solutions x0 at week 0"""
    def __init__(s, S, Fw, Gw, L): s.S, s.Fw, s.Gw, s.L = S, np.asarray(Fw, float), np.asarray(Gw, float), L
    def fg(s, t):
        k = min(int(np.floor(t.real)), len(s.Fw) - 2); lam = t - k
        return s.Fw[k] + lam * (s.Fw[k + 1] - s.Fw[k]), s.Gw[k] + lam * (s.Gw[k + 1] - s.Gw[k])
    def prm(s, t): f, g = s.fg(t); return params(f, g, s.L)
    def seg(s, t0, t1, detour=0.0):
        """parameter path t0 -> t1; detour > 0: upper semicircle in complex t"""
        if detour == 0: return lambda tau: s.prm(t0 + tau * (t1 - t0))
        m, R = (t0 + t1) / 2, (t1 - t0) / 2
        return lambda tau: s.prm(m - R * np.exp(1j * np.pi * tau))
    def step(s, x, t0, t1, sep=1e-4, depth=0):
        """continue x from real t0 to real t1; straight if every path converges and stays separated, else upper semicircle"""
        y, ok = s.S.track(x, s.seg(t0, t1))
        d = np.abs(y[:, None] - y[None]).max(-1) + 9 * np.eye(len(y))
        if ok.all() and d.min() > sep: return y, False
        y, ok = s.S.track(x, s.seg(t0, t1, detour=1.0))
        d = np.abs(y[:, None] - y[None]).max(-1) + 9 * np.eye(len(y))
        if ok.all() and d.min() > sep: return y, True
        if depth >= 10: raise RuntimeError(f"tracking failed on the detour {t0}->{t1}")
        tm = t0 + 0.4142 * (t1 - t0); y, d1 = s.step(x, t0, tm, sep, depth + 1); y, d2 = s.step(y, tm, t1, sep, depth + 1); return y, d1 or d2
    def run(s, x0, nsub=40):
        T = [0.0]; X = [x0]; det = []; x = x0
        for k in range(len(s.Fw) - 1):
            for q in range(1, nsub + 1):
                t1 = k + q / nsub; x, dt = s.step(x, T[-1], t1); T.append(t1); X.append(x); det.append(dt)
        s.T, s.X, s.det = np.array(T), np.array(X), det
        s.V = s.S.value(s.X); return s
def gen(seed, npaths=4, K=13):
    """synthetic weekly margins for the 3x4 cloud-seeding design: rows (AgI-seeded, salt-seeded, unseeded storms), columns
    (no rain, below, normal, above); smooth random walks of log-proportions (frozen generator)"""
    rng = RNG(seed); out = []
    for p in range(npaths):
        lf = np.log([0.3, 0.3, 0.4]) + 0.25 * rng.normal(size=3); lg = np.log([0.2, 0.25, 0.3, 0.25]) + 0.25 * rng.normal(size=4); Fw, Gw = [], []
        for k in range(K + 1):
            Fw.append(np.exp(lf) / np.exp(lf).sum()); Gw.append(np.exp(lg) / np.exp(lg).sum())
            lf = lf + 0.15 * rng.normal(size=3); lg = lg + 0.15 * rng.normal(size=4)
        out.append((np.array(Fw), np.array(Gw)))
    return out
def isreal(v): return np.abs(v.imag) < 1e-8 * (1 + np.abs(v))
def analyse(W, nbis=40):
    """events along a walked path: collisions (two real values cross), caustics (a real pair becomes non-real or back); located by bisection"""
    S = W.S; ev = []
    for k in range(len(W.T) - 1):
        t0, t1 = W.T[k], W.T[k + 1]; v0, v1 = W.V[k], W.V[k + 1]; r0, r1 = isreal(v0), isreal(v1)
        if r0.sum() != r1.sum():                                                    # caustic in this substep
            pair = list(np.where(r0 != r1)[0])
            if len(pair) != 2: ev.append(dict(kind="caustic?", t=t0, pair=pair)); continue
            xa = W.X[k][pair]; real0 = True if r0[pair].all() else False; lo, hi = t0, t1
            for _ in range(nbis):
                tm = (lo + hi) / 2; y, ok = S.track(xa, W.seg(t0, tm, detour=1.0 if tm > t0 else 0.0))
                if isreal(S.value(y)).all() == real0: lo = tm
                else: hi = tm
            ev.append(dict(kind="caustic", t=(lo + hi) / 2, pair=pair, real_before=real0))
        both = r0 & r1
        idx = np.where(both)[0]
        for a in idx:
            for b in idx:
                if a < b and np.sign(v0[a].real - v0[b].real) != np.sign(v1[a].real - v1[b].real):
                    xa = W.X[k][[a, b]]; lo, hi = t0, t1; s0 = np.sign(v0[a].real - v0[b].real)
                    for _ in range(nbis):
                        tm = (lo + hi) / 2; y, ok = S.track(xa, W.seg(t0, tm)); vv = S.value(y)
                        if np.sign(vv[0].real - vv[1].real) == s0: lo = tm
                        else: hi = tm
                    y, ok = S.track(xa, W.seg(t0, (lo + hi) / 2)); vv = S.value(y)
                    ev.append(dict(kind="collision", t=(lo + hi) / 2, pair=[int(a), int(b)], dv=float(abs(vv[0] - vv[1])), dx=float(np.abs(y[0] - y[1]).max())))
    return ev
def wall_distance(W, t):
    k = min(int(np.floor(t)), len(W.Fw) - 2); ws = walls_on(W.Fw[k], W.Gw[k], W.Fw[k + 1], W.Gw[k + 1])
    if not ws: return 9.0, None
    d, I, J = min((abs(k + w[0] - t), w[1], w[2]) for w in ws); return d, (I, J)
def stokes(W, s0):
    """Stokes events from the stored samples: v_j crosses the segment [s0, v_i] between consecutive samples (side change with v_j between)"""
    out = []
    for k in range(len(W.T) - 1):
        a, b = W.V[k], W.V[k + 1]
        for i in range(len(a)):
            for j in range(len(a)):
                if i == j: continue
                def sd(v): return np.sign(((v[i] - s0) * np.conj(v[j] - s0)).imag)
                if sd(a) != sd(b):
                    pr = lambda v: (np.conj(v[i] - s0) * (v[j] - s0)).real / abs(v[i] - s0) ** 2
                    if 0 < pr(a) < 1 and 0 < pr(b) < 1: out.append((float(W.T[k]), i, j))
    return out
def loop_caustic(W, t, pair, rho=1e-3, n=400):
    """track all strands around the circle |t' - t| = rho from t - rho; winding of v_a - v_b and the permutation"""
    S = W.S; k = int(np.searchsorted(W.T, t - rho) - 1); x, ok = S.track(W.X[k], W.seg(W.T[k], t - rho, detour=1.0))
    pts = [t - rho * np.exp(-2j * np.pi * q / n) for q in range(n + 1)]                     # counter-clockwise? start at t - rho
    xs = [x]; wind = 0.0; dv0 = S.value(x)[pair[0]] - S.value(x)[pair[1]]
    for q in range(n):
        y, ok = S.track(xs[-1], (lambda a, b: (lambda tau: W.prm(a + tau * (b - a))))(pts[q], pts[q + 1]))
        if not ok.all(): raise RuntimeError("loop tracking failed")
        dv = S.value(y)[pair[0]] - S.value(y)[pair[1]]; wind += np.angle(dv / dv0); dv0 = dv; xs.append(y)
    end, start = xs[-1], xs[0]; perm = [int(np.argmin(np.abs(start - e).max(-1))) for e in end]
    return wind, perm
def base_point():
    rng = RNG(9101); F = [(rng.dirichlet([6] * 3), rng.dirichlet([6] * 4)) for _ in range(2)]; return F[1]     # calibration point 2
def start_solutions(S, Fw0, Gw0, L, seed=1):
    f0, g0 = base_point(); al, be = params(f0, g0, L); x, res, n = solve(S, al, be, seed=seed, target=96, max_loops=600)
    path = lambda t: params(f0 + (t + 0.2j * t * (1 - t)) * (Fw0 - f0), g0 + (t + 0.2j * t * (1 - t)) * (Gw0 - g0), L)
    for imag in (0.2, -0.17, 0.31, -0.29):
        path = lambda t: params(f0 + (t + imag * 1j * t * (1 - t)) * (Fw0 - f0), g0 + (t + imag * 1j * t * (1 - t)) * (Gw0 - g0), L)
        y, ok = S.track(x, path, n0=400); y, r = S.newton(y, *params(Fw0, Gw0, L))
        d = np.abs(y[:, None] - y[None]).max(-1) + 9 * np.eye(len(y))
        if ok.all() and d.min() > 1e-6 and len(y) == 96: break
    return y, r, n, ok
def ties_on(fa, ga, fb, gb):
    """margin-order walls (Study 83 L2 definition): roots in [0, 1) of f_i - f_k or g_j - g_l along the segment"""
    out = []
    for nm, a, b in (("f", fa, fb), ("g", ga, gb)):
        for i in range(len(a)):
            for k in range(i + 1, len(a)):
                w0, w1 = a[i] - a[k], b[i] - b[k]
                if w0 != w1:
                    t = w0 / (w0 - w1)
                    if 0 <= t < 1: out.append((t, nm, (i, k)))
    return out
def tie_distance(W, t):
    k = min(int(np.floor(t)), len(W.Fw) - 2); ws = ties_on(W.Fw[k], W.Gw[k], W.Fw[k + 1], W.Gw[k + 1])
    if not ws: return 9.0, None
    d, nm, p = min((abs(k + w[0] - t), w[1], w[2]) for w in ws); return d, (nm, p)
