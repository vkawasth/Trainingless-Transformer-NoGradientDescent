"""Manipulation audit for the 2x3 (dP6) mirror -- theorem audit before any Study 93 registration (2026-11-26). Synthetic only.
Author: Vinay K Awasthi, Johns Hopkins University. Check prefix MA (grep 2026-11-26: unused).
MA1 (exact)  The critical geometry of W = sum_k a_k x^{v_k}, a_{ij} = exp(-L f_i g_j), depends on the evidence only through
             u = (log z_r, log z_c1, log z_c2) = L (f2-f1, g2-g1, g3-g2): the three contrasts are a complete set of invariants of
             the torus-and-scale action, and a gauge map between any two coefficient vectors with equal u is exhibited.
MA2 (exact + check)  Fold locus. In the gauge a01 = a02 = a10 = 1 (p = a00, q = a11, r = a12) both eliminants have discriminant
             c (p-r)^2 (p-qr)^4 D16 (up to the linear factor). Run 1 of this script asserted that p - qr is absent from disc_y and
             FAILED (kept: manip_audit_output_run1_FAILED.txt). Restated: on p = qr (u_r = 0) the six critical points are distinct
             and nondegenerate (checked at 40 random points, 40 digits); pairs only share an x- or a y-coordinate (row-swap symmetry).
             So collisions lie on D16 = 0, which is a single irreducible factor of degree 16 common to both projections.
MA3 (computed) On a grid of the ball |u| <= 12 (step 0.2, offset by half a step so that no grid point lies on a symmetry plane;
             run 2 used the whole cube and FAILED MA4 at its corners, |u| ~ 17, where float64 roots break down: kept as
             manip_audit_output_run2_FAILED.txt; points whose six roots do not pass a relative residual of 1e-8 are flagged, not counted;
             200 random ball points are re-solved at 40 digits and must agree) the number of real critical points is 4 or 6, and between neighbouring
             grid points it changes only where D16 changes sign; conversely every sign change of D16 changes it.
MA4 (computed) The positive orthant holds exactly one critical point at every grid point (Galkin's lemma), so the selector branch
             never takes part in a fold; at 6 real points one mixed orthant holds 3.
Usage: python3 manip_audit.py  (writes manip_audit_output.txt)"""
import os, numpy as np, sympy as sp
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = open(os.path.join(HERE, "manip_audit_output.txt"), "w")
def say(*a):
    s = " ".join(str(v) for v in a); print(s, flush=True); OUT.write(s + "\n")
x, y = sp.symbols("x y"); A = sp.symbols("a00 a01 a02 a10 a11 a12", positive=True)
V = [(1, 1), (-1, 0), (0, -1), (-1, -1), (1, 0), (0, 1)]          # cells (0,0),(0,1),(0,2),(1,0),(1,1),(1,2)
CON = sp.Matrix([[1, 1, 1, -1, -1, -1], [1, -1, 0, 1, -1, 0], [0, 1, -1, 0, 1, -1]])
# ---------------- MA1
M = sp.Matrix([[1] * 6, [v[0] for v in V], [v[1] for v in V]])
ok = M.rank() == 3 and (CON * M.T) == sp.zeros(3, 3) and CON.rank() == 3
L, f1, g1, g2 = sp.symbols("L f1 g1 g2", positive=True); f = [f1, 1 - f1]; g = [g1, g2, 1 - g1 - g2]
ell = sp.Matrix([-L * f[i] * g[j] for i in range(2) for j in range(3)]); u = (CON * ell).applyfunc(sp.simplify)
target = sp.Matrix([L * (f[1] - f[0]), L * (g[1] - g[0]), L * (g[2] - g[1])])
ok = ok and all(sp.simplify(u[i] - target[i]) == 0 for i in range(3))
# explicit gauge: a' with the same contrasts as a  =>  a'_k = lam * s^{p_k} t^{q_k} a_k
ap = sp.symbols("b00 b01 b02 b10 b11 b12", positive=True)
lam, s, t = sp.symbols("lam s t", positive=True)
sol = sp.solve([sp.log(ap[k]) - sp.log(A[k]) - sp.log(lam) - V[k][0] * sp.log(s) - V[k][1] * sp.log(t) for k in (1, 2, 3)],
               [lam, s, t], dict=True)[0]
resid = [sp.simplify(sp.expand_log(sp.log(ap[k]) - sp.log(A[k]) - (sp.log(sol[lam]) + V[k][0] * sp.log(sol[s]) + V[k][1] * sp.log(sol[t])), force=True)) for k in (0, 4, 5)]
la, lb = sp.Matrix([sp.log(c) for c in A]), sp.Matrix([sp.log(c) for c in ap])
diff = (CON * (lb - la)).applyfunc(lambda e: sp.expand_log(e, force=True))
# residuals of cells 0,4,5 are linear combinations of the contrast differences: show they vanish when the contrasts agree
D1, D2, D3 = sp.symbols("D1 D2 D3")
red = []
for r_ in resid:
    r_ = sp.expand(sp.expand_log(r_, force=True)); cs = sp.linsolve([sp.Eq(sum(cc * diff[i] for i, cc in enumerate(sp.symbols("c0:3"))), r_)], sp.symbols("c0:3"))
    red.append(cs != sp.EmptySet)
ok = ok and all(red)
say("MA1 rank[1;V]=3, contrasts annihilate it and are independent; u(margins) =", list(target), "; gauge residuals are contrast combinations:", red)
say(("PASS" if ok else "FAIL"), "MA1: the mirror's critical geometry depends on the evidence only through u = L(f2-f1, g2-g1, g3-g2)")
# ---------------- MA2
W = sum(c * x ** a_ * y ** b_ for c, (a_, b_) in zip(A, V))
E1 = sp.expand(x * sp.diff(W, x) * x * y); E2 = sp.expand(y * sp.diff(W, y) * x * y)
p, q, r = sp.symbols("p q r", positive=True); G = {A[0]: p, A[1]: 1, A[2]: 1, A[3]: 1, A[4]: q, A[5]: r}
def eliminant(var, other):
    R = sp.Poly(sp.factor(sp.resultant(E1, E2, other)).subs(G), var)
    m = min(mm[0] for mm in R.monoms()); return sp.Poly(sp.cancel(R.as_expr() / var ** m), var)
Px, Py = eliminant(x, y), eliminant(y, x)
Fx = sp.factor_list(sp.discriminant(Px, x)); Fy = sp.factor_list(sp.discriminant(Py, y))
fx = {sp.Poly(fa, p, q, r).monic().as_expr(): e for fa, e in Fx[1]}; fy = {sp.Poly(fa, p, q, r).monic().as_expr(): e for fa, e in Fy[1]}
common = [fa for fa in fx if fa in fy]
say("MA2 disc_x factors (degree, multiplicity):", [(sp.Poly(fa, p, q, r).total_degree(), e) for fa, e in fx.items()],
    " disc_y factors:", [(sp.Poly(fa, p, q, r).total_degree(), e) for fa, e in fy.items()], " common:", [sp.Poly(fa, p, q, r).total_degree() for fa in common])
D16 = [fa for fa in common if sp.Poly(fa, p, q, r).total_degree() == 16]
import mpmath as mp
mp.mp.dps = 40
cfx = sp.lambdify(A, sp.Poly(sp.cancel(sp.factor(sp.resultant(E1, E2, y)) / (-x)), x).all_coeffs(), "mpmath")
PIm = np.array(CON.T * (CON * CON.T).inv(), dtype=float)
def points_mp(uu):
    a = [mp.e ** mp.mpf(v) for v in PIm @ uu]; out = []
    for X in mp.polyroots(cfx(*a), maxsteps=300, extraprec=300):
        c2, c1, c0 = a[0] * X ** 2, a[4] * X ** 2 - a[1], -a[3]; d = mp.sqrt(c1 ** 2 - 4 * c2 * c0)
        for Y in ((-c1 + d) / (2 * c2), (-c1 - d) / (2 * c2)):
            e2 = abs(a[0] * X**2 * Y**2 - a[2] * X - a[3] + a[5] * X * Y**2) / (abs(a[0] * X**2 * Y**2) + abs(a[2] * X) + abs(a[3]) + abs(a[5] * X * Y**2))
            if e2 < mp.mpf(10) ** -15 and all(abs(X - X2) + abs(Y - Y2) > mp.mpf(10) ** -12 for X2, Y2 in out): out.append((X, Y))
    hs = []
    for X, Y in out:
        tt = [(c * X ** a_ * Y ** b_, a_, b_) for c, (a_, b_) in zip(a, V)]
        hxx = sum(T * a_ * a_ for T, a_, b_ in tt); hxy = sum(T * a_ * b_ for T, a_, b_ in tt); hyy = sum(T * b_ * b_ for T, a_, b_ in tt)
        hs.append(abs(hxx * hyy - hxy ** 2) / max(abs(T) for T, _, _ in tt) ** 2)
    return out, hs
rng = np.random.default_rng(20261126); rows = []
for _ in range(40):
    uu = np.array([0.0, *rng.uniform(-10, 10, 2)]); P_, hs = points_mp(uu)
    dmin = min(abs(P_[i][0] - P_[j][0]) + abs(P_[i][1] - P_[j][1]) for i in range(len(P_)) for j in range(i + 1, len(P_)))
    rows.append((len(P_), float(dmin), float(min(hs))))
say("MA2 on u_r = 0 (40 random points): distinct points", sorted(set(r_[0] for r_ in rows)), " min distance", round(min(r_[1] for r_ in rows), 4),
    " min relative |Hessian|", f"{min(r_[2] for r_ in rows):.3g}")
lin = [fa for fa in common if sp.Poly(fa, p, q, r).total_degree() == 2]
ok2 = (len(D16) == 1 and sorted(sp.Poly(fa, p, q, r).total_degree() for fa in common) == [2, 16] and
       all(r_[0] == 6 and r_[1] > 1e-3 and r_[2] > 1e-6 for r_ in rows))
say(("PASS" if ok2 else "FAIL"), "MA2: critical points collide only on the degree-16 factor D16 = 0; u_r = 0 (p = qr) is a coordinate coincidence, not a fold")
D16 = D16[0]
# u -> (p,q,r): z_r = p/(qr), z_c1 = p/q, z_c2 = q/r  =>  p = z_c1^2 z_c2 / z_r, q = p / z_c1, r = q / z_c2
D16f = sp.lambdify((p, q, r), D16, "numpy")
def D16u(U):
    zr, z1, z2 = np.exp(U[..., 0]), np.exp(U[..., 1]), np.exp(U[..., 2]); P_ = z1 ** 2 * z2 / zr; Q_ = P_ / z1; R_ = Q_ / z2
    return D16f(P_, Q_, R_)
# ---------------- MA3, MA4: grid
coefx = sp.lambdify(A, sp.Poly(sp.cancel(sp.factor(sp.resultant(E1, E2, y)) / (-x)), x).all_coeffs(), "numpy")
PI = np.array(CON.T * (CON * CON.T).inv(), dtype=float)
def crit(U):
    a = np.exp(U @ PI.T); cs = np.array([np.broadcast_to(c, (len(U),)) for c in coefx(*a.T)]).T; cs = cs / cs[:, :1]
    Mc = np.zeros((len(U), 6, 6)); Mc[:, 0, :] = -cs[:, 1:]; Mc[:, 1:, :-1] += np.eye(5)
    X = np.linalg.eigvals(Mc); a00, a01, a02, a10, a11, a12 = [a[:, k:k + 1] for k in range(6)]
    c2, c1, c0 = a00 * X ** 2, a11 * X ** 2 - a01, -a10 + 0 * X; d = np.sqrt(c1 ** 2 - 4 * c2 * c0 + 0j)
    Yc = np.stack([(-c1 + d) / (2 * c2), (-c1 - d) / (2 * c2)], -1)          # roots of E1 in y; keep the one solving E2
    e2 = lambda Y_: np.abs(a00[..., None] * (X ** 2)[..., None] * Y_ ** 2 - a02[..., None] * X[..., None] - a10[..., None] + a12[..., None] * X[..., None] * Y_ ** 2) / (
        np.abs(a00[..., None] * (X ** 2)[..., None] * Y_ ** 2) + np.abs(a02[..., None] * X[..., None]) + a10[..., None] + np.abs(a12[..., None] * X[..., None] * Y_ ** 2))
    Y = np.take_along_axis(Yc, np.argmin(e2(Yc), -1)[..., None], -1)[..., 0]
    re = (np.abs(X.imag) < 1e-6 * (1 + np.abs(X))) & (np.abs(Y.imag) < 1e-6 * (1 + np.abs(Y)))
    r1 = np.abs(a00 * X**2 * Y**2 - a01 * Y - a10 + a11 * X**2 * Y) / (np.abs(a00 * X**2 * Y**2) + np.abs(a01 * Y) + a10 + np.abs(a11 * X**2 * Y))
    amb = ((np.abs(X.imag) < 1e-3 * (1 + np.abs(X))) & ~re) | (e2(Yc).min(-1) > 1e-8) | (r1 > 1e-8) | (np.abs(X) < 1e-12)
    return X, Y, re, amb
h = 0.2; g = np.arange(-12 + h / 2, 12, h); Ug = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
INB = np.linalg.norm(Ug, axis=1) <= 12
Nn, pos, mixed3 = [], [], []
for i in range(0, len(Ug), 150000):
    X, Y, re, amb = crit(Ug[i:i + 150000]); n = re.sum(1); n[amb.any(1) | (n % 2 == 1)] = -1; Nn.append(n)
    sx, sy = np.sign(X.real), np.sign(Y.real)
    pos.append(np.where(n >= 0, (re & (sx > 0) & (sy > 0)).sum(1), -1))
    orth = np.stack([(re & (sx == a_) & (sy == b_)).sum(1) for a_ in (1, -1) for b_ in (1, -1)], 1)
    mixed3.append(np.where(n == 6, (orth[:, 1:] == 3).sum(1), -1))
N = np.concatenate(Nn); POS = np.concatenate(pos); MIX = np.concatenate(mixed3)
Dg = D16u(Ug); sg = np.sign(Dg)
valid = (N >= 0) & INB
say(f"MA3 grid points in the ball |u|<=12: {INB.sum()}; counts", {int(k): int(v) for k, v in zip(*np.unique(N[INB], return_counts=True))})
spot = rng.choice(np.where(INB)[0], 200, replace=False); mism = 0
for j in spot:
    P_, hs = points_mp(Ug[j]); nr = sum(1 for X_, Y_ in P_ if abs(mp.im(X_)) < 1e-25 * (1 + abs(X_)) and abs(mp.im(Y_)) < 1e-25 * (1 + abs(Y_)))
    mism += (len(P_) != 6) or (N[j] >= 0 and nr != N[j])
say(f"MA3 40-digit spot check at 200 random ball points: disagreements {mism}")
Ng = N.reshape(len(g), len(g), len(g)); Sg = sg.reshape(Ng.shape); Vd = valid.reshape(Ng.shape)
chg_N = chg_D = both = 0; bad = []
for ax_ in range(3):
    sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3; sl0[ax_] = slice(0, -1); sl1[ax_] = slice(1, None)
    n0, n1, s0, s1, v = Ng[tuple(sl0)], Ng[tuple(sl1)], Sg[tuple(sl0)], Sg[tuple(sl1)], Vd[tuple(sl0)] & Vd[tuple(sl1)]
    cN = (n0 != n1) & v; cD = (s0 != s1) & v
    chg_N += cN.sum(); chg_D += cD.sum(); both += (cN & cD).sum()
say(f"MA3 neighbour pairs: N changes {chg_N}, D16 sign changes {chg_D}, both {both}")
ok3 = mism == 0 and chg_N == both and chg_D == both and (N[valid] % 2 == 0).all() and set(np.unique(N[valid])) <= {4, 6}
say(("PASS" if ok3 else "FAIL"), "MA3: the number of real critical points (4 or 6) changes exactly across the fold surface D16 = 0")
okp = (POS[valid] == 1).all() and (MIX[valid & (N == 6)] == 1).all()
say("MA4 positive-orthant count:", {int(k): int(v) for k, v in zip(*np.unique(POS[valid], return_counts=True))},
    " at N=6, mixed orthants holding 3:", {int(k): int(v) for k, v in zip(*np.unique(MIX[valid & (N == 6)], return_counts=True))})
say(("PASS" if okp else "FAIL"), "MA4: exactly one critical point in the positive orthant everywhere; the selector branch never folds")
say("RESULT", "PASS" if ok and ok2 and ok3 and okp else "FAIL")
