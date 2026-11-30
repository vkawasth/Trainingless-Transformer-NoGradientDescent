"""Deterministic merges and the mirror tori: does the lattice descent intertwine the Landau-Ginzburg potentials? (2026-11-27)
Author: Vinay K Awasthi, Johns Hopkins University. Check prefix MG (grep 2026-11-27: unused). Synthetic.
Mirror of an r x c table (as in the paper): torus coordinates y on the lattice M of moves (integer tables with zero margins);
each cell z carries the character ev_z in M^* (the move's entry at z); W = sum_z a_z y^{ev_z}, a_ij = exp(-L f_i g_j).
2x3 basis b1 = [[1,-1,0],[-1,1,0]], b2 = [[1,0,-1],[-1,0,1]] gives the paper's exponents V. The merge of columns 2 and 3 is the
deterministic map Y -> Y'.
 MG1 (exact) Chain: the merge has the unique graph-supported coupling, an integer (0/1) kernel, and induces the lattice map
     psi: M -> M' (sum the merged columns of a move), here psi(b1) = psi(b2) = b' (the 2x2 move), so the torus map is
     tau(y1, y2) = y1 y2, and characters pull back as psi^* ev'_{z'} = sum over z -> z' of ev_z.
 MG2 (exact, symbolic) Potentials: with a'_{z'} = prod_{z -> z'} a_z (exactly what the merged margins give),
     W' o tau = sum_{z'} prod_{z -> z'} (a_z y^{ev_z}):  merged cells MULTIPLY their terms, while W ADDS them. So W' o tau != W
     whenever a merge identifies two cells; the difference is the sum, over merged pairs, of a_z y^{ev_z} + a_w y^{ev_w} - a_z a_w y^{ev_z + ev_w}.
 MG3 (computed) Critical loci at the calibration-type margins: tau does not map Crit(W) onto Crit(W'); in particular the positive
     critical points (the Part I selectors) do not correspond; critical values are not preserved. Reported with numbers.
 (no check) Tropical reading of MG2: on each merged group the merge replaces a tropical sum (max) by a tropical product (+).
Development run 1 FAILED (kept: merge_audit_output_dev1_FAILED.txt): a numerical root finder found 5 of 6 critical points (now exact
elimination), and an 'MG4' line passed by construction (removed; its content is the identity of MG2).
Usage: python3 merge_audit.py (writes merge_audit_output.txt)"""
import os, itertools, numpy as np, sympy as sp
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = open(os.path.join(HERE, "merge_audit_output.txt"), "w")
def say(*a):
    s = " ".join(str(v) for v in a); print(s, flush=True); OUT.write(s + "\n")
# ---------------- MG1
b1 = sp.Matrix([[1, -1, 0], [-1, 1, 0]]); b2 = sp.Matrix([[1, 0, -1], [-1, 0, 1]]); bp = sp.Matrix([[1, -1], [-1, 1]])
cells = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]; V = [(int(b1[c]), int(b2[c])) for c in cells]
mergemap = {0: 0, 1: 1, 2: 1}                                      # columns 2 and 3 merge
def merge_table(T): return sp.Matrix(2, 2, lambda i, j: sum(T[i, k] for k in range(3) if mergemap[k] == j))
ok1 = V == [(1, 1), (-1, 0), (0, -1), (-1, -1), (1, 0), (0, 1)]
ok1 &= merge_table(b1) == bp and merge_table(b2) == bp               # psi(b1) = psi(b2) = b'
Km = sp.Matrix([[1, 0], [0, 1], [0, 1]]); ok1 &= all(x in (0, 1) for x in Km) and all(sum(Km.row(i)) == 1 for i in range(3))
# graph-supported coupling of the merge is unique: support on the graph forces gamma(x, y) = g(x) 1{f(x)=y}
cellsp = [(0, 0), (0, 1), (1, 0), (1, 1)]
evp = {c: int(bp[c]) for c in cellsp}
pull = {cp: tuple(sum(V[cells.index(c)][k] for c in cells if (c[0], mergemap[c[1]]) == cp) for k in range(2)) for cp in cellsp}
ok1 &= all(pull[cp] == (evp[cp], evp[cp]) for cp in cellsp)          # psi^* ev' = (ev'(psi b1), ev'(psi b2)) = (ev', ev')
say(f"MG1: exponents V = {V}; psi(b1) = psi(b2) = b'; kernel 0/1; pulled-back characters {pull} = sum of merged ev_z: {ok1}")
say(("PASS" if ok1 else "FAIL"), "MG1: a column merge gives an integer kernel, a lattice map of moves, and the torus map tau(y1, y2) = y1 y2")
# ---------------- MG2
y1, y2 = sp.symbols("y1 y2", positive=True); a = sp.symbols("a0:6", positive=True)
W = sum(a[k] * y1 ** V[k][0] * y2 ** V[k][1] for k in range(6))
ap = {cp: sp.Mul(*[a[cells.index(c)] for c in cells if (c[0], mergemap[c[1]]) == cp]) for cp in cellsp}
Y = sp.Symbol("Y", positive=True)
Wp = sum(ap[cp] * Y ** evp[cp] for cp in cellsp)
Wpt = sp.expand(Wp.subs(Y, y1 * y2))
prodform = sp.expand(sum(sp.Mul(*[a[cells.index(c)] * y1 ** V[cells.index(c)][0] * y2 ** V[cells.index(c)][1]
                                  for c in cells if (c[0], mergemap[c[1]]) == cp]) for cp in cellsp))
diff = sp.expand(W - Wpt)
expected = sp.expand(sum(a[cells.index(z)] * y1 ** V[cells.index(z)][0] * y2 ** V[cells.index(z)][1] + a[cells.index(w)] * y1 ** V[cells.index(w)][0] * y2 ** V[cells.index(w)][1]
                         - a[cells.index(z)] * a[cells.index(w)] * y1 ** (V[cells.index(z)][0] + V[cells.index(w)][0]) * y2 ** (V[cells.index(z)][1] + V[cells.index(w)][1])
                         for (z, w) in (((0, 1), (0, 2)), ((1, 1), (1, 2)))))
ok2 = sp.simplify(Wpt - prodform) == 0 and sp.simplify(diff - expected) == 0 and diff != 0
say(f"MG2: W' o tau = {Wpt}")
say(("PASS" if ok2 else "FAIL"), "MG2: W' o tau multiplies the terms of merged cells where W adds them; W' o tau != W (exact difference identified)")
# ---------------- MG3 computed
import mpmath as mp
mp.mp.dps = 40
_x, _y = sp.symbols("x y"); _A = sp.symbols("c0:6")
_W = sum(c * _x ** e[0] * _y ** e[1] for c, e in zip(_A, V))
_E1 = sp.expand(_x * sp.diff(_W, _x) * _x * _y); _E2 = sp.expand(_y * sp.diff(_W, _y) * _x * _y)
_R = sp.Poly(sp.cancel(sp.factor(sp.resultant(_E1, _E2, _y)) / (-_x)), _x)
_cf = sp.lambdify(_A, _R.all_coeffs(), "mpmath")
def crit_points(coef, exps=None):
    """All six critical points by exact elimination (degree-6 eliminant in x, 40 digits); y from E1 checked against E2."""
    cm = [mp.mpf(c) for c in coef]; out = []
    E1f = sp.lambdify((_x, _y) + _A, _E1, "mpmath"); E2f = sp.lambdify((_x, _y) + _A, _E2, "mpmath")
    for X in mp.polyroots(_cf(*cm), maxsteps=400, extraprec=400):
        c2, c1, c0 = cm[0] * X ** 2, cm[4] * X ** 2 - cm[1], -cm[3]; d = mp.sqrt(c1 ** 2 - 4 * c2 * c0)
        for Yv in ((-c1 + d) / (2 * c2), (-c1 - d) / (2 * c2)):
            if abs(E2f(X, Yv, *cm)) < mp.mpf(10) ** -25 * (1 + abs(X) + abs(Yv)) ** 4 and all(abs(X - u) + abs(Yv - v) > 1e-20 for u, v in out):
                out.append((X, Yv))
    return [np.array([complex(u), complex(v)]) for u, v in out]
L, f, g = 10.0, np.array([0.4, 0.6]), np.array([0.2, 0.3, 0.5])
aval = [np.exp(-L * f[i] * g[j]) for (i, j) in cells]
cr = crit_points(aval)
gp = np.array([g[0], g[1] + g[2]]); apv = {cp: np.exp(-L * f[cp[0]] * gp[cp[1]]) for cp in cellsp}
A1 = apv[(0, 0)] + apv[(1, 1)]; A2 = apv[(0, 1)] + apv[(1, 0)]           # W'(Y) = A1 Y + A2 / Y
crp = [np.sqrt(A2 / A1), -np.sqrt(A2 / A1)]
Wv = lambda z: sum(c * z[0] ** e[0] * z[1] ** e[1] for c, e in zip(aval, V)); Wpv = lambda Yv: A1 * Yv + A2 / Yv
images = [z[0] * z[1] for z in cr]
match = [min(abs(im - c) for c in crp) for im in images]
pos = [z for z in cr if abs(z[0].imag) < 1e-9 and abs(z[1].imag) < 1e-9 and z[0].real > 0 and z[1].real > 0]
say(f"MG3 (computed): 2x3 at f = {f.tolist()}, g = {g.tolist()}, L = {L}: {len(cr)} critical points; merged 2x2 has 2 (Y = +-{abs(crp[0]):.6f})")
say(f"MG3: |tau(z) - nearest Crit(W')| for the 6 critical points: {[f'{m:.3g}' for m in match]}")
if pos:
    zp = pos[0]; say(f"MG3: positive critical point z+ = ({zp[0].real:.6f}, {zp[1].real:.6f}); tau(z+) = {(zp[0] * zp[1]).real:.6f} vs Y+ = {crp[0].real:.6f}; "
                     f"values W(z+) = {Wv(zp).real:.6f}, W'(Y+) = {Wpv(crp[0]).real:.6f}")
ok3 = len(cr) == 6 and min(match) > 1e-6
say(("PASS" if ok3 else "FAIL"), "MG3: tau maps no critical point of W to a critical point of W' at these margins; positive critical points and critical values do not correspond")
say("RESULT", "PASS" if ok1 and ok2 and ok3 else "FAIL")
