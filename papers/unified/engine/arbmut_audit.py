#!/usr/bin/env python3
"""Audit for prop:kagomenotarb and prop:mutcompat (2026-11-27; exact; not a registered study). Checks KM1-KM4.
KM1  branch identification from the fan (exact): for the dP6 fan with Theta = pi, list the pieces of Lambda = U_sigma (sigma^perp + Theta)
     x (-sigma) through each of the three kagome double points: two circles, each with both conormal directions (opposite rays coincide at
     Theta = pi), and exactly two 2-cones (sigma, -sigma), giving two opposite fibre sectors; with the zero section, 1 + 4 + 2 = 7
     distinct smooth pieces (distinct tangent planes). For comparison at Theta = 0.3 every crossing carries 1 + 2 (+1 if the two rays are
     adjacent) pieces.
KM2  (corroborating) the local microsheaf category at a kagome point: constructible sheaves on the 9-cell conic stratification of a disk
     (point, 4 rays, 4 sectors) whose microstalks vanish at covectors in the two forbidden open sectors. Lower bound on the rank of K_0:
     classes of exhibited members (all locally closed indicator sheaves C_Z that satisfy the conditions, exactly); upper bound: 9 minus
     the rank of the Euler-characteristic constraints. Arboreal (3-vertex) local categories have rank 3.
KM3  the sign convention for prop:mutcompat (exact): with the Study 75 shifts ([-1] on the torsion objects), the Euler form chi' of C'
     equals eps * <lambda_i, lambda_j> (algebraic intersection of the Study 45 vanishing-cycle classes in H_1 of the fibre torus) for one
     global eps and all 15 pairs i < j.
KM4  intertwining on generators (exact): for every adjacent pair, the Picard-Lefschetz / Hurwitz move on classes, lambda' = lambda_{i+1} +
     eps' <lambda_i, lambda_{i+1}> lambda_i, and the exceptional mutation [L_{F_i} F_{i+1}] = [F_{i+1}] - chi'(F_i, F_{i+1}) [F_i] agree
     under Phi (lambda_i -> [F_i]) for one global eps', and the mutated Euler form equals the mutated intersection form.
"""
import json, os, sys, itertools
import numpy as np
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
log = []
def check(name, ok, msg):
    log.append(("PASS " if ok else "FAIL ") + name + ": " + msg); print(log[-1], flush=True); return ok
TWO_PI = 2 * np.pi
cyc = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]
cones2 = [(cyc[k], cyc[(k + 1) % 6]) for k in range(6)]
def pieces_at(P, Theta):
    """pieces of the FLTZ skeleton through the point P (mod 2 pi) at constant phase Theta"""
    on = lambda r: abs(((np.dot(r, P) - Theta + np.pi) % TWO_PI) - np.pi) < 1e-9
    circles = {}
    for r in cyc:
        if on(r):
            key = tuple(np.sign(r) * (1 if (r[0], r[1]) > (0, 0) or r[0] > 0 else -1))
            key = tuple(r) if r[0] > 0 or (r[0] == 0 and r[1] > 0) else tuple(-np.array(r))
            circles.setdefault(key, set()).add(tuple(-np.array(r)))         # covector direction -r on that circle
    sectors = [s for s in cones2 if on(s[0]) and on(s[1])]
    return circles, sectors
kag = [np.array([np.pi, 0.0]), np.array([0.0, np.pi]), np.array([np.pi, np.pi])]
res = []
ok = True
for P in kag:
    circ, sec = pieces_at(P, np.pi)
    n = 1 + sum(len(v) for v in circ.values()) + len(sec)
    opp = len(sec) == 2 and tuple(-np.array(sec[0][0])) in [sec[1][0], sec[1][1]]
    ok &= len(circ) == 2 and all(len(v) == 2 for v in circ.values()) and n == 7 and opp
    res.append((tuple(np.round(P / np.pi, 2)), len(circ), n))
# generic phase 0.3: crossings of lines <r, theta> = 0.3 for non-parallel rays r, r'
gen = []
for r1, r2 in itertools.combinations(cyc, 2):
    A = np.array([r1, r2], float)
    if abs(np.linalg.det(A)) < 1e-12: continue
    P = np.linalg.solve(A, [0.3, 0.3]); circ, sec = pieces_at(P, 0.3)
    gen.append(1 + sum(len(v) for v in circ.values()) + len(sec))
check("KM1", ok, f"kagome points (in units of pi), circles through, pieces: {res}: two circles with both conormal directions and two opposite fibre sectors each, "
      f"1 + 4 + 2 = 7 distinct pieces; at Theta = 0.3 crossings carry {sorted(set(gen))} pieces")
# ---------------- KM2: local category at a kagome point
# conic stratification of a disk around P = (pi, 0): lines theta1 = pi (direction (0, 1)) and theta1 + theta2 = pi (direction (1, -1))
dirs = [np.array(d, float) / np.linalg.norm(d) for d in [(0, 1), (-1, 1), (0, -1), (1, -1)]]
ang = [np.arctan2(d[1], d[0]) % TWO_PI for d in dirs]; order = np.argsort(ang); dirs = [dirs[i] for i in order]; ang = sorted(ang)
cells = ["c"] + [f"r{k}" for k in range(4)] + [f"s{k}" for k in range(4)]        # s_k between r_k and r_{k+1}
idx = {x: i for i, x in enumerate(cells)}
less = [("c", f"r{k}") for k in range(4)] + [("c", f"s{k}") for k in range(4)] + [(f"r{k}", f"s{k}") for k in range(4)] + [(f"r{k}", f"s{(k - 1) % 4}") for k in range(4)]
less_i = {(idx[a], idx[b]) for a, b in less}
def sector_mid(k):
    a0, a1 = ang[k], ang[(k + 1) % 4] + (TWO_PI if k == 3 else 0); m = (a0 + a1) / 2; return np.array([np.cos(m), np.sin(m)])
def Q_of(xi):
    """cells meeting the open half-disk <x, xi> < 0 (center excluded)"""
    Q = [idx[f"r{k}"] for k in range(4) if dirs[k] @ xi < -1e-12]
    for k in range(4):
        a0, a1 = ang[k], ang[(k + 1) % 4] + (TWO_PI if k == 3 else 0)
        ts = np.linspace(a0, a1, 41)[1:-1]
        if any(np.array([np.cos(t), np.sin(t)]) @ xi < -1e-12 for t in ts): Q.append(idx[f"s{k}"])
    return sorted(Q)
def chains(Qset):
    Qs = sorted(Qset); out = {0: [(a,) for a in Qs]}
    out[1] = [(a, b) for a in Qs for b in Qs if (a, b) in less_i]
    out[2] = [(a, b, c) for (a, b) in out[1] for c in Qs if (b, c) in less_i]
    return out
def rank(M):
    if M.size == 0: return 0
    return int(np.linalg.matrix_rank(M.astype(float)))
def rlim(dims, maps, Qset):
    """dims of H^0, H^1, H^2 of R lim over the subposet Q of a rep (dims, maps[(a,b)]) via the bar complex Ext_Q(const, F)"""
    ch = chains(Qset); sizes = {n: sum(dims[c[-1]] for c in ch[n]) for n in (0, 1, 2)}
    def off(n):
        o = {}; s = 0
        for c in ch[n]: o[c] = s; s += dims[c[-1]]
        return o
    O = {n: off(n) for n in (0, 1, 2)}
    D = {}
    for n in (0, 1):
        M = np.zeros((sizes[n + 1], sizes[n]))
        for c in ch[n + 1]:
            r0 = O[n + 1][c]; dt = dims[c[-1]]
            if dt == 0: continue
            # (d phi)(c0..c_{n+1}) = F(c_n c_{n+1}) phi(c0..c_n) + sum_{i=1}^{n} (-1)^i phi(..^i..) + (-1)^{n+1} phi(c1..c_{n+1})
            terms = [(c[:-1], 1, maps[(c[-2], c[-1])])] + [(c[:i] + c[i + 1:], (-1) ** i, None) for i in range(1, n + 1)] + [(c[1:], (-1) ** (n + 1), None)]
            for sub, sg, Lm in terms:
                if sub not in O[n] or dims[sub[-1]] == 0: continue
                ds = dims[sub[-1]]; blk = (Lm if Lm is not None else np.eye(dt, ds)) * sg
                M[r0:r0 + dt, O[n][sub]:O[n][sub] + ds] += blk
        D[n] = M
    r0, r1 = rank(D[0]), rank(D[1])
    return [sizes[0] - r0, sizes[1] - r0 - r1, sizes[2] - r1], D, O, ch
def microstalk_zero(dims, maps, xi):
    Q = Q_of(xi); h, D, O, ch = rlim(dims, maps, set(Q))
    c = idx["c"]
    if h[1] or h[2]: return False
    if h[0] != dims[c]: return False
    if dims[c] == 0: return True
    # the map F(c) -> H^0 = ker d0 inside C^0 = prod_{q in Q} F(q): v -> (F(c->q) v)_q
    img = np.zeros((D[0].shape[1], dims[c]))
    for (q,), o in O[0].items():
        if dims[q]: img[o:o + dims[q], :] = maps[(c, q)]
    return rank(img) == dims[c]
def indicator(Z):
    dims = [1 if i in Z else 0 for i in range(9)]
    maps = {}
    for (a, b) in less_i:
        maps[(a, b)] = np.eye(1) if (a in Z and b in Z) else np.zeros((dims[b], dims[a]))
    return dims, maps
def locally_closed(Z):
    return all(not (a in Z and c in Z and b not in Z) for (a, b) in less_i for (b2, c) in less_i if b2 == b)
# allowed sectors: covectors in sigma = cone((1,0),(1,1)) and -sigma (KM1); forbidden: cone((1,1),(-1,0)) and its negative
forb = [np.array([0.0, 1.0]), np.array([0.0, -1.0])]          # (0, 1) lies strictly between (1, 1) and (-1, 0)
allowed_check = [np.array([2.0, 1.0]), np.array([-2.0, -1.0])]
members = []
for m in range(1, 2 ** 9):
    Z = {i for i in range(9) if m >> i & 1}
    if not locally_closed(Z): continue
    d, mp = indicator(Z)
    if all(microstalk_zero(d, mp, xi) for xi in forb): members.append(d)
lower = rank(np.array(members)) if members else 0
cons = []
for xi in forb:
    row = []
    for i in range(9):
        d, mp = indicator({i}); h, *_ = rlim(d, mp, set(Q_of(xi)))
        chi_c = d[idx["c"]]; row.append(chi_c - (h[0] - h[1] + h[2]))
    cons.append(row)
upper = 9 - rank(np.array(cons))
# control: the full constant sheaf is a member; the skyscraper at c is not (its microsupport is the whole fibre)
ctl = indicator(set(range(9))); sky = indicator({idx["c"]})
ctl_ok = all(microstalk_zero(*ctl, xi) for xi in forb) and not all(microstalk_zero(*sky, xi) for xi in forb)
check("KM2", lower == upper and lower > 3 and ctl_ok, f"local K_0 rank at a kagome point: lower bound {lower} (from {len(members)} exhibited indicator sheaves), upper bound {upper} "
      f"(9 cells minus {9 - upper} independent Euler constraints); arboreal 3-vertex models have rank 3; controls (constant sheaf member, skyscraper not) {ctl_ok}")
# ---------------- KM3, KM4: signs of the intertwining
A = json.load(open(os.path.join(HERE, "..", "study75_cat", "cat75_aside.json")))
chi = np.array(A["chi"]); sh = np.array([1, 1, 0, 0, 0, 0])
chip = np.array([[chi[i][j] * (-1) ** abs(int(sh[i] - sh[j])) for j in range(6)] for i in range(6)])
import check_cat51 as c
lam = [np.array(x) for x in c.CLASS]
inter = np.array([[int(np.linalg.det(np.array([lam[i], lam[j]]))) for j in range(6)] for i in range(6)])
ratios = {(int(chip[i, j]) , int(inter[i, j])) for i in range(6) for j in range(i + 1, 6)}
eps = None; ok3 = True
for i, j in itertools.combinations(range(6), 2):
    if inter[i, j] == 0 and chip[i, j] == 0: continue
    if inter[i, j] == 0 or chip[i, j] % inter[i, j]: ok3 = False; continue
    e = chip[i, j] // inter[i, j]
    ok3 &= abs(e) == 1; eps = e if eps is None else eps; ok3 &= e == eps
check("KM3", ok3, f"chi'(F_i, F_j) = eps <lambda_i, lambda_j> for all 15 pairs i < j with eps = {eps} (chi' = Euler form with the Study 75 shifts; lambda = Study 45 classes)")
ok4 = True; eps4 = set()
for i in range(5):
    # Hurwitz move: (lambda_i, lambda_{i+1}) -> (lambda_i + e <..> ..., ) ; categorical left mutation L_{F_i} F_{i+1}
    k_new = np.eye(6, dtype=int)[i + 1] - chip[i, i + 1] * np.eye(6, dtype=int)[i]            # in the basis [F]
    for e in (1, -1):
        l_new = lam[i + 1] + e * inter[i, i + 1] * lam[i]
        if np.array_equal(l_new, sum(k_new[m] * lam[m] for m in range(6))) and inter[i, i + 1] != 0: eps4.add(e)
    if inter[i, i + 1] == 0: ok4 &= chip[i, i + 1] == 0
    # mutated forms agree (new basis: F_i, L F_{i+1} placed first, then F_i: the order (L_{F_i} F_{i+1}, F_i))
    Bk = np.array([k_new if m == i else (np.eye(6, dtype=int)[i] if m == i + 1 else np.eye(6, dtype=int)[m]) for m in range(6)])
    chi_new = Bk @ chip @ Bk.T; L = [sum(Bk[m][q] * lam[q] for q in range(6)) for m in range(6)]
    int_new = np.array([[int(round(np.linalg.det(np.array([L[a], L[b]])))) for b in range(6)] for a in range(6)])
    ok4 &= all(chi_new[a, b] == eps * int_new[a, b] for a in range(6) for b in range(a + 1, 6))
    ok4 &= all(chi_new[a, a] == 1 for a in range(6)) and all(chi_new[a, b] == 0 for a in range(6) for b in range(a))
check("KM4", ok4 and len(eps4) == 1, f"for all 5 adjacent pairs the Hurwitz move on classes equals the exceptional mutation on K_0 under Phi with one twist sign {sorted(eps4)}, "
      "and the mutated collection is again exceptional with chi' = eps <,> on all pairs a < b (the relation of KM3 is preserved by the move)")
open(os.path.join(HERE, "arbmut_audit_output.txt"), "w").write("\n".join(log) + "\n")
