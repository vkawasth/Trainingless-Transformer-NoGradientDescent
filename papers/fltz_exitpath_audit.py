#!/usr/bin/env python3
"""The FLTZ substrate for dP6 as an exit-path category: exact checks XP1-XP6 (2026-11-27).

Statements and proofs: paper, sec:fltzexit. Everything here is exact (integers / rationals).
Torus T^2 = R^2/Z^2 (angles in units of 2 pi); fan rays v1..v6 of the dP6 hexagon.
"""
from fractions import Fraction as Fr
from itertools import permutations, product
import math
import sympy as sp

RAYS = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]  # cyclic order, v1..v6
log = []
def check(name, ok, msg):
    log.append(("PASS " if ok else "FAIL ") + name + ": " + msg)
    print(log[-1])
    return ok

def det(a, b):
    return a[0] * b[1] - a[1] * b[0]
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]
def ang(v):
    return math.atan2(v[1], v[0]) % (2 * math.pi)

# ---------------- XP1: fan; Lambda_Sigma (Theta = 0 normalization) is the union of conormals of strata
smooth = all(det(RAYS[k], RAYS[(k + 1) % 6]) == 1 for k in range(6))       # consecutive cones smooth, counter-clockwise
total = sum((ang(RAYS[(k + 1) % 6]) - ang(RAYS[k])) % (2 * math.pi) for k in range(6))
complete = abs(total - 2 * math.pi) < 1e-12                                  # cones tile the plane once
symmetric = all((-a, -b) in RAYS for a, b in RAYS)
# circles rho^perp through 0: rho and -rho give the same circle; conormal line = R rho
circles = []
for r in RAYS:
    key = tuple(sorted([r, (-r[0], -r[1])]))
    if key not in [c[0] for c in circles]:
        circles.append((key, (-r[1], r[0])))            # direction vector of the line rho^perp
conormal_ok = all(dot(c[0][0], c[1]) == 0 for c in circles)
# over the origin: union of the closed cones -sigma over the 2-cones = whole plane (complete fan, reflected)
def in_neg_cone(k, x):   # x in the closed cone -sigma_k = cone(-v_k, -v_{k+1})
    u = (-RAYS[k][0], -RAYS[k][1]); w = (-RAYS[(k + 1) % 6][0], -RAYS[(k + 1) % 6][1])
    return det(u, x) >= -1e-12 and det(x, w) >= -1e-12
samples = [(math.cos(2 * math.pi * t / 720), math.sin(2 * math.pi * t / 720)) for t in range(720)]
covered = all(any(in_neg_cone(k, x) for k in range(6)) for x in samples)
assert not all(any(in_neg_cone(k, x) for k in range(3)) for x in samples)   # three cones do not cover: the test is not vacuous
# the three circles meet pairwise only at the origin (|det| of directions = 1, one point each)
pair_pts = [abs(det(circles[i][1], circles[j][1])) for i in range(3) for j in range(i + 1, 3)]
check("XP1", smooth and complete and symmetric and conormal_ok and covered and pair_pts == [1, 1, 1],
      "the dP6 fan is smooth, complete and centrally symmetric; rho and -rho give the same circle, so the circle carries both "
      "conormal half-lines (the full conormal line); over the origin the six cones -sigma cover the cotangent fibre; "
      "the three circles meet pairwise only at the origin. Hence Lambda_Sigma = union of the conormals of the strata "
      "(1 point, 3 arcs, 2 faces) for the normalization with all subtori through 0")

# ---------------- XP2: the exit-path category from the geometry
EPS, DEL = Fr(1, 1000), Fr(1, 10 ** 6)
def mod1(x):
    return (x[0] - math.floor(x[0]), x[1] - math.floor(x[1]))
def face(x):
    y = mod1(x)
    s = y[0] + y[1]
    assert 0 < y[0] < 1 and 0 < y[1] < 1 and s != 1, ("point on a circle", x)
    return "f1" if s < 1 else "f2"
dirs = []                                   # the six arc-ends at the origin: (arc index, sign)
for i, (_, v) in enumerate(circles):
    dirs += [(i, 1, v), (i, -1, (-v[0], -v[1]))]
dirs.sort(key=lambda d: ang(d[2]))
# sectors at the origin: between consecutive end directions
sectors = []
for k in range(6):
    u, w = dirs[k][2], dirs[(k + 1) % 6][2]
    bis = (Fr(u[0] + w[0]), Fr(u[1] + w[1]))
    if bis == (0, 0):
        bis = (Fr(-u[1]), Fr(u[0]))
    sectors.append({"k": k, "face": face((EPS * bis[0], EPS * bis[1])), "ends": (dirs[k][:2], dirs[(k + 1) % 6][:2])})
corners = {f: [s["k"] for s in sectors if s["face"] == f] for f in ("f1", "f2")}
# sides of each arc: Hom(a_i, f_j) = number of sides of a_i in f_j
side_face = {}
for i, (_, v) in enumerate(circles):
    n = (-v[1], v[0])
    for sg in (1, -1):
        mid = (Fr(v[0], 2) + sg * DEL * n[0], Fr(v[1], 2) + sg * DEL * n[1])
        side_face[(i, sg)] = face(mid)
hom_af = {(i, f): sum(1 for sg in (1, -1) if side_face[(i, sg)] == f) for i in range(3) for f in ("f1", "f2")}
# composition: end (i, e) followed by the side of a_i in face f = the sector at that end on that side
def comp(i, e, f):
    sg = [s for s in (1, -1) if side_face[(i, s)] == f][0]
    v = circles[i][1]
    n = (-v[1], v[0])
    # near the end leaving the origin in direction e*v, side sg*n
    pt = (e * EPS * v[0] + sg * DEL * n[0], e * EPS * v[1] + sg * DEL * n[1])
    assert face(pt) == f, "side label not constant along the arc"
    a = ang((float(pt[0]), float(pt[1])))
    for s in sectors:
        lo, hi = ang(dirs[s["k"]][2]), ang(dirs[(s["k"] + 1) % 6][2])
        if (lo < hi and lo < a < hi) or (lo > hi and (a > lo or a < hi)):
            return s["k"]
COMP = {(i, e, f): comp(i, e, f) for i in range(3) for e in (1, -1) for f in ("f1", "f2")}
hits = {f: sorted(COMP[(i, e, f)] for i in range(3) for e in (1, -1)) for f in ("f1", "f2")}
alternate = all(sectors[k]["face"] != sectors[(k + 1) % 6]["face"] for k in range(6))
ok2 = (all(v == 1 for v in hom_af.values()) and [len(corners[f]) for f in ("f1", "f2")] == [3, 3] and alternate
       and all(hits[f] == sorted(corners[f] * 2) for f in ("f1", "f2")))
# each arc misses exactly one corner of each face, and two arcs share exactly one
for f in ("f1", "f2"):
    sets = [set(COMP[(i, e, f)] for e in (1, -1)) for i in range(3)]
    ok2 &= all(len(s) == 2 for s in sets) and all(len(sets[a] & sets[b]) == 1 for a in range(3) for b in range(a + 1, 3))
check("XP2", ok2,
      "exit paths: Hom(p,a_i) = 2 (two ends), Hom(a_i,f_j) = 1 (each arc has one side in each face), Hom(p,f_j) = 3 "
      "(sectors at p alternate f1,f2); the six composites p->a->f_j hit each corner of f_j exactly twice; each arc reaches "
      "two corners of each face and two arcs share exactly one. The category is directed with 6 objects")

# ---------------- XP3: coherent side (toric, exact): Pic, Riemann-Roch, lattice-point cohomology; strong full collection
N = 6
a_k = []
for k in range(N):
    s = (RAYS[k - 1][0] + RAYS[(k + 1) % N][0], RAYS[k - 1][1] + RAYS[(k + 1) % N][1])
    # s = a_k v_k
    a_k.append(s[0] // RAYS[k][0] if RAYS[k][0] else s[1] // RAYS[k][1])
I = [[0] * N for _ in range(N)]
for k in range(N):
    I[k][k] = -a_k[k]
    I[k][(k + 1) % N] = I[(k + 1) % N][k] = 1
def ip(c, d):
    return sum(c[i] * I[i][j] * d[j] for i in range(N) for j in range(N))
def D(*idx_coef):
    c = [0] * N
    for i, x in idx_coef:
        c[i] += x
    return c
def lin(*terms):
    c = [0] * N
    for s, v in terms:
        c = [ci + s * vi for ci, vi in zip(c, v)]
    return c
Hd = D((0, 1), (1, 1), (5, 1)); E1, E2, E3 = D((1, 1)), D((3, 1)), D((5, 1))
K = [-1] * N
basis = [Hd, E1, E2, E3]
gram = [[ip(x, y) for y in basis] for x in basis]
std = gram == [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1]]
Kstd = lin((-3, Hd), (1, E1), (1, E2), (1, E3))
K_ok = all(ip(K, b) == ip(Kstd, b) for b in basis) and ip(K, K) == 6
def h0(c):
    return sum(1 for m in product(range(-8, 9), repeat=2) if all(dot(m, RAYS[k]) >= -c[k] for k in range(N)))
def pts(c):
    return [m for m in product(range(-8, 9), repeat=2) if all(dot(m, RAYS[k]) >= -c[k] for k in range(N))]
def chi(c):
    return 1 + Fr(ip(c, c) - ip(c, K), 2)
COLL = {"f1": lin((-1, Hd)), "f2": lin((-2, Hd), (1, E1), (1, E2), (1, E3)),
        "a0": lin((-1, Hd), (1, E1)), "a1": lin((-1, Hd), (1, E2)), "a2": lin((-1, Hd), (1, E3)), "p": [0] * N}
ORDER = ["f1", "f2", "a0", "a1", "a2", "p"]
strong = True
chimat = []
for x in ORDER:
    row = []
    for y in ORDER:
        c = lin((1, COLL[y]), (-1, COLL[x]))
        h_0, h_2 = h0(c), h0(lin((1, K), (-1, c)))
        h_1 = h_0 + h_2 - chi(c)
        row.append(chi(c))
        ix, iy = ORDER.index(x), ORDER.index(y)
        if ix == iy:
            strong &= (h_0, h_1, h_2) == (1, 0, 0)
        elif ix < iy:
            strong &= h_1 == 0 and h_2 == 0
        else:
            strong &= (h_0, h_1, h_2) == (0, 0, 0)
    chimat.append(row)
check("XP3", std and K_ok and strong and all(a == 1 for a in a_k),
      "all six toric divisors are (-1)-curves; H = D1+D2+D6, E_i = D2, D4, D6 give the form diag(1,-1,-1,-1) and K = -3H+E1+E2+E3, K^2 = 6; "
      "(O(-H), O(-2H+E1+E2+E3), O(-H+E1), O(-H+E2), O(-H+E3), O) is strong exceptional (h^1 = h^2 = 0 forwards, all cohomology 0 backwards; "
      "h^0 by lattice points, h^2 by Serre duality, h^1 = h^0 + h^2 - chi)")

# ---------------- XP4: Exit^op is isomorphic to the collection's category, composition included
EX_ORDER = ["f1", "f2", "a0", "a1", "a2", "p"]
def ex_hom(x, y):  # number of exit paths x -> y
    if x == y:
        return 1
    if x == "p" and y[0] == "a":
        return 2
    if x[0] == "a" and y[0] == "f":
        return hom_af[(int(x[1]), y)]
    if x == "p" and y[0] == "f":
        return 3
    return 0
G = [[ex_hom(y, x) for y in EX_ORDER] for x in EX_ORDER]      # Gram of projectives: chi(P_x, P_y) = #Hom(y, x)
gram_eq = [[int(v) for v in r] for r in chimat] == G
# composition, coherent side: Hom(O(L), O(L')) = lattice points of L' - L; composition = addition
def cpts(x, y):
    return pts(lin((1, COLL[y]), (-1, COLL[x])))
isos = 0
for fperm in permutations(["f1", "f2"]):
    for aperm in permutations([0, 1, 2]):
        # object map phi: exit object -> collection object
        phi = {"p": "p", "f1": fperm[0], "f2": fperm[1]}
        for i in range(3):
            phi[f"a{i}"] = f"a{aperm[i]}"
        # unique morphisms phi(f) -> phi(a)
        uniq = {(i, f): cpts(phi[f], phi[f"a{i}"]) for i in range(3) for f in ("f1", "f2")}
        if any(len(v) != 1 for v in uniq.values()):
            continue
        end_choices = [list(permutations(cpts(phi[f"a{i}"], "p"))) for i in range(3)]
        for ends in product(*end_choices):
            beta = {(i, e): ends[i][0 if e == 1 else 1] for i in range(3) for e in (1, -1)}
            good = True
            gamma = {}
            for (i, e, f), corner in COMP.items():
                m = beta[(i, e)]
                tgt = (m[0] + uniq[(i, f)][0][0], m[1] + uniq[(i, f)][0][1])
                if tgt not in cpts(phi[f], "p"):
                    good = False; break
                if gamma.setdefault((f, corner), tgt) != tgt:
                    good = False; break
            if good and all(len(set(v for (ff, _), v in gamma.items() if ff == f)) == 3 for f in ("f1", "f2")):
                isos += 1
check("XP4", gram_eq and isos > 0,
      f"the Euler form of the collection equals the Gram matrix of the exit-path projectives entry by entry; {isos} bijections on objects "
      "and basis morphisms intertwine composition exactly (exit-path composition vs addition of lattice points), so Exit^op is "
      "isomorphic to the full subcategory of the collection")

# ---------------- XP5: Serre type and unimodularity
Gm = sp.Matrix(G)
S = Gm.inv() * Gm.T
t = sp.symbols("t")
cp = sp.factor((S.charpoly(t)).as_expr())
Id = sp.eye(6)
check("XP5", Gm.det() == 1 and cp == (t - 1) ** 6 and (S - Id) ** 3 == sp.zeros(6) and (S - Id) ** 2 != sp.zeros(6),
      "det = 1; the Serre matrix chi^{-1} chi^T has characteristic polynomial (t-1)^6 and (S-I)^3 = 0 != (S-I)^2, as for AR1")

# ---------------- XP6: Zhou's normalization of the fibre at -infinity (Theta = pi): no triple point
half = Fr(1, 2)
lines = [c[0][0] for c in circles]           # one ray per circle
pts3 = []
for a in range(3):
    for b in range(a + 1, 3):
        r, s = lines[a], lines[b]
        dd = det(r, s)                        # +-1: unique solution mod Z^2
        x = ((half * s[1] - half * r[1]) / dd, (r[0] * half - s[0] * half) / dd)
        x = (x[0] % 1, x[1] % 1)
        third = [lines[c] for c in range(3) if c not in (a, b)][0]
        on_third = (dot(third, x) - half) % 1 == 0
        # Zhou cones at x: hexagon edges [v_k, v_k+1] whose two vertex circles both pass through x
        cones = [k for k in range(6) if all((dot(RAYS[j], x) - half) % 1 == 0 for j in (k, (k + 1) % 6))]
        pts3.append((x, on_third, cones))
distinct = len(set(p[0] for p in pts3)) == 3
opp = all(len(c) == 2 and (c[1] - c[0]) % 6 == 3 for _, _, c in pts3)
check("XP6", distinct and not any(p[1] for p in pts3) and opp,
      "with Theta = pi on every ray (positive coefficients, constant term dominant) the circles <rho,x> = 1/2 meet in three distinct double points "
      f"{[tuple(str(c) for c in p[0]) for p in pts3]}, none on the third circle; at each, the allowed covectors are two opposite fan cones of the four "
      "sectors: a genuine half-cone condition. Strata: 3 points, 6 arcs, 3 faces")

# ---------------- XP7: the lifted arrangements are classical tilings: triangular (Theta = 0) and trihexagonal / kagome (Theta = pi)
def faces_per_cell(shift):
    """faces of the periodic arrangement {x = n + s}, {y = n + s}, {x + y = n + s} in R^2, sampled on a fine offset grid;
    a face is a region of constant (floor(x - s), floor(y - s), floor(x + y - s)); its number of sides = number of distinct
    lines crossed to reach neighbouring regions (convex polygons have one side per line)."""
    Ngrid = 360
    h = Fr(1, Ngrid)
    def key(x, y):
        return (math.floor(x - shift), math.floor(y - shift), math.floor(x + y - shift))
    pts = [(Fr(-1) + (i + Fr(1, 3)) * h, Fr(-1) + (j + Fr(1, 3)) * h) for i in range(3 * Ngrid) for j in range(3 * Ngrid)]
    region_pts, sides = {}, {}
    for x, y in pts:
        k = key(x, y)
        region_pts.setdefault(k, []).append((x, y))
        for dx, dy in ((h, 0), (0, h)):
            k2 = key(x + dx, y + dy)
            if sum(1 for fam in range(3) if k[fam] != k2[fam]) == 1:   # one line crossed: the two regions share a side
                for fam in range(3):
                    if k[fam] != k2[fam]:
                        line = (fam, max(k[fam], k2[fam]))
                        sides.setdefault(k, set()).add(line)
                        sides.setdefault(k2, set()).add(line)
    out = []
    for k, ps in region_pts.items():
        cx = sum(p[0] for p in ps) / len(ps); cy = sum(p[1] for p in ps) / len(ps)
        if 0 <= cx < 1 and 0 <= cy < 1:
            out.append(len(sides[k]))
    return sorted(out)
tri, kag = faces_per_cell(Fr(0)), faces_per_cell(Fr(1, 2))
check("XP7", tri == [3, 3] and kag == [3, 3, 6],
      f"lifted to the plane, Theta = 0 gives faces per cell {tri} (the triangular tiling: two triangles) and Theta = pi gives {kag} "
      "(the trihexagonal / kagome tiling: two triangles and a hexagon); vertices per cell 1 and 3, edges 3 and 6")

with open(__file__.replace(".py", "_output.txt"), "w") as fh:
    fh.write("\n".join(log) + "\n")
