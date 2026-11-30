#!/usr/bin/env python3
"""Item 1 (O1) at the level of distinguished bases: does the transport of straight-path bases along real margin paths descend
to the codiscrete groupoid (so that Cpl acts on bases through its margins)?  Checks BD1-BD4 (2026-11-27).

Potential (paper's 2x3 dictionary): W = sum_k a_k y^{V_k}, a_k = exp(-L f_i g_j) for cell k = (i, j), L = 20.
A distinguished basis of straight vanishing paths is determined by the order of the critical values by Re(e^{i theta} z);
an adjacent swap is a Hurwitz move, recorded as sigma_pos^{+-1} (sign: which value passes in front).  The monodromy of a
loop is the product of its letters; it is tested exactly with the Artin action of B_6 on the free group F_6 (faithful).
Numerical (double precision with Newton continuation); not a certified computation.
"""
import numpy as np, random, math, json, os
random.seed(11); np.random.seed(11)
V = [(1, 1), (-1, 0), (0, -1), (-1, -1), (1, 0), (0, 1)]
CELL = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
L = 20.0
THETA = 0.3
log = []
def check(name, ok, msg):
    log.append(("PASS " if ok else "FAIL ") + name + ": " + msg); print(log[-1]); return ok

def coeffs(m, phase=None):
    f1, g1, g2 = m
    f = (f1, 1 - f1); g = (g1, g2, 1 - g1 - g2)
    a = np.array([math.exp(-L * f[i] * g[j]) for i, j in CELL], dtype=complex)
    if phase is not None:
        k, th = phase; a[k] *= np.exp(1j * th)
    return a

import sympy as _sp
_y1, _y2 = _sp.symbols("y1 y2"); _A = _sp.symbols("A0:6")
_E1 = _A[0] * _y1**2 * _y2**2 + (_A[4] * _y1**2 - _A[1]) * _y2 - _A[3]
_E2 = _A[0] * _y1**2 * _y2**2 + _A[5] * _y1 * _y2**2 - _A[2] * _y1 - _A[3]
_RES = _sp.Poly(_sp.resultant(_E1, _E2, _y2), _y1)
_RCOEF = [_sp.lambdify(_A, c) for c in _RES.all_coeffs()]

def crit_points(a):
    """all critical points via the resultant (computed symbolically once), then Newton polishing."""
    ac = [complex(x) for x in a]
    roots = np.roots([c(*ac) for c in _RCOEF])
    pts = []
    for r in roots:
        if abs(r) < 1e-9:
            continue
        cand = np.roots([ac[0] * r**2, ac[4] * r**2 - ac[1], -ac[3]])
        best = min(cand, key=lambda y: abs(ac[0] * r**2 * y**2 + ac[5] * r * y**2 - ac[2] * r - ac[3]))
        pts.append(newton(a, (r, best)))
    out = []
    for p in pts:
        if all(abs(p[0] - q[0]) + abs(p[1] - q[1]) > 1e-6 for q in out) and np.max(np.abs(grad(a, p))) < 1e-9:
            out.append(p)
    return out

def grad(a, y):
    y1, y2 = y
    return np.array([sum(a[k] * V[k][i] * y1**V[k][0] * y2**V[k][1] for k in range(6)) for i in (0, 1)])

def newton(a, y, it=60):
    u = np.array([np.log(y[0]), np.log(y[1])], dtype=complex)
    for _ in range(it):
        e = np.exp(u)
        F = np.array([sum(a[k] * V[k][i] * e[0]**V[k][0] * e[1]**V[k][1] for k in range(6)) for i in (0, 1)])
        J = np.array([[sum(a[k] * V[k][i] * V[k][j] * e[0]**V[k][0] * e[1]**V[k][1] for k in range(6)) for j in (0, 1)] for i in (0, 1)])
        du = np.linalg.solve(J, -F); u = u + du
        if np.max(np.abs(du)) < 1e-14:
            break
    return (np.exp(u[0]), np.exp(u[1]))

def W(a, y):
    return sum(a[k] * y[0]**V[k][0] * y[1]**V[k][1] for k in range(6))

def hessdet(a, y):
    e = y
    J = np.array([[sum(a[k] * V[k][i] * V[k][j] * e[0]**V[k][0] * e[1]**V[k][1] for k in range(6)) for j in (0, 1)] for i in (0, 1)])
    return np.linalg.det(J)

# ---------- Artin action of B_n on the free group F_n (faithful): words are lists of nonzero ints (+i generator, -i inverse)
def reduce(w):
    out = []
    for x in w:
        if out and out[-1] == -x:
            out.pop()
        else:
            out.append(x)
    return out
def inv(w):
    return [-x for x in reversed(w)]
def apply_sigma(images, i, s):
    """images: list of words, image of x_1..x_n under the current automorphism; compose with sigma_i^s (i 1-based)."""
    n = len(images)
    def sub(word, img):
        out = []
        for x in word:
            out += img[abs(x) - 1] if x > 0 else inv(img[abs(x) - 1])
        return reduce(out)
    gen = [[k + 1] for k in range(n)]
    if s == 1:      # x_i -> x_i x_{i+1} x_i^-1, x_{i+1} -> x_i
        g = list(gen); g[i - 1] = [i, i + 1, -i]; g[i] = [i]
    else:           # inverse: x_i -> x_{i+1}, x_{i+1} -> x_{i+1}^-1 x_i x_{i+1}
        g = list(gen); g[i - 1] = [i + 1]; g[i] = [-(i + 1), i, i + 1]
    # new automorphism = old o sigma: x -> old(sigma(x))
    return [sub(g[k], images) for k in range(n)]
def is_identity(images):
    return all(images[k] == [k + 1] for k in range(len(images)))

from scipy.optimize import linear_sum_assignment
def _match(prev, new):
    """optimal assignment in log coordinates; returns reordered new and the ratio (max displacement / half min separation)."""
    lp = np.array([[np.log(p[0]), np.log(p[1])] for p in prev]); ln = np.array([[np.log(p[0]), np.log(p[1])] for p in new])
    def d(x, y):
        dd = x - y; dd = dd - 2j * np.pi * np.round(dd.imag / (2 * np.pi)); return np.abs(dd).sum()
    C = np.array([[d(lp[i], ln[j]) for j in range(len(new))] for i in range(len(prev))])
    r, c = linear_sum_assignment(C)
    disp = max(C[i, c[i]] for i in range(len(prev)))
    sep = min(d(ln[i], ln[j]) for i in range(len(new)) for j in range(i + 1, len(new)))
    return [new[c[i]] for i in range(len(prev))], disp / (0.5 * sep), sep

def track(path, a_of, start_pts, steps_per_seg=40):
    """recompute all critical points at each step and match them to the previous ones; refine the step until the match is
    unambiguous (max displacement < 0.5 of half the min separation)."""
    pts = list(start_pts)
    vals_hist = [np.array([W(a_of(path[0]), p) for p in pts])]
    minsep_pts, minsep_vals, minhess, worst = 1e9, 1e9, 1e9, 0.0
    for s in range(len(path) - 1):
        t0, dt = 0.0, 1.0 / steps_per_seg
        while t0 < 1.0 - 1e-15:
            t1 = min(1.0, t0 + dt)
            m = tuple((1 - t1) * np.array(path[s]) + t1 * np.array(path[s + 1]))
            a = a_of(m)
            new = crit_points(a)
            if len(new) != 6:
                raise RuntimeError("lost a critical point")
            cand, ratio, sep = _match(pts, new)
            if ratio > 0.5 and dt > 1e-7:
                dt /= 2; continue
            pts = cand; t0 = t1; worst = max(worst, ratio)
            vals = np.array([W(a, p) for p in pts])
            minsep_pts = min(minsep_pts, sep)
            minsep_vals = min(minsep_vals, min(abs(vals[i] - vals[j]) for i in range(6) for j in range(i + 1, 6)))
            minhess = min(minhess, min(abs(hessdet(a, p)) for p in pts))
            vals_hist.append(vals)
            if ratio < 0.1:
                dt = min(dt * 1.5, 1.0 / steps_per_seg)
    return pts, vals_hist, (minsep_pts, minsep_vals, minhess, worst)

def word_of(vals_hist, theta=THETA):
    """Stokes letters from the order of Re(e^{i theta} z); refine by requiring at most one adjacent swap per step."""
    rot = np.exp(1j * theta)
    order = list(np.argsort((rot * vals_hist[0]).real))
    images = [[k + 1] for k in range(6)]
    letters = []
    for vals in vals_hist[1:]:
        proj = (rot * vals).real
        new = list(np.argsort(proj))
        # bubble the old order into the new one by adjacent swaps (each swap = one Stokes event)
        cur = list(order)
        changed = True
        while changed:
            changed = False
            for pos in range(5):
                if proj[cur[pos]] > proj[cur[pos + 1]]:
                    lo, hi = cur[pos], cur[pos + 1]
                    s = 1 if (rot * (vals[lo] - vals[hi])).imag > 0 else -1
                    letters.append((pos + 1, s))
                    images = apply_sigma(images, pos + 1, s)
                    cur[pos], cur[pos + 1] = cur[pos + 1], cur[pos]
                    changed = True
        order = cur
    return letters, images, order

# ---------------- choose a chamber: f1 < 1/2 and g1 < g2 < g3 (cut by the collision walls); check Lefschetz along loops
def in_chamber(m, eps=0.02):
    f1, g1, g2 = m; g3 = 1 - g1 - g2
    return eps < f1 < 0.5 - eps and eps < g1 < g2 - eps and g2 < g3 - eps

def nreal(a, pts):
    return sum(1 for p in pts if abs(p[0].imag) < 1e-9 * max(1, abs(p[0])) and abs(p[1].imag) < 1e-9 * max(1, abs(p[1])))

def region_track(path):
    """track along path; also record the real-critical-point count at every step"""
    P = crit_points(coeffs(path[0]))
    pts, vh, seps = track(path, coeffs, P, steps_per_seg=60)
    counts = set()
    for k in range(len(path) - 1):
        for t in np.linspace(0, 1, 13):
            m = tuple((1 - t) * np.array(path[k]) + t * np.array(path[k + 1]))
            a = coeffs(m); counts.add(nreal(a, crit_points(a)))
    return P, pts, vh, seps, counts

def loop(center, radius, u, v, n=24):
    return [tuple(np.array(center) + radius * (math.cos(2 * math.pi * k / n) * u + math.sin(2 * math.pi * k / n) * v)) for k in range(n + 1)]
def rand_plane():
    u = np.random.randn(3); u /= np.linalg.norm(u)
    v = np.random.randn(3); v -= v.dot(u) * u; v /= np.linalg.norm(v)
    return u, v

# Selection rule (fixed before this run, after dev runs 2-3 found the fold surface inside the order-tie cell): a loop counts for a
# region only if every sampled point has the same number of real critical points (4 or 6) and the loop stays Lefschetz
# (point separation > 1e-3, value separation > 1e-6, |Hessian| > 1e-8, matching ratio <= 0.5). Loops that fail are reported.
results = {4: [], 6: []}; rejected = []
attempts = 0
while (len(results[4]) < 10 or len(results[6]) < 5) and attempts < 400:
    attempts += 1
    c = (random.uniform(0.08, 0.46), random.uniform(0.06, 0.3), random.uniform(0.12, 0.45))
    if not in_chamber(c, 0.04):
        continue
    u, v = rand_plane(); r = random.uniform(0.015, 0.06)
    lp = loop(c, r, u, v)
    if not all(in_chamber(m) for m in lp):
        continue
    try:
        P, pts, vh, seps, counts = region_track(lp)
    except Exception as e:
        rejected.append(("track", str(e))); continue
    lef = seps[0] > 1e-3 and seps[1] > 1e-6 and seps[2] > 1e-8 and seps[3] <= 0.5
    letters, images, order = word_of(vh)
    rec = dict(c=c, r=r, letters=len(letters), identity=is_identity(images), seps=seps, counts=sorted(counts),
               returned=all(min(abs(p[0] - q[0]) + abs(p[1] - q[1]) for q in P) < 1e-8 for p in pts))
    if lef and len(counts) == 1 and next(iter(counts)) in results and len(results[next(iter(counts))]) < (10 if next(iter(counts)) == 4 else 5):
        results[next(iter(counts))].append(rec)
    elif not (lef and len(counts) == 1):
        rejected.append(("crosses fold or near-degenerate", rec))
allres = results[4] + results[6]
scan = {}
for f1 in np.linspace(0.05, 0.45, 9):
    for g1 in np.linspace(0.05, 0.3, 8):
        for g2 in np.linspace(0.1, 0.45, 8):
            m = (f1, g1, g2)
            if in_chamber(m, 0.02):
                a_ = coeffs(m); P_ = crit_points(a_)
                if len(P_) == 6:
                    scan[nreal(a_, P_)] = scan.get(nreal(a_, P_), 0) + 1
check("BD1", sorted(scan) == [4, 6] and len(results[4]) >= 10 and len(results[6]) >= 5 and all(x["returned"] for x in allres),
      f"the order-tie cell f1 < 1/2, g1 < g2 < g3 contains a fold surface: a grid scan finds {scan.get(4, 0)} points with 4 real critical points and "
      f"{scan.get(6, 0)} with 6, so the cell splits into two Lefschetz regions. Accepted loops: {len(results[4])} in the 4-real region and {len(results[6])} in the 6-real region, all Lefschetz "
      f"(min separations: points {min(x['seps'][0] for x in allres):.2e}, values {min(x['seps'][1] for x in allres):.2e}, |Hessian| "
      f"{min(x['seps'][2] for x in allres):.2e}; worst matching ratio {max(x['seps'][3] for x in allres):.2f}); every loop returns the critical points "
      f"to themselves. {len(rejected)} candidate loops crossed the fold or came near it and are reported, not used")
n_letters = sum(x["letters"] for x in allres)
check("BD2", all(x["identity"] for x in allres) and n_letters > 0,
      f"along the accepted loops {n_letters} Stokes letters occur in total (loops with letters: {sum(1 for x in allres if x['letters'])}), and every "
      "loop's word acts as the identity on F_6 (Artin action, faithful): trivial monodromy of straight-path bases on every sampled loop of both regions")
fold_words = [(x[1]["letters"], x[1]["identity"]) for x in rejected if isinstance(x[1], dict)]

# ---------------- path independence between two margin points along two different routes in one region
def find_pair():
    for _ in range(300):
        m1 = (random.uniform(0.08, 0.44), random.uniform(0.06, 0.28), random.uniform(0.15, 0.42))
        d = np.random.randn(3); d = 0.12 * d / np.linalg.norm(d)
        m2 = tuple(np.array(m1) + d)
        w1 = (m1[0], m2[1], m2[2]); w2 = (m2[0], m1[1], m1[2])
        if all(in_chamber(x) for x in (m1, m2, w1, w2)):
            yield m1, m2, w1, w2
routes = None
for m1, m2, w1, w2 in find_pair():
    rr = []
    for w in (w1, w2):
        try:
            P, pts, vh, seps, counts = region_track([m1, w, m2])
        except Exception:
            rr = None; break
        letters, images, order = word_of(vh)
        rr.append((images, order, len(letters), seps, counts))
    if rr and all(len(x[4]) == 1 for x in rr) and rr[0][4] == rr[1][4] and all(x[3][1] > 1e-6 and x[3][3] <= 0.5 for x in rr) and (rr[0][2] + rr[1][2]) > 0:
        routes = (m1, m2, rr); break
same = routes is not None and routes[2][0][0] == routes[2][1][0] and routes[2][0][1] == routes[2][1][1]
check("BD3", same,
      f"two different routes between m1 = {tuple(round(float(x), 3) for x in routes[0])} and m2 = {tuple(round(float(x), 3) for x in routes[1])} inside one region "
      f"({routes[2][0][2]} and {routes[2][1][2]} Stokes letters) give the same braid on F_6 and the same final order: the comparison of straight-path "
      "bases depends only on the end points" if routes else "no admissible pair of routes found")

# ---------------- positive control: a complex phase loop on one coefficient (Study 70) is detected
ctrl = []
for k in (0, 1):
    a_of = lambda th, k=k: coeffs((0.3, 0.2, 0.35), (k, th[0]))
    pathc = [(t,) for t in np.linspace(0, 2 * math.pi, 9)]
    P0 = crit_points(coeffs((0.3, 0.2, 0.35)))
    pts, vh, seps = track(pathc, a_of, P0, steps_per_seg=200)
    letters, images, order = word_of(vh)
    ctrl.append((len(letters), is_identity(images)))
check("BD4", all(not idn for _, idn in ctrl),
      f"positive control: a full phase loop e^(i theta) on coefficient a_k (k = 0, 1) gives {[c[0] for c in ctrl]} Stokes letters and a braid that is NOT the "
      "identity on F_6, so the test detects monodromy where it exists (complex coefficient loops, Study 70)")

json.dump({"accepted": allres, "rejected_fold_words": fold_words},
          open(__file__.replace(".py", "_loops.json"), "w"), default=str, indent=1)
with open(__file__.replace(".py", "_output.txt"), "w") as fh:
    fh.write("\n".join(log) + "\n")
