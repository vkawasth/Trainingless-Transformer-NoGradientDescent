#!/usr/bin/env python3
"""Study 97 core: a finite, exact model of the wrapped side for the 2x3 potential (toric dP6).

GPS: W(T*T^2, Lambda^infty) ~ Sh_Lambda(T^2)^op (microlocal sheaves on the skeleton); for the FLTZ skeleton Lambda_Sigma of a complete
toric surface whose rays come in opposite pairs (dP6, P1xP1) the skeleton is the full conormal of the stratification of T^2 by the
circles <rho, theta> = 0 (2-cones cover N_R at the origin; opposite rays give both conormal directions), so Sh_Lambda = sheaves
constructible for that stratification. We refine it to a simplicial complex K_N of T^2 = M_R/M (grid 1/N with lines x, y, x + y
const), so constructible sheaves = representations of the face poset (stalk maps from a face to its cofaces).

Objects (coherent-constructible correspondence, nonequivariant; FLTZ, Treumann, Kuwagaki), with p: M_R -> T^2:
  nef O(D), polytope P_D = {m : <m, v_r> >= -a_r}:      kappa O(D) = p_! C_{relint P_D} [dim P_D]
  anti-nef O(-D), D nef:                              kappa O(-D) = Verdier dual = p_! C_{sigma * P_D}  (closed, shift 0)
The sign sigma = +-1 of the closed polytope relative to the open one is fixed by calibration on P2 and P1xP1 (not on dP6).
Torsion O_E(-1) = cone(O(-H) -> O(E - H)) for E a (-1)-curve (0 -> O(-H) -> O(E-H) -> O_E(-1) -> 0).

Ext over the incidence algebra of the face poset: the relative bar complex C^n(F, G) = prod_{c0 < ... < cn} Hom(F(c0), G(cn)),
(d phi)(c0..c_{n+1}) = G(c_n c_{n+1}) phi(c0..c_n) + sum_{i=1}^{n} (-1)^i phi(..^c_i..) + (-1)^{n+1} phi(c1..c_{n+1}) F(c0 c1);
Yoneda product = cup product (phi u psi)(c0..c_{p+q}) = psi(c_p..c_{p+q}) phi(c0..c_p). Arithmetic is exact over GF(p) for two
primes (all structure constants are 0, +-1); ranks agreeing for both primes are reported.
"""
import itertools
import numpy as np

# ---------------------------------------------------------------- linear algebra over GF(p)
class GF:
    def __init__(self, p):
        self.p = p
    def red(self, A):
        return np.mod(np.asarray(A, dtype=np.int64), self.p)
    def rref(self, A):
        """returns (R, pivots) of A mod p"""
        p = self.p; A = self.red(A).copy(); r = 0; piv = []
        rows, cols = A.shape
        for c in range(cols):
            if r >= rows:
                break
            nz = np.nonzero(A[r:, c])[0]
            if len(nz) == 0:
                continue
            k = r + nz[0]
            if k != r:
                A[[r, k]] = A[[k, r]]
            inv = pow(int(A[r, c]), p - 2, p)
            A[r] = (A[r] * inv) % p
            others = np.nonzero(A[:, c])[0]
            for o in others:
                if o != r:
                    A[o] = (A[o] - A[o, c] * A[r]) % p
            piv.append(c); r += 1
        return A[:r], piv
    def rank(self, A):
        if A.size == 0:
            return 0
        return len(self.rref(A)[1])
    def null(self, A):
        """basis of the right kernel, as columns"""
        rows, cols = A.shape
        if cols == 0:
            return np.zeros((0, 0), np.int64)
        if rows == 0:
            return np.eye(cols, dtype=np.int64)
        R, piv = self.rref(A)
        free = [c for c in range(cols) if c not in piv]
        N = np.zeros((cols, len(free)), np.int64)
        for k, f in enumerate(free):
            N[f, k] = 1
            for i, pc in enumerate(piv):
                N[pc, k] = (-R[i, f]) % self.p
        return N
    def mul(self, A, B):
        return np.mod(np.asarray(A, np.int64) @ np.asarray(B, np.int64), self.p)
    def solve(self, A, b):
        """one solution x of A x = b (columns) or None"""
        M = np.concatenate([self.red(A), self.red(b).reshape(-1, 1)], 1)
        R, piv = self.rref(M)
        if A.shape[1] in piv:
            return None
        x = np.zeros(A.shape[1], np.int64)
        for i, pc in enumerate(piv):
            x[pc] = R[i, -1]
        return x

# ---------------------------------------------------------------- the cell complex of T^2 and its planar cover
TYPES = ("v", "h", "u", "d", "L", "U")         # vertex, horizontal edge, vertical edge, anti-diagonal edge, lower / upper triangle
DIM = dict(v=0, h=1, u=1, d=1, L=2, U=2)
def planar_faces(c):
    """proper faces (all dimensions) of a planar cell (type, i, j) in grid units"""
    t, i, j = c
    V = lambda a, b: ("v", a, b)
    if t == "v":
        return []
    if t == "h":
        return [V(i, j), V(i + 1, j)]
    if t == "u":
        return [V(i, j), V(i, j + 1)]
    if t == "d":
        return [V(i + 1, j), V(i, j + 1)]
    if t == "L":
        return [("h", i, j), ("u", i, j), ("d", i, j), V(i, j), V(i + 1, j), V(i, j + 1)]
    if t == "U":
        return [("h", i, j + 1), ("u", i + 1, j), ("d", i, j), V(i + 1, j), V(i, j + 1), V(i + 1, j + 1)]
def barycenter(c):
    t, i, j = c
    pts = [(i, j)] if t == "v" else [(f[1], f[2]) for f in planar_faces(c) if f[0] == "v"]
    return np.mean(np.array(pts, float), 0)

class Torus:
    def __init__(self, N):
        self.N = N
        self.cells = [(t, i, j) for t in TYPES for i in range(N) for j in range(N)]
        self.idx = {c: k for k, c in enumerate(self.cells)}
        self.dim = np.array([DIM[c[0]] for c in self.cells])
        # strict order: face relation; and for each (face, coface) pair the planar offset of the coface relative to a lift of the face
        self.less = {}                                    # (a, b) -> (di, dj): if face a lifts to (ta, i, j) then b lifts to (tb, i + di, j + dj)
        for b in self.cells:
            for f in planar_faces(b):
                a = self.red(f)
                key = (self.idx[a], self.idx[b])
                off = (b[1] - f[1], b[2] - f[2])
                assert key not in self.less or self.less[key] == off, "complex not simplicial at this N"
                self.less[key] = off
        n = len(self.cells)
        self.up = {a: sorted(b for (x, b) in self.less if x == a) for a in range(n)}
        self.chains = {0: [(a,) for a in range(n)]}
        self.chains[1] = sorted(self.less)
        self.chains[2] = [(a, b, c) for (a, b) in self.chains[1] for c in self.up[b]]
        self.chains[3] = []
    def red(self, c):
        return (c[0], c[1] % self.N, c[2] % self.N)

# ---------------------------------------------------------------- representations
class Rep:
    """dims[c] and maps[(a, b)] (matrix dims[b] x dims[a]) for every a < b"""
    def __init__(self, T, dims, maps):
        self.T, self.dims, self.maps = T, dims, maps
    def check(self, gf):
        for (a, b, c) in self.T.chains[2]:
            lhs = gf.mul(self.maps[(b, c)], self.maps[(a, b)]); rhs = gf.red(self.maps[(a, c)])
            if not np.array_equal(lhs, rhs):
                return False
        return True

def push_constant(T, member):
    """p_! C_S for a locally closed union S of open planar cells; member(planar cell) -> bool. Stalk at a torus cell = lifts in S."""
    N = T.N; R = 6 * N
    lifts = {k: [] for k in range(len(T.cells))}
    for t in TYPES:
        for i in range(-R, R):
            for j in range(-R, R):
                c = (t, i, j)
                if member(c):
                    lifts[T.idx[T.red(c)]].append(c)
    dims = np.array([len(lifts[k]) for k in range(len(T.cells))])
    pos = {k: {c: n for n, c in enumerate(lifts[k])} for k in lifts}
    maps = {}
    for (a, b), (di, dj) in T.less.items():
        M = np.zeros((dims[b], dims[a]), np.int64)
        for n, c in enumerate(lifts[a]):
            cb = (T.cells[b][0], c[1] + di, c[2] + dj)
            if cb in pos[b]:
                M[pos[b][cb], n] = 1
        maps[(a, b)] = M
    return Rep(T, dims, maps)

def constant(T):
    n = len(T.cells)
    return Rep(T, np.ones(n, int), {k: np.ones((1, 1), np.int64) for k in T.less})
def skyscraper(T, cell):
    n = len(T.cells); dims = np.zeros(n, int); dims[cell] = 1
    return Rep(T, dims, {k: np.zeros((dims[k[1]], dims[k[0]]), np.int64) for k in T.less})

# ---------------------------------------------------------------- polytopes and the line-bundle sheaves
class Polytope:
    def __init__(self, rays, a):
        self.rays = np.array(rays, float); self.a = np.array(a, float)
        vs = []
        for r, s in itertools.combinations(range(len(rays)), 2):
            A = self.rays[[r, s]]
            if abs(np.linalg.det(A)) < 1e-12:
                continue
            x = np.linalg.solve(A, -self.a[[r, s]])
            if np.all(self.rays @ x >= -self.a - 1e-9):
                vs.append(tuple(np.round(x, 9)))
        self.verts = np.array(sorted(set(vs)))
        assert len(self.verts), "empty polytope"
        V = self.verts - self.verts[0]
        self.dim = int(np.linalg.matrix_rank(V, tol=1e-9)) if len(V) > 1 else 0
        self.implicit = [r for r in range(len(rays)) if np.all(np.abs(self.verts @ self.rays[r] + self.a[r]) < 1e-9)]
    def closed(self, x):
        return bool(np.all(self.rays @ x >= -self.a - 1e-9))
    def relint(self, x):
        val = self.rays @ x + self.a
        for r in range(len(self.a)):
            if r in self.implicit:
                if abs(val[r]) > 1e-9:
                    return False
            elif val[r] <= 1e-9:
                return False
        return True

def kappa_nef(T, rays, a):
    """(rep, shift) of kappa O(D), D = sum a_r D_r nef"""
    P = Polytope(rays, a)
    rep = push_constant(T, lambda c: P.relint(barycenter(c) / T.N))
    return rep, P.dim
def kappa_antinef(T, rays, a, sigma):
    """(rep, shift) of kappa O(-D), D = sum a_r D_r nef: closed polytope sigma * P_D, shift 0"""
    P = Polytope(rays, a)
    rep = push_constant(T, lambda c: P.closed(sigma * barycenter(c) / T.N))
    return rep, 0

# ---------------------------------------------------------------- the Ext complex, cohomology and cup product
class Hom:
    """cochain complex C^n(F, G), n = 0, 1, 2, its cohomology bases (representatives) and coordinates"""
    def __init__(self, F, G, gf):
        self.F, self.G, self.gf = F, G, gf
        T = F.T; self.T = T
        self.blocks = {}
        for n in (0, 1, 2):
            off = 0; bl = {}
            for ch in T.chains[n]:
                sz = G.dims[ch[-1]] * F.dims[ch[0]]
                if sz:
                    bl[ch] = (off, G.dims[ch[-1]], F.dims[ch[0]]); off += sz
            self.blocks[n] = (bl, off)
        self.d = {n: self._diff(n) for n in (0, 1)}
        self._cohom()
    def _get(self, vec, n, ch):
        bl, _ = self.blocks[n]
        if ch not in bl:
            return np.zeros((self.G.dims[ch[-1]], self.F.dims[ch[0]]), np.int64)
        o, r, c = bl[ch]
        return vec[o:o + r * c].reshape(r, c)
    def _diff(self, n):
        bl0, s0 = self.blocks[n]; bl1, s1 = self.blocks[n + 1]
        D = np.zeros((s1, s0), np.int64)
        F, G, T = self.F, self.G, self.T
        for ch, (o1, r1, c1) in bl1.items():
            # terms of (d phi)(ch), ch = (c0, ..., c_{n+1})
            terms = []
            terms.append((ch[:-1], 1, G.maps[(ch[-2], ch[-1])], None))                 # G(c_n c_{n+1}) phi(c0..c_n)
            for i in range(1, n + 1):
                terms.append((ch[:i] + ch[i + 1:], (-1) ** i, None, None))
            terms.append((ch[1:], (-1) ** (n + 1), None, F.maps[(ch[0], ch[1])]))     # phi(c1..) F(c0 c1)
            for sub, sgn, Lm, Rm in terms:
                if sub not in bl0:
                    continue
                o0, r0, c0_ = bl0[sub]
                # vec(L X R) = (R^T kron L) vec(X) for row-major: vec_r(L X R) = (L kron R^T) vec_r(X)
                Lm_ = Lm if Lm is not None else np.eye(r0, dtype=np.int64)
                Rm_ = Rm if Rm is not None else np.eye(c0_, dtype=np.int64)
                K = np.kron(Lm_, Rm_.T) * sgn
                D[o1:o1 + r1 * c1, o0:o0 + r0 * c0_] += K
        return self.gf.red(D)
    def _cohom(self):
        gf = self.gf; self.reps = {}; self.basisZB = {}
        sizes = {n: self.blocks[n][1] for n in (0, 1, 2)}
        for n in (0, 1, 2):
            Z = gf.null(self.d[n]) if n < 2 else np.eye(sizes[2], dtype=np.int64)
            if n < 2 and self.d[n].shape[0] == 0:
                Z = np.eye(sizes[n], dtype=np.int64)
            B = self.d[n - 1] if n > 0 else np.zeros((sizes[n], 0), np.int64)
            rB = gf.rank(B) if B.size else 0
            # representatives: greedy extension of im B to ker d inside C^n
            cur = B.copy() if B.size else np.zeros((sizes[n], 0), np.int64); reps = []
            r = rB
            for k in range(Z.shape[1]):
                trial = np.concatenate([cur, Z[:, k:k + 1]], 1)
                rt = gf.rank(trial)
                if rt > r:
                    cur, r = trial, rt; reps.append(Z[:, k])
            self.reps[n] = np.array(reps, np.int64).T if reps else np.zeros((sizes[n], 0), np.int64)
            self.basisZB[n] = (B if B.size else np.zeros((sizes[n], 0), np.int64))
    def dims(self):
        return [self.reps[n].shape[1] for n in (0, 1, 2)]
    def coords(self, n, z):
        """coordinates of a cocycle z of degree n in the representative basis"""
        A = np.concatenate([self.reps[n], self.basisZB[n]], 1)
        x = self.gf.solve(A, z)
        assert x is not None, "not a cocycle"
        return x[: self.reps[n].shape[1]]

def cup(h1, n1, x, h2, n2, y, h3):
    """cup of a degree-n1 cochain x in C(F,G) (h1) with degree-n2 cochain y in C(G,H) (h2), as a cochain of C(F,H) (h3)"""
    n = n1 + n2; T = h1.T; gf = h1.gf
    bl, size = h3.blocks[n]; out = np.zeros(size, np.int64)
    for ch, (o, r, c) in bl.items():
        X = h1._get(x, n1, ch[: n1 + 1]); Y = h2._get(y, n2, ch[n1:])
        out[o:o + r * c] = gf.mul(Y, X).reshape(-1)
    return gf.red(out)

# ---------------------------------------------------------------- the coherent side (reference): toric line-bundle cohomology
def toric_coh(rays_cyc, a, box=12):
    """(h0, h1, h2) of O(sum a_r D_r) on a complete toric surface, rays in cyclic order (reduced cohomology of the negative set)"""
    V = np.array(rays_cyc); n = len(V); h = [0, 0, 0]
    for m in itertools.product(range(-box, box + 1), repeat=2):
        S = [r for r in range(n) if V[r] @ np.array(m) < -a[r]]
        if not S:
            h[0] += 1
        elif len(S) == n:
            h[2] += 1
        else:
            arcs = sum(1 for r in S if (r - 1) % n not in S); h[1] += arcs - 1
    return h

def ext_shifted(F, G, gf):
    """F = (rep, s), G = (rep, t) meaning rep[s], rep[t]: graded dims {d: dim Hom^d(F, G)}, d = n - t + s for Ext^n(repF, repG)"""
    (A, s), (B, t) = F, G
    h = Hom(A, B, gf); dm = h.dims()
    return {n - t + s: x for n, x in enumerate(dm) if x}, h

def torsion_cone(A, B, gf):
    """O_E(-1) = Cone(f: A -> B) for the unique (up to scalar) nonzero degree-0 map f; A, B reps (shift 0).
    If f is surjective at every cell the cone is ker(f)[1]; returns (K, 1). Raises if Hom^0 is not 1-dimensional or f not onto."""
    h = Hom(A, B, gf)
    assert h.dims()[0] == 1, f"Hom^0 has dimension {h.dims()[0]}"
    f = h.reps[0][:, 0]; T = A.T
    fc = {c: h._get(f, 0, (c,)) for c in range(len(T.cells))}
    Kb = {}
    for c in range(len(T.cells)):
        M = fc[c]
        if B.dims[c]:
            assert gf.rank(M) == B.dims[c], "f not surjective: cone is not a shifted kernel"
        Kb[c] = gf.null(M) if A.dims[c] else np.zeros((0, 0), np.int64)
    dims = np.array([Kb[c].shape[1] for c in range(len(T.cells))])
    maps = {}
    for (a, b) in T.less:
        if dims[a] == 0 or dims[b] == 0:
            maps[(a, b)] = np.zeros((dims[b], dims[a]), np.int64); continue
        img = gf.mul(A.maps[(a, b)], Kb[a])                    # lands in ker f_b
        X = np.zeros((dims[b], dims[a]), np.int64)
        for k in range(dims[a]):
            x = gf.solve(Kb[b], img[:, k]); assert x is not None
            X[:, k] = x
        maps[(a, b)] = X
    K = Rep(T, dims, maps)
    assert K.check(gf)
    return K, 1

def intersection(rays_cyc):
    """intersection matrix of the toric divisors D_r of a smooth complete toric surface (rays in cyclic order)"""
    V = np.array(rays_cyc); n = len(V); I = np.zeros((n, n), int)
    for r in range(n):
        s = V[r - 1] + V[(r + 1) % n]
        b = s[0] // V[r][0] if V[r][0] else s[1] // V[r][1]
        assert np.array_equal(s, b * V[r]); I[r, r] = -b
        I[r, (r + 1) % n] = I[(r + 1) % n, r] = 1
    return I

def h_P1(d):
    return (max(d + 1, 0), max(-d - 1, 0))
def coherent_ext(rays_cyc, X, Y):
    """reference Ext dims {k: dim} on the coherent side for X, Y each ('line', a) or ('tors', r) meaning O_{D_r}(-1), D_r a (-1)-curve
    (Study 75 formulas: Ext^k(O(B), O_E(a)) = H^k(P1, O(a - B.E)); Ext^k(O_E(a), O(B)) = H^{2-k}(P1, O(a - 1 - B.E)))"""
    I = intersection(rays_cyc); n = len(rays_cyc)
    def dot(a, b): return int(np.array(a) @ I @ np.array(b))
    unit = lambda r: np.eye(n, dtype=int)[r]
    (tx, x), (ty, y) = X, Y
    if tx == "line" and ty == "line":
        h = toric_coh(rays_cyc, list(np.array(y) - np.array(x)))
    elif tx == "line" and ty == "tors":
        h0, h1 = h_P1(-1 - dot(x, unit(y))); h = [h0, h1, 0]
    elif tx == "tors" and ty == "line":
        h0, h1 = h_P1(-2 - dot(y, unit(x))); h = [0, h1, h0]
    else:
        h = [1, 0, 0] if x == y else ([0, 0, 0] if dot(unit(x), unit(y)) == 0 else None)
    return {k: v for k, v in enumerate(h) if v}

def stratum(T, k):
    """the stratum of the FLTZ stratification (origin, three circles x = 0, y = 0, x + y = 0, two open triangles) containing torus cell k"""
    N = T.N; c = T.cells[k]; b = barycenter(c) / N; x, y = b[0] % 1, b[1] % 1
    on = lambda z: abs(z - round(z)) < 1e-9
    cx, cy, cd = on(x), on(y), on(x + y)
    if cx and cy:
        return "origin"
    if cx:
        return "circle x"
    if cy:
        return "circle y"
    if cd:
        return "circle x+y"
    return "face <" if x + y < 1 else "face >"
def constructible(F, gf):
    """True iff every restriction map between two cells of the same stratum is an isomorphism"""
    T = F.T
    for (a, b) in T.less:
        if stratum(T, a) == stratum(T, b):
            if F.dims[a] != F.dims[b]:
                return False
            if F.dims[a] and gf.rank(F.maps[(a, b)]) != F.dims[a]:
                return False
    return True
