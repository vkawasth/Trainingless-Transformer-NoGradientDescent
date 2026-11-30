#!/usr/bin/env python3
"""Study 99 geometry: the P2 mirror W = a1 x + a2 y + a3 / (x y), its critical points (exact), the Zhou lines at arg s0, faces."""
import numpy as np
TWO_PI = 2 * np.pi
A = (1.0, 1.3, 0.7)                                  # positive, generic (no Z/3 symmetry)
V = [(1, 0), (0, 1), (-1, -1)]                       # exponents = the rays of the P2 fan used in Study 97's calibration
PHI = 0.3; R = 480.0; S0 = R * np.exp(1j * PHI)     # the same base direction and radius as Studies 75 and 98
def critical():
    """a1 x = a2 y = a3/(x y) = c with c^3 = a1 a2 a3; W = 3 c; returns [(u0, value)] for c = |c| w^k"""
    c0 = np.prod(A) ** (1 / 3); out = []
    for k in range(3):
        c = c0 * np.exp(2j * np.pi * k / 3); x, y = c / A[0], c / A[1]; out.append((np.log(np.array([x, y], complex)), 3 * c))
    return out
def line_distance(pts):
    """distance to the nearest of the three lines <v_k, theta> = PHI (mod 2 pi)"""
    best = np.full(len(pts), np.inf)
    for r in np.array(V, float):
        off = (pts @ r - PHI + np.pi) % TWO_PI - np.pi; best = np.minimum(best, np.abs(off) / np.linalg.norm(r))
    return best
def big_face(pts):
    return np.where(pts.sum(1) < TWO_PI, "lower", "upper")
