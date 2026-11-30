#!/usr/bin/env python3
"""Study 98 core: where the actual thimbles sit on the torus.

A thimble L_i (a disk) of the 2x3 potential lies in (C*)^2 = T*T^2 with base T^2 = Arg. Its pairing with the cotangent fibre
{Arg z = theta} has Euler characteristic +- deg(Arg|L_i over theta), the signed number of points of L_i with argument theta. For a
disk, the degree over a point not on Arg(boundary) is the winding number of Arg(boundary) around it, after lifting Arg|L_i to R^2
(possible because L_i is simply connected). The boundary is the vanishing cycle V_i in the base fibre W = s0, built in Study 75
(transport75.pkl, log coordinates u = (log y1, log y2), so Arg = Im u). On T^2 the degree is the sum over lattice translates.
"""
import os, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
TP = os.path.join(HERE, "..", "study75_cat", "transport75.pkl")
ORDER_NOTE = "positions p = 0..5 of transport75.pkl are the thimbles V_1..V_6 of Study 75 (thimble i -> F_i)"
TWO_PI = 2 * np.pi
RAYS = np.array([(1, 1), (-1, 0), (0, -1), (-1, -1), (1, 0), (0, 1)], float)   # exponents of W (Study 45/75 V)
THETA0 = 0.3                                                                      # arg s0 = 0.3: every coefficient phase gives Theta = 0.3

def winding(loop, pts):
    """winding numbers of a closed polygon loop (n x 2, last point joined to first) around each point of pts (m x 2)"""
    d = loop[None, :, :] - pts[:, None, :]
    ang = np.arctan2(d[..., 1], d[..., 0])
    da = np.diff(np.concatenate([ang, ang[:, :1]], 1), axis=1)
    da = (da + np.pi) % TWO_PI - np.pi
    return np.rint(da.sum(1) / TWO_PI).astype(int)

def lifted_arg_loop(u):
    """continuous lift to R^2 of Arg along a closed loop of log coordinates; returns (loop, total winding in each coordinate)"""
    a = np.unwrap(u.imag, axis=0)
    w = (a[-1] - a[0]) / TWO_PI
    return a, w

def torus_degree(loop, pts):
    """degree of the lifted disk map over points of T^2 = R^2 / 2 pi Z^2: sum of windings around all translates"""
    lo, hi = loop.min(0), loop.max(0)
    deg = np.zeros(len(pts), int)
    mx = range(int(np.floor((lo[0] - pts[:, 0].max()) / TWO_PI)) - 1, int(np.ceil((hi[0] - pts[:, 0].min()) / TWO_PI)) + 2)
    my = range(int(np.floor((lo[1] - pts[:, 1].max()) / TWO_PI)) - 1, int(np.ceil((hi[1] - pts[:, 1].min()) / TWO_PI)) + 2)
    for i in mx:
        for j in my:
            deg += winding(loop, pts + TWO_PI * np.array([i, j]))
    return deg

def line_distance(pts):
    """distance (in the flat torus metric, radians) from each point to the nearest of the six lines <rho, theta> = Theta0 mod 2 pi"""
    best = np.full(len(pts), np.inf)
    for r in RAYS:
        val = pts @ r - THETA0
        off = (val + np.pi) % TWO_PI - np.pi
        best = np.minimum(best, np.abs(off) / np.linalg.norm(r))
    return best

def big_face(pts):
    """'lower' if theta1 + theta2 < 2 pi (theta in [0, 2 pi)^2), else 'upper' (the two faces of the FLTZ model at Theta = 0)"""
    return np.where(pts.sum(1) < TWO_PI, "lower", "upper")
