#!/usr/bin/env python3
"""Study 100 geometry: dP6 data (Study 45/51 via check_cat51), the ladder, stop lines, compact-edge (kagome) lines, faces."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "study99_p2sign"))
import check_cat51 as c
from transport99 import LG
TWO_PI = 2 * np.pi
V = np.array(c.V, float); PHI = 0.3
LADDER = [480.0, 1500.0, 4800.0, 15000.0, 48000.0]
def lg_at(R):
    return LG(c.a, c.V, R * np.exp(1j * PHI))
def stop_distance(pts):
    best = np.full(len(pts), np.inf)
    for r in V:
        off = (pts @ r - PHI + np.pi) % TWO_PI - np.pi; best = np.minimum(best, np.abs(off) / np.linalg.norm(r))
    return best
def kagome_distance(pts):
    """distance to the compact-edge lines <v_k - v_{k+1}, theta> = pi; for dP6 these are theta1 = pi, theta2 = pi, theta1 + theta2 = pi"""
    best = np.full(len(pts), np.inf)
    for r in ((1, 0), (0, 1), (1, 1)):
        r = np.array(r, float); off = (pts @ r - np.pi + np.pi) % TWO_PI - np.pi; best = np.minimum(best, np.abs(off) / np.linalg.norm(r))
    return best
def big_face(pts):
    return np.where(pts.sum(1) < TWO_PI, "lower", "upper")
