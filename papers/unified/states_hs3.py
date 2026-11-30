"""The 42 registered states of Studies 45-83 (positive real coefficients), loaded exactly as in study84b_lemmas/hs_l1.py."""
import os, glob, math, pickle
from fractions import Fraction
import numpy as np
ENG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CELL = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
GQ = [Fraction(1, 5), Fraction(7, 20), Fraction(9, 20)]; FQ0 = [Fraction(3, 10), Fraction(7, 10)]; FS = [1, -1]
def a_of_t(t, L=20.0): return np.array([math.exp(-L * float((FQ0[i] + FS[i] * Fraction(t)) * GQ[j])) for i, j in CELL])
def load_states():
    states = [("base_t-0.1", a_of_t("-0.1"))]
    ts = sorted({os.path.basename(p)[1:] for d in ("study81_wall", "study82_path") for p in glob.glob(os.path.join(ENG, d, "t*")) if os.path.isdir(p)})
    states += [(f"s81/82_t{t}", a_of_t(t)) for t in ts]
    for p in sorted(glob.glob(os.path.join(ENG, "study83_seed", "states", "*.pkl"))):
        states.append(("s83_" + os.path.basename(p)[:-4], np.array(pickle.load(open(p, "rb"))["a"], float)))
    return states
