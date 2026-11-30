# Study 98 — Where the actual thimbles sit on the torus

Registered 2026-11-27, before any thimble degree was computed. Author: Vinay K Awasthi, Johns Hopkins University (vawasth1@jh.edu).
No data; exact topology on frozen numerical curves.

## Question
Study 97 placed the candidate objects F_i in the sheaf model of the wrapped category; it never touched the thimbles. Here the actual
thimbles L_1..L_6 of the 2x3 potential (built in Study 75: vanishing cycles in the base fibre W = s0, s0 = 480 e^{0.3 i}, stored in
transport75.pkl) are placed on the torus T^2 = Arg directly.

## Method (core98.py; frozen)
In (C*)^2 = T*T^2 the cotangent fibre at theta is {Arg z = theta}; it corepresents the stalk at theta (GPS). Its pairing with a
thimble has Euler characteristic +- the degree of Arg on the thimble over theta. The thimble is a disk; Arg lifts to R^2 on it, and
the degree over a point is the winding number of Arg(boundary) = Arg(V_i), summed over lattice translates. Evaluated on an 80 x 80
grid of T^2 (offset 0.02 rad); 'deep interior' = distance >= 0.5 rad from the six lines <rho, theta> = 0.3 (Zhou's circles for
arg s0 = 0.3). The two big faces are lower (theta1 + theta2 < 2 pi) and upper.

## Theorem audit (audit98.py, TH1-TH4 PASS, before registration)
TH1 degree = winding on test disks; TH2 the torus sum; TH3 the six vanishing cycles have Arg winding (0,0) (forced: they bound
disks); TH4 the prediction from Study 97 (results97.json): stalk Euler characteristics (lower, upper) of kappa(F_i) =
(-1,0), (-1,0), (1,0), (0,0), (0,0), (0,1), constant on each face (prediction98.json).

## Pinning check
Nothing computed so far forces Q2. Study 75-76 matched the thimbles with F_i algebraically (Hom spaces and compositions); Q2 asks
whether the thimbles, as Lagrangians, sit where the sheaves kappa(F_i) sit. A Serre twist, a duality, a wrong stop direction or a
wrong object order would break the pattern. Q1 is a calibration check (the degree should be constant away from the lines if the
truncated thimble's boundary has reached the skeleton region).

## Predictions (single run; thresholds fixed)
- Q1 (calibration) each thimble's degree is constant on the deep interior of each big face.
- Q2 the |degree| pattern on (lower, upper) equals |chi| = (1,0), (1,0), (1,0), (0,0), (0,0), (0,1) for thimbles 1..6 under one
  labeling of the two faces (identity or swap, the same for all six; the swap allows for the reflection convention theta -> -theta).
- Reported, not predicted: which labeling; the signs of the degrees relative to chi; degree values in the thin regions near the lines.

## What a pass does and does not show
A pass places each actual thimble on the face of T^2 where the stalks of kappa(F_i) live, at the level of Euler characteristics of
stalks on the big faces. It is not a computation of wrapped Floer groups (ranks, not just Euler characteristics) and it uses the
thimble truncated at the base fibre |s| = 480; it does not by itself prove the stop-removal embedding.

## Procedure
Freeze this file, core98.py, audit98.py, its output, prediction98.json, run98.py and transport75.pkl (sha256 in FROZEN.txt) before
running run98.py once. Amendments before any rerun; failures kept.
