#!/usr/bin/env python3
"""Validation of hs3_core.evaluate (not part of the certificate): on random boxes, every certified claim must hold at random points inside."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import check_cat51 as c51, hs3_core as H
c = np.asarray(c51.a, float); M = H.M; rng = np.random.default_rng(11); T = 960.0
def point_vals(u, th):
    t = c * np.exp(u @ M.T) * np.exp(1j * (th @ M.T)); W = t.sum(-1); perp = u @ H.PERP.T; G = (perp * t).sum(-1)
    ZW = ((u @ M.T) * t).sum(-1); return np.abs(W), np.abs(G), np.real(np.conj(W) * ZW)
viol = dict(W=0, G=0, S=0); enc = dict(W=0, G=0, S=0); cert = dict(W=0, G=0, S=0); N = 60000
ctr = np.column_stack([rng.uniform(-24, 24, (N, 2)), rng.uniform(0, 2 * np.pi, (N, 2))])
hw = np.exp(rng.uniform(np.log(1e-4), np.log(0.5), (N, 1))) * rng.uniform(0.3, 1, (N, 4))
B = np.column_stack([ctr[:, 0] - hw[:, 0], ctr[:, 0] + hw[:, 0], ctr[:, 1] - hw[:, 1], ctr[:, 1] + hw[:, 1],
                     ctr[:, 2] - hw[:, 2], ctr[:, 2] + hw[:, 2], ctr[:, 3] - hw[:, 3], ctr[:, 3] + hw[:, 3]])
r = H.evaluate(c, B)
for i in range(N):
    flags = dict(W=r["W_up"][i] < T, G=bool(r["G_ok"][i]), S=r["S_lo"][i] > 0)
    s = rng.uniform(0, 1, (40, 4)); u = B[i, [0, 2]] + s[:, :2] * (B[i, [1, 3]] - B[i, [0, 2]]); th = B[i, [4, 6]] + s[:, 2:] * (B[i, [5, 7]] - B[i, [4, 6]])
    u = np.vstack([u, B[i, [[0, 2], [1, 3], [0, 3], [1, 2]]]]); th = np.vstack([th, B[i, [[4, 6], [5, 7], [4, 7], [5, 6]]]])
    aW, aG, S = point_vals(u, th)
    for k, ok in flags.items():
        if ok:
            cert[k] += 1
            if (k == "W" and (aW >= T).any()) or (k == "G" and (aG == 0).any()) or (k == "S" and (S <= 0).any()): viol[k] += 1
    # stronger checks of the enclosures themselves (whether or not a test passed)
    tg = u.copy(); tgt = th.copy(); t = c * np.exp(tg @ M.T) * np.exp(1j * (tgt @ M.T)); Gx = ((tg @ H.PERP.T) * t).sum(-1)
    if (np.abs(Gx - r["Gc"][i]) > r["G_rad"][i] * (1 + 1e-9) + 1e-300).any(): enc["G"] += 1
    if (S < r["S_lo"][i]).any(): enc["S"] += 1
    if (aW > r["W_up"][i]).any(): enc["W"] += 1
print("certified boxes:", cert, " violations:", viol, " enclosure failures (any box):", enc)
