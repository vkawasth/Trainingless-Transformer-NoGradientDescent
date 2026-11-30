#!/usr/bin/env python3
"""HS3 certification, registered run (PREREG_HS3.md). Checks HTR1-HTR4. Resumable: each state's (C) result is stored in
ckpt/C_<k>.json as soon as it finishes, so a run interrupted by the time limit continues where it stopped (the code is not changed).
Output: run_hs3_output.txt, certificate_hs3.json."""
import sys, os, json, time, hashlib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import hs3_far as F, hs3_core as H, states_hs3 as S
CK = os.path.join(HERE, "ckpt"); os.makedirs(CK, exist_ok=True)
OUT = open(os.path.join(HERE, "run_hs3_output.txt"), "a")
def say(s): print(s, flush=True); OUT.write(s + "\n"); OUT.flush()
def check(n, ok, info): say(("PASS " if ok else "FAIL ") + n + f"   [{info}]"); return ok
R_C = 24.0; T = 960.0; T_CERT = 720.0; MAXDEPTH_C = 40
states = S.load_states()
say(f"=== HS3 registered run {time.strftime('%Y-%m-%d %H:%M:%S')}: R_c = R_lo = {R_C}, T = {T}, certified threshold T' = {T_CERT}, {len(states)} states")
# ---------------- (B) far region, coefficient box (all states at once)
pB = os.path.join(CK, "B.json")
if not os.path.exists(pB):
    F.set_box(); hB = hashlib.sha256(); t0 = time.time(); cert, failed, minlb = F.run(R_C, hasher=hB)
    json.dump(dict(arcs=cert, failed=len(failed), minlb=minlb, sha256=hB.hexdigest(), seconds=round(time.time() - t0, 1)), open(pB, "w"))
B = json.load(open(pB))
# ---------------- (C) compact core, per state
for k, (name, a) in enumerate(states):
    p = os.path.join(CK, f"C_{k:02d}.json")
    if os.path.exists(p): continue
    h = hashlib.sha256(); st, un = H.certify_state(a, T=T_CERT, R_lo=R_C, n_u=96, n_t=12, max_depth=MAXDEPTH_C, hasher=h)
    st.update(name=name, sha256=h.hexdigest(), unresolved_sample=un[:3]); json.dump(st, open(p, "w"))
    say(f"  (C) state {k:2d} {name:28s}: evaluated {st['evaluated']:>9d}  O {st['O']:>8d}  W {st['W']:>8d}  G {st['G']:>8d}  S {st['S']:>8d}"
        f"  depth {st['max_depth_used']:2d}  unresolved {st['unresolved']}  {st['seconds']}s")
C = [json.load(open(os.path.join(CK, f"C_{k:02d}.json"))) for k in range(len(states))]
# ---------------- checks
check("HTR1", B["failed"] == 0 and B["arcs"] > 0 and B["minlb"] > 0,
      f"(B) |u| >= {R_C}, every coefficient vector in [3.73e-4, 0.899]^6: {B['arcs']} arcs certified, {B['failed']} failed, min lower bound "
      f"{B['minlb']:.3e}; sha256 {B['sha256'][:16]}")
check("HTR2", all(c["unresolved"] == 0 for c in C),
      f"(C) |u| <= {R_C}, |W| >= {T_CERT}: unresolved boxes per state max {max(c['unresolved'] for c in C)}; boxes evaluated total "
      f"{sum(c['evaluated'] for c in C)}; max depth {max(c['max_depth_used'] for c in C)}; resolved by O/W/G/S "
      f"{sum(c['O'] for c in C)}/{sum(c['W'] for c in C)}/{sum(c['G'] for c in C)}/{sum(c['S'] for c in C)}")
l1 = json.load(open(os.path.join(HERE, "..", "study84b_lemmas", "hs_l1.json")))
check("HTR3", l1["VMAX"] < T_CERT and l1["R"] == R_C and l1["T"] >= T - 1e-9,
      f"(A) GP Def 1.4 for V = {{|u| <= 24}} cap W^-1(D_960) at all 42 states: critical points in |u| < 24 with |values| <= {l1['VMAX']:.1f} < T' < T; "
      f"fibres over |t| <= 960 transverse to |u| = r >= 24 (HS2), including the corner |u| = 24, |W| = 960; rho strictly psh (HTA1)")
# HTR4 validation, separate from the certificate: numerical Milnor-point scan of the base state
sys.path.insert(0, HERE)
from scipy.optimize import fsolve
rng = np.random.default_rng(4); M = H.M; c = states[0][1]; worst = np.inf; n = 0
for _ in range(6000):
    r = rng.uniform(3, 24); th2 = rng.uniform(0, 2 * np.pi)
    def G(x):
        al, th1 = x; u = r * np.array([np.cos(al), np.sin(al)]); t = c * np.exp(u @ M.T) * np.exp(1j * (np.array([th1, th2]) @ M.T))
        g = ((u @ H.PERP.T) * t).sum() / np.abs(t).sum(); return [g.real, g.imag]
    sol, _i, ier, _m = fsolve(G, [rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)], full_output=True)
    if ier != 1 or np.hypot(*G(sol)) > 1e-12: continue
    u = r * np.array([np.cos(sol[0]), np.sin(sol[0])]); t = c * np.exp(u @ M.T) * np.exp(1j * (np.array([sol[1], th2]) @ M.T))
    W = t.sum(); ZW = ((u @ M.T) * t).sum()
    if abs(W) >= T_CERT: n += 1; worst = min(worst, (np.conj(W) * ZW).real / (abs(W) * abs(ZW)))
check("HTR4", n > 50 and worst > 0, f"validation only: {n} Milnor points with |W| >= {T_CERT} found by root finding (base state, 3 <= |u| <= 24); "
      f"min normalized Re(conj W ZW) = {worst:.4f}")
json.dump(dict(B=B, C=C, R_c=R_C, T=T, T_cert=T_CERT), open(os.path.join(HERE, "certificate_hs3.json"), "w"), indent=1)
