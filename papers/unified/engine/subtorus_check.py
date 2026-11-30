"""Study 93 Experiment B (exact identity, used as calibration here and as XT-B1 at registration): for a subtable (old rows x old
columns) of an r x c table, the cell-forgetting map induces phi: M -> M' with phi(m_ij) = m'_ij on old cells and 0 on new cells; the
dual torus map iota: T' -> T satisfies W_big(iota(y')) = W_small(y') + sum of the new cells' coefficients (same cell coefficients)."""
import numpy as np, sys
from cayley_cal import expo
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 9301)
def check(r, c, rows, cols, trials=50):
    m = expo(r, c); sub = {(a, b): (i, j) for a, i in enumerate(rows) for b, j in enumerate(cols)}; ms = expo(len(rows), len(cols))
    B = [(i, j) for i in range(r - 1) for j in range(c - 1)]
    # phi on the big basis cells: old basis cell -> m'_sub ; new basis cell -> 0 ; check it sends every m_ij correctly
    inv = {v: k for k, v in sub.items()}
    Phi = np.array([ms[inv[b]] if b in inv else np.zeros(len(ms[(0, 0)]), int) for b in B]).T   # (r'-1)(c'-1) x (r-1)(c-1)
    ok_lattice = all(np.array_equal(Phi @ m[k], ms[inv[k]] if k in inv else 0 * ms[(0, 0)]) for k in m)
    worst = 0.0
    for _ in range(trials):
        a = {k: np.exp(rng.normal()) for k in m}; z = np.exp(rng.normal(size=Phi.shape[0]) + 1j * rng.normal(size=Phi.shape[0]))
        y = np.array([np.prod(z ** Phi[:, q]) for q in range(Phi.shape[1])])          # iota(z): y_b = z^{phi(e_b)}
        Wb = sum(a[k] * np.prod(y ** m[k]) for k in m); Ws = sum(a[inv[s]] * np.prod(z ** ms[s]) for s in ms) if False else sum(a[k] * np.prod(z ** ms[inv[k]]) for k in m if k in inv)
        const = sum(a[k] for k in m if k not in inv); worst = max(worst, abs(Wb - Ws - const) / (abs(Wb) + 1))
    return ok_lattice, worst
for (r, c, rows, cols) in ((3, 4, (0, 1), (0, 1, 2)), (3, 4, (0, 2), (1, 2, 3)), (3, 3, (0, 1), (0, 1, 2)), (4, 3, (0, 1), (0, 1, 2)), (3, 4, (0, 1, 2), (0, 1, 3))):
    ok, w = check(r, c, rows, cols); print(f"{r}x{c} sub rows {rows} cols {cols}: lattice map correct {ok}; max rel |W_big(iota) - W_small - const| = {w:.1e}")
