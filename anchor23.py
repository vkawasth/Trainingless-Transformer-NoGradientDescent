"""Study 91 CALIBRATION (labelled): the reduced solver on the 2x3 anchor against mirror83 at the Study 83 base point (L = 20)."""
import sys, os; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np, mirror83 as M, lib91 as Q
print("row sums of exponents", M.V.reshape(2, 3, 2).sum(1).tolist(), "col sums", M.V.reshape(2, 3, 2).sum(0).tolist())
S = Q.Sys(2, 3); al, be = Q.params(M.BASE_F, M.BASE_G, 20.0); x, res, n = Q.solve(S, al, be, seed=1, target=6)
print("found", n, "max residual", res.max()); print("reduced values", np.sort_complex(S.value(x)))
print("mirror83 values", np.sort_complex(M.values(M.u_base(), np.log(M.coeffs(M.BASE_F, M.BASE_G, 20.0)))))
