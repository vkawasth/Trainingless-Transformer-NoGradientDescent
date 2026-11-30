"""Arboreal audit for the 2x3 (dP6) potential -- exact verification of prop:notree (theorem audit: forced, so a proposition, no
registration). Added 2026-11-26.
(1) The Serre functor of D^b(dP6) acts on K_0 by S = chi^{-1} chi^T (Serre duality chi(x,y) = chi(y,Sx)); on a surface S = (x) omega[2],
    so S is unipotent: char poly (t-1)^6, (S-I)^3 = 0, (S-I)^2 != 0 (omega nontrivial, K^2 = 6 != 0).
(2) For the Euler form of a tree quiver (chi_T = I - N, N = one arrow per tree edge, any orientation, any signs), the same matrix
    chi_T^{-1} chi_T^T is minus the Coxeter transformation; its characteristic polynomial is never (t-1)^6. Checked over all
    non-isomorphic trees on 6 vertices, every orientation, every edge-sign pattern.
Consequence (prop:notree): no distinguished basis of vanishing cycles of any Lefschetz fibration whose directed category is D^b(dP6)
is a tree plumbing, so Shende's theorem (arXiv:1809.10359) cannot produce an arboreal skeleton for our W.
Usage: python3 arboreal_audit.py  (writes arboreal_audit_output.txt)"""
import os, itertools
import sympy as sp, networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = open(os.path.join(HERE, "arboreal_audit_output.txt"), "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); OUT.write(s + "\n")
src = open(os.path.join(HERE, "check_euler49.py")).read().split("# ---------------------------------------------------------------- lattice tools")[0]
src = src.replace('OUT = open(os.path.join(HERE, "check_euler49_output.txt"), "a")', "OUT = None")
g = {"__file__": os.path.join(HERE, "check_euler49.py")}; exec(src, g)
t = sp.symbols("t"); I6 = sp.eye(6)
chi = sp.Matrix(g["CHI"]); S = chi.inv() * chi.T
cp = sp.factor(S.charpoly(t).as_expr()); N1 = S - I6
r1 = (cp == (t - 1) ** 6, N1 ** 3 == sp.zeros(6), N1 ** 2 != sp.zeros(6))
say("dP6 collection", g["NAMES"]); say("chi =", chi.tolist()); say("S = chi^-1 chi^T: charpoly", cp, " (S-I)^3 = 0:", r1[1], " (S-I)^2 != 0:", r1[2])
ok1 = all(r1); say(("PASS" if ok1 else "FAIL"), "AR1: Serre on K_0(dP6) is unipotent of index 3")
target = sp.expand((t - 1) ** 6); hits, ncase, polys = 0, 0, set()
for T in nx.nonisomorphic_trees(6):
    E = list(T.edges())
    for orient in itertools.product((0, 1), repeat=len(E)):
        for signs in itertools.product((1, -1), repeat=len(E)):
            M = sp.zeros(6)
            for (a, b), o, s in zip(E, orient, signs):
                i, j = (a, b) if o == 0 else (b, a)
                M[i, j] = s
            # chi must be unitriangular in some order: order vertices topologically (a tree with any orientation is acyclic)
            G = nx.DiGraph([(i, j) for i in range(6) for j in range(6) if M[i, j] != 0]); G.add_nodes_from(range(6))
            P = list(nx.topological_sort(G)); Pm = sp.Matrix(6, 6, lambda r, c: 1 if P[r] == c else 0)
            C = Pm * (I6 + M) * Pm.T
            assert all(C[r, c] == 0 for r in range(6) for c in range(r))
            p = sp.expand((C.inv() * C.T).charpoly(t).as_expr()); polys.add(sp.factor(p)); ncase += 1; hits += (p == target)
say(f"trees on 6 vertices: {sum(1 for _ in nx.nonisomorphic_trees(6))}; cases (tree x orientation x signs): {ncase}; "
    f"distinct charpolys of chi^-1 chi^T: {len(polys)}; equal to (t-1)^6: {hits}")
for p in sorted(polys, key=str): say("   ", p)
ok2 = hits == 0; say(("PASS" if ok2 else "FAIL"), "AR2: no tree Euler form on 6 vertices has unipotent chi^-1 chi^T")
say("RESULT", "PASS" if ok1 and ok2 else "FAIL")
