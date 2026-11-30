# independent cross-check: margins -> coefficients directly; eliminate x (not y); roots by mpmath at 50 digits; real pairs verified
import numpy as np, sympy as sp, mpmath as mp
from grid import nreal, C
mp.mp.dps=50
x,y=sp.symbols('x y'); A=sp.symbols('a0:6'); V=[(1,1),(-1,0),(0,-1),(-1,-1),(1,0),(0,1)]
W=sum(c*x**p*y**q for c,(p,q) in zip(A,V))
E1=sp.expand(x*sp.diff(W,x)*x*y); E2=sp.expand(y*sp.diff(W,y)*x*y)
Ry=sp.Poly(sp.factor(sp.resultant(E1,E2,x)),y)
# strip factors of y
cy=sp.Poly(sp.cancel(Ry.as_expr()/y**min(m[0] for m in Ry.monoms())),y)
cf=sp.lambdify(A,cy.all_coeffs(),"mpmath"); e1=sp.lambdify((x,y)+A,E1,"mpmath"); e2=sp.lambdify((x,y)+A,E2,"mpmath"); e2abs=sp.lambdify((x,y)+A,sum(abs(tm) for tm in E2.as_ordered_terms()),"mpmath")
rng=np.random.default_rng(20261126); bad=0
for t in range(200):
    f1=rng.uniform(.05,.95); g=rng.dirichlet([1,1,1]); L=rng.uniform(1,40); f=[f1,1-f1]
    a=[mp.e**(-L*f[i]*g[j]) for i in range(2) for j in range(3)]
    u=C@np.log([float(v) for v in a]); n1=nreal(u[None])[0]
    ys=mp.polyroots(cf(*a),maxsteps=400,extraprec=400)
    sols=[]
    for r in ys:
        if abs(a[0]*r+a[4])<mp.mpf(10)**-20*(abs(a[0]*r)+abs(a[4])): continue   # x = infinity: leading coefficient of E1 vanishes
        # x from E1 (quadratic in x after y fixed): pick the root that also solves E2
        x2=(a[1]*r+a[3])/(a[0]*r**2+a[4]*r)   # E1 = (a00 y^2 + a11 y) x^2 - a01 y - a10
        for s in (mp.sqrt(x2),-mp.sqrt(x2)):
            if abs(e2(s,r,*a))<mp.mpf(10)**-30*e2abs(s,r,*a) and all(abs(s-s2)+abs(r-r2)>mp.mpf(10)**-25*(1+abs(s)+abs(r)) for s2,r2 in sols): sols.append((s,r))
    tot=len(sols); nr=sum(1 for s,r in sols if abs(mp.im(s))<1e-30*(1+abs(s)) and abs(mp.im(r))<1e-30*(1+abs(r)))
    if n1!=nr or tot!=6: bad+=1; print("MISMATCH",t,"grid",n1,"check",nr,"total",tot,"u",u.round(2))
print("checked 200 random margins (f1,g,L); mismatches",bad)
