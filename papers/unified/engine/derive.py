import sympy as sp
x,y=sp.symbols('x y'); a=sp.symbols('a00 a01 a02 a10 a11 a12', positive=True)
a00,a01,a02,a10,a11,a12=a
V=[(1,1),(-1,0),(0,-1),(-1,-1),(1,0),(0,1)]
W=sum(c*x**p*y**q for c,(p,q) in zip(a,V))
E1=sp.expand(sp.simplify(x*sp.diff(W,x)*x*y)); E2=sp.expand(sp.simplify(y*sp.diff(W,y)*x*y))
print(E1); print(E2)
R=sp.factor(sp.resultant(E1,E2,y)); print(R)
