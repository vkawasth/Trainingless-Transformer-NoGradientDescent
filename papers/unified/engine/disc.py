import sympy as sp, time
x=sp.symbols('x'); p,q,r=sp.symbols('p q r',positive=True)   # p=a00, q=a11, r=a12 ; gauge a01=a02=a10=1
a00,a01,a02,a10,a11,a12=p,1,1,1,q,r
P=(-a00**2*a02**2*x**5 + a00*a01**2*a02*x**2 + a00*a01**2*a10*x - 2*a00*a01*a02*a11*x**4 - 2*a00*a01*a10*a11*x**3 + 2*a00*a02*a10*a12*x**3 + a00*a02*a11**2*x**6 + a00*a10*a11**2*x**5 + a01**2*a02*a12*x + a01**2*a10*a12 - 2*a01*a02*a11*a12*x**3 - 2*a01*a10*a11*a12*x**2 + a02*a11**2*a12*x**5 - a10**2*a12**2*x + a10*a11**2*a12*x**4)
P=sp.Poly(sp.expand(P),x); print(sp.factor(P.as_expr()))
t=time.time(); D=sp.discriminant(P,x); print("disc time",time.time()-t)
F=sp.factor_list(D); print([(sp.Poly(f,p,q,r).total_degree(),e,len(sp.Poly(f,p,q,r).terms())) for f,e in F[1]])
import pickle; pickle.dump(F,open("disc_factors.pkl","wb"))
for f,e in F[1]: print(e, f if len(str(f))<400 else str(f)[:400]+'...')
