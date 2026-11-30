import numpy as np, sympy as sp, sys, time
x=sp.symbols('x'); A=sp.symbols('a00 a01 a02 a10 a11 a12')
a00,a01,a02,a10,a11,a12=A
P=(-a00**2*a02**2*x**5 + a00*a01**2*a02*x**2 + a00*a01**2*a10*x - 2*a00*a01*a02*a11*x**4 - 2*a00*a01*a10*a11*x**3 + 2*a00*a02*a10*a12*x**3 + a00*a02*a11**2*x**6 + a00*a10*a11**2*x**5 + a01**2*a02*a12*x + a01**2*a10*a12 - 2*a01*a02*a11*a12*x**3 - 2*a01*a10*a11*a12*x**2 + a02*a11**2*a12*x**5 - a10**2*a12**2*x + a10*a11**2*a12*x**4)
coef=sp.lambdify(A,sp.Poly(P,x).all_coeffs(),"numpy")
C=np.array([[1,1,1,-1,-1,-1],[1,-1,0,1,-1,0],[0,1,-1,0,1,-1]],float); PI=C.T@np.linalg.inv(C@C.T)
def nreal(U):
    """U: (n,3) points in u = log z. Returns real-root counts (-1 if ambiguous)."""
    a=np.exp(U@PI.T)                       # (n,6) positive coefficients with the given invariants
    cs=np.array([np.broadcast_to(c,(len(U),)) for c in coef(*a.T)]).T   # (n,7)
    cs=cs/cs[:,:1]
    M=np.zeros((len(U),6,6)); M[:,0,:]=-cs[:,1:]; M[:,1:,:-1]+=np.eye(5)
    r=np.linalg.eigvals(M); ar=np.abs(r)
    re=np.abs(r.imag)<1e-6*(1+ar); amb=(np.abs(r.imag)<1e-3*(1+ar))&~re
    n=re.sum(1); n[amb.any(1)|(n%2==1)]=-1; return n
if __name__=="__main__":
    R=float(sys.argv[1]); h=float(sys.argv[2]); g=np.arange(-R,R+h/2,h)
    t=time.time(); G=np.stack(np.meshgrid(g,g,g,indexing="ij"),-1).reshape(-1,3)
    N=np.concatenate([nreal(G[i:i+200000]) for i in range(0,len(G),200000)]).reshape(len(g),len(g),len(g))
    np.save(f"N_R{R:g}_h{h:g}.npy",N); print("counts",{int(k):int(v) for k,v in zip(*np.unique(N,return_counts=True))},"time",round(time.time()-t,1))
