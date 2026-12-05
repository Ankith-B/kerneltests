import itertools, numpy as np
from scipy.spatial.distance import cdist
import kt.dual as d
def epsmat(n): return np.array(list(itertools.product([-1.,1.],repeat=n))).T   # (n, 2^n), contains all-ones
def make_model(problem, ntr, dim, rng, bws=(0.7,1.5,3.0)):
    X=rng.normal(size=(ntr,dim)); Y=rng.normal(size=(ntr,dim)) if problem=="mmd" else rng.normal(size=(ntr,dim))
    f=d.fit_mmddual if problem=="mmd" else d.fit_hsicdual
    return f(X,Y,kernels=("gaussian",),bandwidths=[np.array(bws)],learn=False,seed=1)
def stats(model,A,B,E,p=None,rs=None):
    """Replicates d._test with eps matrix E (n,Bn). Returns T, Tb. p: None-> train cov; else perm of 2n for test cov."""
    prob=model.problem
    if prob=="mmd":
        n=A.shape[0]; Z=np.vstack([A,B]); D=(cdist(Z,Z),)
        H=d._stack_mmd(np,D[0],model.names,model.bandwidths,n)
    else:
        n=A.shape[0]//2; D=(cdist(A,A),cdist(B,B))
        H=d._stack_hsic(np,D[0],D[1],model.names,model.bandwidths,n)
    c=H.shape[0]; U=d._U(np,H)
    Ub=np.stack([np.sum(E*(H[k]@E),axis=0) for k in range(c)])/(n*(n-1))
    if p is None: L=model.L
    else:
        Dn=(D[0][np.ix_(p,p)],) if prob=="mmd" else (D[0],D[1][np.ix_(p,p)])
        L=d._inv_sqrt(d._sigma(np,d._train_stack(prob,model.names,model.bandwidths,Dn,n),model.reg))
    h,hb=L@U,L@Ub
    T=n**2*float(np.sum(((d._sgn(h)==model.F)*h)**2))
    Tb=n**2*np.sum(((d._sgn(hb)==model.F[:,None])*hb)**2,axis=0)
    return T,Tb
def group_act(prob,A,B,s):
    """apply sign vector s in {+-1}^n: s_i=-1 swaps (x_i,y_i) [mmd] or x_i,x_{i+n} [hsic]"""
    A=A.copy();B=B.copy();n=len(s) 
    for i in np.where(s<0)[0]:
        if prob=="mmd": A[i],B[i]=B[i].copy(),A[i].copy()
        else: A[[i,i+n]]=A[[i+n,i]]
    return A,B
