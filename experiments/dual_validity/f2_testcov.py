# covariance="test": is L swap-invariant? and orbit-average exact rejection prob, alpha=0.1, full 2^n enumeration
import numpy as np, math
from common import *
import kt.dual as d
rng=np.random.default_rng(1); n=6; alpha=0.1
k=math.ceil(2**n*(1-alpha)); bound=(2**n-k)/2**n
print("exchangeable bound (2^n-k)/2^n =",bound)
Eall=epsmat(n)
def Lof(model,A,B,p):
    prob=model.problem
    if prob=="mmd": Z=np.vstack([A,B]); D=(cdist(Z,Z),); Dn=(D[0][np.ix_(p,p)],)
    else: D=(cdist(A,A),cdist(B,B)); Dn=(D[0],D[1][np.ix_(p,p)])
    return d._inv_sqrt(d._sigma(np,d._train_stack(prob,model.names,model.bandwidths,Dn,n),model.reg))
for prob in ("mmd","hsic"):
    model=make_model(prob,40,2,rng)
    A=rng.normal(size=(n if prob=="mmd" else 2*n,2)); B=rng.normal(size=A.shape); p=rng.permutation(2*n)
    L0=Lof(model,A,B,p); Ag,Bg=group_act(prob,A,B,Eall[:,5]); L1=Lof(model,Ag,Bg,p)
    print(prob,"||L(Z,p)-L(gZ,p)||_F =",np.linalg.norm(L0-L1))
    rates=[]
    for it in range(120):
        A=rng.normal(size=(n if prob=="mmd" else 2*n,2)); B=rng.normal(size=A.shape)
        acc=[]
        for _ in range(8):
            p=rng.permutation(2*n); rej=0
            for j in range(2**n):
                Ah,Bh=group_act(prob,A,B,Eall[:,j]); T,Tb=stats(model,Ah,Bh,Eall,p=p)
                allT=np.sort(Tb)  # Tb includes all-ones eps == T (up to fp)
                rej+= T>allT[k-1]+1e-12
            acc.append(rej/2**n)
        rates.append(np.mean(acc))
    print(prob,"test-cov: mean orbit-avg rejection =",np.mean(rates),"max over datasets =",np.max(rates))
