import numpy as np, math, sys
from common import *
import kt.dual as d
rng=np.random.default_rng(3); alpha=0.1
for n,dist in ((4,"normal"),(4,"t2"),(5,"t2")):
    k=math.ceil(2**n*(1-alpha)); bound=(2**n-k)/2**n; Eall=epsmat(n)
    model=make_model("mmd",40,2,rng)
    draw=(lambda s: rng.normal(size=s)) if dist=="normal" else (lambda s: rng.standard_t(2,size=s))
    rates=[]
    for it in range(400):
        A=draw((n,2)); B=draw((n,2)); acc=0
        for _ in range(8):
            p=rng.permutation(2*n); rej=0
            for j in range(2**n):
                Ah,Bh=group_act("mmd",A,B,Eall[:,j]); T,Tb=stats(model,Ah,Bh,Eall,p=p)
                rej+= T>np.sort(Tb)[k-1]+1e-12
            acc+=rej/2**n
        rates.append(acc/8)
    r=np.array(rates); print(f"mmd test-cov n={n} {dist}: bound={bound:.4f} mean={r.mean():.4f} +-{r.std()/np.sqrt(len(r)):.4f} max-orbit={r.max():.3f}",flush=True)
