import numpy as np, time, sys, kt.dual as d
from common import make_model
rng=np.random.default_rng(7); n=6; N=int(sys.argv[1]); alpha=0.1; B=9
for prob in ("mmd","hsic"):
    model=make_model(prob,40,2,rng)
    for cov in ("train","test"):
        t=time.time(); rej=0
        for r in range(N):
            A=rng.normal(size=(n if prob=="mmd" else 2*n,2)); Bm=rng.normal(size=A.shape)
            rej+=d._test(model,A,Bm,alpha,B,int(rng.integers(1<<30)),cov,False)
        p=rej/N; print(f"{prob} cov={cov} n={n} B={B} alpha={alpha}: rate={p:.4f} +- {np.sqrt(p*(1-p)/N):.4f}  ({time.time()-t:.0f}s)",flush=True)
