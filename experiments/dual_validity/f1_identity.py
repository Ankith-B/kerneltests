# (1) replica matches kt.dual._test; (2) U(g Z) == eps-quadratic form (sign behaviour); (3) multiset invariance over orbit
import numpy as np, itertools, kt.dual as d
from common import *
rng=np.random.default_rng(0)
for prob in ("mmd","hsic"):
    n=6; dim=2; model=make_model(prob,40,dim,rng)
    A=rng.normal(size=(n if prob=="mmd" else 2*n,dim)); B=rng.normal(size=A.shape)
    # replica vs code
    r,det=d._test(model,A,B,0.1,9,5,"train",True)
    ss=np.random.SeedSequence(5); rs_eps=np.random.RandomState(int(ss.spawn(2)[0].generate_state(1)[0]))
    E=rs_eps.choice([-1.,1.],size=(n,9)); T,Tb=stats(model,A,B,E)
    print(prob,"replica==code:",np.isclose(T,det["statistic"]),np.allclose(Tb,det["bootstrap_statistics"]))
    # sign identity: T computed on swapped data with eps=all ones equals bootstrap T with eps=s
    Eall=epsmat(n); _,Tball=stats(model,A,B,Eall)
    mx=0
    for j in range(Eall.shape[1]):
        Ag,Bg=group_act(prob,A,B,Eall[:,j]); Tg,_=stats(model,Ag,Bg,np.ones((n,1)))
        mx=max(mx,abs(Tg-Tball[j]))
    print(prob,"max|T(gZ)-T^eps|:",mx)
    # orbit multiset invariance (train covariance): sorted V over g for hZ equals that for Z
    ref=np.sort(Tball); mx=0
    for j in range(0,64,7):
        Ah,Bh=group_act(prob,A,B,Eall[:,j]); _,Th=stats(model,Ah,Bh,Eall)
        mx=max(mx,np.max(np.abs(np.sort(Th)-ref)))
    print(prob,"orbit multiset diff (train cov):",mx)
