"""Exhaustive check on small random problems: true failure probability >= nested bound >= (E g)^(M^n), the usual Sidorenko form."""
import numpy as np, itertools
rng=np.random.default_rng(0); bad=[0,0]; R=[]
for t in range(300):
    n=int(rng.integers(2,4)); M=2; s=[int(v) for v in rng.integers(2,4,n)]
    P=[rng.dirichlet(np.ones(k)) for k in s]; g=(rng.random(s)<rng.uniform(.3,.95)).astype(float)
    true=0
    for idx in itertools.product(*[list(itertools.product(range(k),repeat=M)) for k in s]):
        p=np.prod([P[j][list(c)].prod() for j,c in enumerate(idx)]); true+=p*g[np.ix_(*idx)].prod()
    f=g; 
    for j in range(n-1,-1,-1): f=(f@P[j])**M      # nested, failure form
    m=g
    for j in range(n-1,-1,-1): m=m@P[j]
    sid=m**(M**n)
    bad[0]+=true<f-1e-12; bad[1]+=f<sid-1e-12
    if sid>0: R.append((true,float(f),float(sid)))
R=np.array(R); print("violations true>=nested, nested>=Sidorenko:",bad,"of 300; strict nested>Sidorenko in",(R[:,1]>R[:,2]*(1+1e-9)).sum(),"of",len(R)); print("median ratio nested/true, Sidorenko/true",np.median(R[:,1]/R[:,0]),np.median(R[:,2]/R[:,0]))
