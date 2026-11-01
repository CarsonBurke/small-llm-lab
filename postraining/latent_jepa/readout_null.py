"""Does a generic nonlinear code of (a, b) reach the frozen state's holdout reads on the same split?"""
import hashlib
import numpy as np
R=(1e-3,1e-2,1e-1,1.,10.,100.)
def q(o,a,b):
    if o in '+-': return f"{a} {o} {b}"
    s=lambda x:f"({x})" if x<0 else str(x)
    return f"{s(a)}*{s(b)}"
held=lambda s:hashlib.sha256(s.encode()).digest()[0]%5==0
def read(x,y,fit,rng):
    m,s=x[fit].mean(0),x[fit].std(0)+1e-6; z=(x-m)/s
    def solve(i,t,l):
        A=z[i]; return A.T@np.linalg.solve(A@A.T+l*len(i)*np.eye(len(i)),t-t.mean()),t.mean()
    i=np.flatnonzero(fit); f=rng.permutation(len(i))%5; e=[]
    for l in R:
        c=0.
        for k in range(5):
            w,u=solve(i[f!=k],y[i[f!=k]],l); c+=np.square(z[i[f==k]]@w+u-y[i[f==k]]).sum()
        e.append(c)
    w,u=solve(i,y[i],R[int(np.argmin(e))]); p,t=z[~fit]@w+u,y[~fit]
    return 1-np.square(p-t).sum()/np.square(t-t.mean()).sum(),(np.round(p)==t).mean()
g=np.arange(-9,10); A,B=[v.ravel() for v in np.meshgrid(g,g,indexing='ij')]
def code(seed,tokens):
    r=np.random.default_rng(seed)
    if tokens:
        E=r.normal(size=(19,32)); x=np.c_[E[A+9],E[B+9]]
    else: x=np.c_[A/9,B/9]
    for _ in range(2):
        x=np.maximum(x@r.normal(size=(x.shape[1],128))/np.sqrt(x.shape[1])+r.normal(size=128)*.5,0)
    return x
for tokens in (0,1):
    for o,y in (('+',A+B),('-',A-B),('*',A*B)):
        fit=~np.array([held(q(o,int(a),int(b))) for a,b in zip(A,B)])
        rows=[]
        for s in range(20):
            x=code(s,tokens); rng=np.random.default_rng(s)
            rows.append([*read(x,A.astype(float),fit,rng),*read(x,y.astype(float),fit,rng)])
        r=np.array(rows)
        print('tokens' if tokens else 'numeric',o,'holdout',int((~fit).sum()),'a r2 %.3f rd %.3f | result r2 %.3f rd %.3f'%tuple(r.mean(0)),'result r2 range %.3f %.3f'%(r[:,2].min(),r[:,2].max()),flush=True)
