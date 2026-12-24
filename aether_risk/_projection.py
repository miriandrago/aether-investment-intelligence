"""Reconcile direct risk estimates to one finite marginal distribution.

Fixed equal-weight squared moment discrepancy, no outcome input in projection.
Finite support derived from training only. Not a joint portfolio distribution.
"""
import numpy as np

def simplex(x):
    u=np.sort(x,axis=1)[:,::-1]
    css=np.cumsum(u,axis=1)-1
    k=np.arange(1,x.shape[1]+1)
    rho=np.sum(u-css/k>0,axis=1)-1
    theta=css[np.arange(len(x)),rho]/(rho+1)
    return np.maximum(x-theta[:,None],0)

def support_from_training(actual,thresholds):
    a=np.asarray(actual,float);t=np.asarray(thresholds,float)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all():raise ValueError("Invalid training support")
    return np.unique(np.r_[np.quantile(a,np.linspace(0,1,21)),t,t-1e-6])

def reconcile(prob,deficit,support,thresholds,iterations=200):
    p,s,x,t=[np.asarray(v,float) for v in (prob,deficit,support,thresholds)]
    if p.ndim!=2 or p.shape!=s.shape or not len(p) or x.ndim!=1 or not len(x) or t.ndim!=1 or p.shape[1]!=len(t) or not len(t) or np.any(np.diff(t)<=0) or not all(np.isfinite(v).all() for v in (p,s,x,t)) or np.any((p<0)|(p>1)) or np.any(s<0) or iterations<1:
        raise ValueError("Invalid risk moments")
    gap=t[None,:]-x[:,None]
    A=np.column_stack([(gap>0).astype(float),np.maximum(gap,0)])
    y=np.column_stack([p,s])
    L=float(np.linalg.norm(A,ord=2)**2)
    if L<=0:raise ValueError("Degenerate support")
    w=np.full((len(p),len(x)),1/len(x));z=w.copy();acc=1.
    for _ in range(iterations):
        new=simplex(z-((z@A-y)@A.T)/L)
        next_acc=(1+np.sqrt(1+4*acc**2))/2
        z=new+(acc-1)/next_acc*(new-w)
        w=new;acc=next_acc
    moments=w@A
    return moments[:,:len(t)],moments[:,len(t):],w
