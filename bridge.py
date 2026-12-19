"""Fit affine residual-state alignment on neutral anchors only."""
import numpy as np

def fit(x,y,rank=256,lam=.05):
    x,y=np.asarray(x,np.float32),np.asarray(y,np.float32)
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or len(x)<2: raise ValueError("paired anchor matrices required")
    mx,my=x.mean(0),y.mean(0)
    sx,sy=np.maximum(x.std(0),1e-6),np.maximum(y.std(0),1e-6)
    a=(x-mx)/sx;b=(y-my)/sy
    # Whitened ridge then reduced rank in the regularized source metric.
    gram=a.T@a
    gram.flat[::gram.shape[0]+1]+=max(float(gram.diagonal().mean())*lam,1e-6)
    l=np.linalg.cholesky(gram)
    c=np.linalg.solve(l,a.T@b)
    u,s,vt=np.linalg.svd(c,full_matrices=False)
    k=min(rank,len(s))
    w=np.linalg.solve(l.T,u[:,:k]*s[:k])@vt[:k]
    return {"mx":mx,"my":my,"sx":sx,"sy":sy,"w":w}

def delta(m,d):
    return ((d/m["sx"])@m["w"])*m["sy"]

def quality(m,x,y):
    p=delta(m,x-m["mx"])+m["my"]
    z=(y-y.mean(0))/m["sy"]
    e=(p-y)/m["sy"]
    return float(1-(e**2).sum()/max(float((z**2).sum()),1e-12))

def match(v,n):
    v=np.asarray(v,np.float32); return v*(n/max(float(np.linalg.norm(v)),1e-12))

def shuffled(m,d,rng):
    # Shuffle in actual recipient residual space (outside standardization).
    v=delta(m,d); return v[rng.permutation(len(v))]*rng.choice([-1.,1.],len(v))
