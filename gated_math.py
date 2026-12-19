"""Pure NumPy structural formulas for a two-unit SwiGLU program."""
import numpy as np

def silu(x):
    x=np.asarray(x)
    return x/(1+np.exp(-np.clip(x,-80,80)))

def fit_keys(x,y,ridge=.05,hard=None,off_target=0.):
    """Balanced closed-form fit: half total weight on cued endpoints,
    half on all uncued positions. Optional hard negatives receive 70% of
    the negative mass, and off_target can be negative for a steep SiLU gate.
    No task answer labels or gradient steps."""
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if x.ndim!=2 or y.shape!=(len(x),2):raise ValueError("paired state and gate-label matrices needed")
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError("nonfinite gate data")
    positive=y[:,0]>0
    if not positive.any() or positive.all():raise ValueError("positive and background states required")
    weights=np.where(positive,.5/positive.sum(),.5/(~positive).sum())
    if hard is not None:
        h=np.asarray(hard,dtype=bool)&~positive
        other=~positive&~h
        if h.any() and other.any():
            # Preserve half the mass for on states; emphasize explicit off sockets.
            weights[h]=.35/h.sum();weights[other]=.15/other.sum()
    targets=y.copy();targets[~positive,0]=off_target
    sx=np.maximum(np.sqrt((weights[:,None]*x*x).sum(0)),1e-5)
    z=x/sx; gram=z.T@(weights[:,None]*z)
    gram.flat[::gram.shape[0]+1]+=ridge
    rhs=z.T@(weights[:,None]*targets)
    return (np.linalg.solve(gram,rhs)/sx[:,None]).T.astype(np.float32)

def coefficients(x,keys,alpha=1.):
    """Exact new-unit output coefficients; old replaced-unit output is separate."""
    g,s=(np.asarray(x)@np.asarray(keys).T).T
    k=silu(alpha*g)/silu(alpha)
    return np.stack((k*g,k*s),axis=-1)

def program_rows(keys,m,d,alpha=1.,gain=1.):
    """Two SwiGLU units sharing the SAME context gate.
    At g=1,s=+/-1, write gain*(m +/- d). At g=s=0, write zero."""
    keys=np.asarray(keys,dtype=np.float32);m=np.asarray(m,np.float32);d=np.asarray(d,np.float32)
    if keys.shape!=(2,len(m)) or d.shape!=m.shape:raise ValueError("key/value width mismatch")
    return {"gate":np.stack((alpha*keys[0],alpha*keys[0])),
            "up":keys.copy(),"down":gain*np.stack((m,d),axis=1)/silu(alpha)}

def predict_new(x,rows):
    return (silu(np.asarray(x)@rows["gate"].T)*(np.asarray(x)@rows["up"].T))@rows["down"].T


def write_geometry(c,y,hard,m,d):
    """Measure predicted vector error/leak without allocating token-by-width writes.
    Uses the actual common/contrast Gram matrix (not assumed orthogonal).
    """
    c=np.asarray(c,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    pos=y[:,0]>0;neg=~pos;hard=np.asarray(hard,dtype=bool)&neg
    V=np.stack([m,d]).astype(np.float64);G=V@V.T
    def lengths(a):return np.sqrt(np.maximum(np.einsum("ni,ij,nj->n",a,G,a),0.))
    target=lengths(y[pos]);scale=max(float(target.mean()),1e-10)
    error=lengths(c[pos]-y[pos])/np.maximum(target,1e-10)
    leak=lengths(c[neg])/scale
    hleak=lengths(c[hard])/scale
    return {"positive_relative_error_mean":float(error.mean()),
            "hard_negative_max":float(hleak.max()) if len(hleak) else float(leak.max()),
            "negative_q95":float(np.quantile(leak,.95)),"negative_max":float(leak.max())}
