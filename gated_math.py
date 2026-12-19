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

def coefficients(x,keys,alpha=1.,up_keys=None):
    """Exact new-unit output coefficients; old replaced-unit output is separate."""
    z=np.asarray(x);keys=np.asarray(keys)
    read=z@keys.T;g=read[:,0];k=silu(alpha*g)/silu(alpha)
    up=read if up_keys is None else z@np.asarray(up_keys).T
    return k[:,None]*up

def program_rows(keys,m,d,alpha=1.,gain=1.,up_keys=None):
    """Two SwiGLU units sharing the SAME context gate.
    With coupled up rows, g=1,s=+/-1 writes gain*(m +/- d).
    With decoupled rows, the same statement holds if the up reads are [1,+/-1].
    At g=0 the shared gate writes zero."""
    keys=np.asarray(keys,dtype=np.float32);m=np.asarray(m,np.float32);d=np.asarray(d,np.float32)
    if keys.shape!=(2,len(m)) or d.shape!=m.shape:raise ValueError("key/value width mismatch")
    up=keys.copy() if up_keys is None else np.asarray(up_keys,dtype=np.float32)
    if up.shape!=keys.shape:raise ValueError("decoupled up rows must match detector width")
    return {"gate":np.stack((alpha*keys[0],alpha*keys[0])),
            "up":up,"down":gain*np.stack((m,d),axis=1)/silu(alpha)}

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
    ratio=lengths(c[pos])/np.maximum(target,1e-10)
    leak=lengths(c[neg])/scale
    hleak=lengths(c[hard])/scale
    return {"positive_relative_error_mean":float(error.mean()),
            "positive_relative_error_max":float(error.max()),
            "positive_norm_ratio_mean":float(ratio.mean()),"positive_norm_ratio_min":float(ratio.min()),
            "positive_norm_ratio_max":float(ratio.max()),
            "hard_negative_max":float(hleak.max()) if len(hleak) else float(leak.max()),
            "negative_q95":float(np.quantile(leak,.95)),"negative_max":float(leak.max())}


def fit_product_up(x,y,keys,alpha,gain,ridge=.05,hard=None):
    """Closed-form up-row regression for the actual gated product, with gate fixed.
    Let a(x)=gain*SiLU(alpha*g)/SiLU(alpha). Regress [1,s] or [0,0]
    against a(x)*x. This decouples read amplitude from the switching detector.
    No city answer labels, optimization steps or additional neurons.
    """
    x=np.asarray(x);g=x@np.asarray(keys)[0]
    a=gain*silu(alpha*g)/silu(alpha)
    return fit_keys(a[:,None]*x,y,ridge,hard=hard)
