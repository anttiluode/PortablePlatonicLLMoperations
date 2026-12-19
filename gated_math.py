"""Pure NumPy structural formulas for a two-unit SwiGLU program."""
import numpy as np

def silu(x):
    x=np.asarray(x)
    return x/(1+np.exp(-np.clip(x,-80,80)))

def fit_keys(x,y,ridge=.05):
    """Balanced closed-form fit: half total weight on cued endpoints,
    half on all uncued positions. No task answer labels or gradient steps."""
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if x.ndim!=2 or y.shape!=(len(x),2):raise ValueError("paired state and gate-label matrices needed")
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError("nonfinite gate data")
    positive=y[:,0]>0
    if not positive.any() or positive.all():raise ValueError("positive and background states required")
    weights=np.where(positive,.5/positive.sum(),.5/(~positive).sum())
    sx=np.maximum(np.sqrt((weights[:,None]*x*x).sum(0)),1e-5)
    z=x/sx; gram=z.T@(weights[:,None]*z)
    gram.flat[::gram.shape[0]+1]+=ridge
    rhs=z.T@(weights[:,None]*y)
    return (np.linalg.solve(gram,rhs)/sx[:,None]).T.astype(np.float32)

def coefficients(x,keys,alpha=1.):
    """Exact new-unit output coefficients; old replaced-unit output is separate."""
    g,s=(np.asarray(x)@np.asarray(keys).T).T
    k=silu(alpha*g)/silu(alpha)
    return np.stack((k*g,k*s),axis=-1)

def program_rows(keys,m,d,alpha=1.):
    """Two SwiGLU units sharing the SAME context gate.
    At g=1,s=+/-1, write m +/- d. At g=s=0, write zero."""
    keys=np.asarray(keys,dtype=np.float32);m=np.asarray(m,np.float32);d=np.asarray(d,np.float32)
    if keys.shape!=(2,len(m)) or d.shape!=m.shape:raise ValueError("key/value width mismatch")
    return {"gate":np.stack((alpha*keys[0],alpha*keys[0])),
            "up":keys.copy(),"down":np.stack((m,d),axis=1)/silu(alpha)}

def predict_new(x,rows):
    return (silu(np.asarray(x)@rows["gate"].T)*(np.asarray(x)@rows["up"].T))@rows["down"].T
