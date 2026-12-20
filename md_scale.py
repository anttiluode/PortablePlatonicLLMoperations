"""Which half of the write breaks SmolLM: the shared frame m, or the contrast d?
Frozen native patch. Nothing is fitted or selected. Capital = m+d, largest = m-d.

  direct  a_m*m +/- a_d*d injected at the final prompt token (clean amplitudes)
  patch   the two down columns scaled by a_m, a_d (real gate, varies per operand)
  clamp   per item, replay the patch's own measured (c_m, c_d), then set one
          or both back to nominal: asks which part of the natural error hurts
  random  equal added norm along random directions orthogonal to m and d
"""
import argparse,time
from pathlib import Path
import numpy as np
from compile_gated import Patch,CUES,OPS,cue_prompt,pair_summary,paired_rows
from duel import score
from duel_data import ROWS
from frozen_state_eval import STATES,load_frozen,read_json
from portable import batches,serialize

SCALES=(0.,.5,.75,1.,1.15,1.3,1.7)

def run(net,rows,block,batch,vecs=None):
    """vecs: {op: (h,) or (items,h)}. Injection is per sequence."""
    got={}
    for op in OPS:
        P=[cue_prompt(r[0],CUES[op]) for r in rows for _ in (0,1)];A=[c for r in rows for c in r[1:]]
        V=None if vecs is None else np.repeat(np.broadcast_to(vecs[op],(len(rows),net.h)),2,axis=0)
        o=[]
        for i in range(0,len(P),batch):
            o+=net.continuations(P[i:i+batch],A[i:i+batch],None if V is None else (block,V[i:i+batch].copy()))
        got[op]=(np.array([x["lp"] for x in o]).reshape(-1,2),[x["first_top_id"]==x["first_id"] for x in o])
    s,t=pair_summary(got["capital"][0],got["largest"][0],rows)
    s["capital_lp"]=float(got["capital"][0][:,0].mean());s["largest_lp"]=float(got["largest"][0][:,1].mean())
    s["correct_lp"]=(s["capital_lp"]+s["largest_lp"])/2
    s["top1"]=float(np.mean(got["capital"][1][0::2]+got["largest"][1][1::2]))
    return s,t

def main(a):
    t0=time.time();D=Path(a.compile_dir);r,meta,ids,w,old,values,sha=load_frozen(D)
    from model import HF
    net=HF(meta["model"]);b=meta["block"];mlp=net.layers[b].mlp
    for k,v in (("gate",mlp.gate_proj.weight[ids,:]),("up",mlp.up_proj.weight[ids,:]),("down",mlp.down_proj.weight[:,ids])):
        if not np.array_equal(v.float().cpu().numpy(),old[k]):raise ValueError("checkpoint rows differ: "+k)
    m=(values["capital"]+values["largest"])/2;d=(values["capital"]-values["largest"])/2
    nm,nd=float(np.linalg.norm(m)),float(np.linalg.norm(d))
    sets={"plain":list(STATES),"typed":[("US state of "+x,c,l) for x,c,l in STATES],"country":paired_rows(net,ROWS)}
    rep={"status":"partial","patch_sha256":sha,"block":b,"norm_m":nm,"norm_d":nd,"cos_m_d":float(m@d/nm/nd),
         "scales":SCALES,"n":{k:len(v) for k,v in sets.items()},"results":{}};trials={}
    vec=lambda am,ad:{"capital":am*m+ad*d,"largest":am*m-ad*d}
    def scaled(am,ad):return Patch(mlp,ids,{**w,"down":w["down"]*np.array([am,ad],np.float32)})
    print(f"|m| {nm:.2f} |d| {nd:.2f} cos {rep['cos_m_d']:+.3f} n {rep['n']} load {time.time()-t0:.0f}s",flush=True)
    # 1. must reproduce the saved receipt at its own batch size
    saved=read_json(Path(a.reference)/"report.json")["results"]
    rep["reproduction"]={}
    for k in ("plain","typed"):
        x,_=run(net,sets[k],b,4,values)
        with scaled(1,1):y,_=run(net,sets[k],b,4)
        for arm,z in (("direct",x),("compiled",y)):
            q=saved[k+"_state"][arm];rep["reproduction"][k+"/"+arm]=[q["both"],z["both"],q["selectivity"],z["selectivity"]]
            print("reproduce",k,arm,"both %.3f -> %.3f  sel %.3f -> %.3f"%tuple(rep["reproduction"][k+"/"+arm]),flush=True)
            if abs(q["both"]-z["both"])>.031 or abs(q["selectivity"]-z["selectivity"])>.1:raise RuntimeError("receipt not reproduced")
    out=Path("runs")/(time.strftime("%Y%m%d-%H%M%S")+"_md_scale");out.mkdir(parents=True)
    rng=np.random.default_rng(0);Q,_=np.linalg.qr(np.stack([m,d]).T);R=rng.normal(size=(a.draws,net.h));R-=(R@Q)@Q.T
    R/=np.linalg.norm(R,axis=1,keepdims=True)
    for k,rows in sets.items():
        res=rep["results"][k]={};tr=trials[k]={}
        def put(name,v=None,p=None):
            if p is None:res[name],tr[name]=run(net,rows,b,a.batch,v)
            else:
                with p:res[name],tr[name]=run(net,rows,b,a.batch)
        for am in SCALES:
            for ad in SCALES:
                put(f"direct/{am:g}/{ad:g}",vec(am,ad));put(f"patch/{am:g}/{ad:g}",None,scaled(am,ad))
        # 2. random directions with the same added norm as scaling m (shared sign) or d (opposite sign)
        for s in (1.3,1.7):
            for j,u in enumerate(R):
                put(f"random_m/{s:g}/{j}",{op:values[op]+(s-1)*nm*u for op in OPS})
                put(f"random_d/{s:g}/{j}",{op:values[op]+(1 if op=="capital" else -1)*(s-1)*nd*u for op in OPS})
        # 3. measured natural coefficients, then clamp one at a time
        P=[cue_prompt(x[0],CUES[op]) for op in OPS for x in rows]
        h0,_=batches(net,P,(b,),batch=a.batch)
        with scaled(1,1):h1,_=batches(net,P,(b,),batch=a.batch)
        delta=h1[b]-h0[b];c,*_=np.linalg.lstsq(np.stack([m,d]).T,delta.T,rcond=None);c=c.T
        rep["results"][k]["coef_residual"]=float(np.mean(np.linalg.norm(delta-c@np.stack([m,d]),axis=1)/np.linalg.norm(delta,axis=1)))
        n=len(rows);C={"capital":c[:n],"largest":c[n:]*[1,-1]}   # c_d reported as positive = correct side
        rep["results"][k]["coef"]={op:C[op].tolist() for op in OPS}
        one=np.ones(n)
        for name,f in (("as_is",lambda c:(c[:,0],c[:,1])),("clamp_m",lambda c:(one,c[:,1])),
                       ("clamp_d",lambda c:(c[:,0],one)),("clamp_both",lambda c:(one,one))):
            v={}
            for op in OPS:
                cm,cd=f(C[op]);v[op]=cm[:,None]*m+(1 if op=="capital" else -1)*cd[:,None]*d
            put("clamp/"+name,v)
        serialize(out/"report.json",rep);serialize(out/"trials.json",trials);print(k,f"{time.time()-t0:.0f}s",flush=True)
    rep["status"]="complete";serialize(out/"report.json",rep);net.close();print("Saved",out)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("compile_dir");p.add_argument("--reference",default="runs/20261219-190835_frozen_states")
    p.add_argument("--batch",type=int,default=66);p.add_argument("--draws",type=int,default=5);main(p.parse_args())
