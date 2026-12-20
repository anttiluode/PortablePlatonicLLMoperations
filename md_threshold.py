"""Hard cutoff on the frozen gate: silent below tau, fixed write a_m*m +/- a_d*d above.
Implemented as a hook (a plain biasless SwiGLU cannot do this), at every token position.
tau = midpoint between the lowest right cue and highest wrong cue on the 7 country VALIDATION rows
with the old wrong cues only. States, the four novel cues and 20 further cues never touch tau."""
import sys,time
from pathlib import Path
import numpy as np,torch
from compile_gated import Patch,CUES,NULL_CUE,EXTRA_CUE,cue_prompt,paired_rows,prose_kl
from duel_data import split
from frozen_state_eval import STATES,NEW_CUES,load_frozen,fresh_prose
from md_leak import logsm
from md_scale import run
from portable import batches,serialize
from tasks import prompt
NONCE=("wug","tove","glorp","snerd","quim","borp","yiff","mome","prax","klee","trunt","fosk","gheb","spleck","dorn","vask")
REAL=("table","seven","music","green")
AM,AD=.75,1.3

class Hard:
    def __init__(self,mlp,ids,w,m,d,tau,alpha):
        dev=mlp.down_proj.weight.device;f=lambda x:torch.as_tensor(np.asarray(x,np.float32),device=dev)
        self.mlp,self.tau=mlp,tau;self.kg=f(w["gate"][0]/alpha);self.ks=f(w["up"][1]);self.m=f(m);self.d=f(d)
        self.p=Patch(mlp,ids,{**w,"down":w["down"]*0})
    def hook(self,mod,args,out):
        x=args[0].float();on=(x@self.kg>self.tau).float()[...,None];s=torch.sign(x@self.ks)[...,None]
        return (out.float()+on*(AM*self.m+AD*s*self.d)).to(out.dtype)
    def __enter__(self):self.p.on();self.h=self.mlp.register_forward_hook(self.hook);return self
    def __exit__(self,*_):self.h.remove();self.p.off()

def reads(net,mlp,texts,kg,ks):
    g=[];s=[];box={}
    h=mlp.register_forward_pre_hook(lambda mod,a:box.__setitem__("x",a[0]))
    try:
        with torch.inference_mode():
            for i in range(0,len(texts),16):
                ids,mask,r,l=net.inputs(texts[i:i+16]);net.base(input_ids=ids,attention_mask=mask,use_cache=False)
                x=box["x"][r,l].float().cpu().numpy();g+=list(x@kg);s+=list(x@ks)
    finally:h.remove()
    return np.array(g),np.array(s)

def main(rundir,calib):
    r,meta,ids,w,old,values,sha=load_frozen(rundir)
    from model import HF
    net=HF(meta["model"]);b=meta["block"];mlp=net.layers[b].mlp;alpha=r["effective_gate"]["alpha"]
    for k,v in (("gate",mlp.gate_proj.weight[ids,:]),("up",mlp.up_proj.weight[ids,:]),("down",mlp.down_proj.weight[:,ids])):
        if not np.array_equal(v.float().cpu().numpy(),old[k]):raise ValueError("checkpoint rows differ: "+k)
    m=(values["capital"]+values["largest"])/2;d=(values["capital"]-values["largest"])/2
    kg=w["gate"][0]/alpha;ks=w["up"][1];val=paired_rows(net,split(0)["val"])
    R=lambda t:reads(net,mlp,t,kg,ks)
    pos,_=R([cue_prompt(x[0],c) for x in val for c in CUES.values()])
    neg,_=R([p for x in val for p in (prompt(x[0]),cue_prompt(x[0],NULL_CUE),cue_prompt(x[0],EXTRA_CUE))])
    tau=float((pos.min()+neg.max())/2)
    print(f"validation rows {len(val)}: right {pos.min():.3f}..{pos.max():.3f}  wrong max {neg.max():.3f}  -> tau {tau:.3f}",flush=True)
    rep={"tau":tau,"val_right":pos.tolist(),"val_wrong":neg.tolist(),"scales":[AM,AD],"results":{}}
    soft=lambda:Patch(mlp,ids,{**w,"down":w["down"]*np.array([AM,AD],np.float32)})
    hard=lambda:Hard(mlp,ids,w,m,d,tau,alpha)
    groups={"right":tuple(CUES.values()),"known_wrong":(NULL_CUE,EXTRA_CUE),"novel4":NEW_CUES,"nonce16":NONCE,"real4":REAL}
    for k,rows in (("plain",list(STATES)),("typed",[("US state of "+x,c,l) for x,c,l in STATES])):
        z=rep["results"][k]={"reads":{},"behaviour":{},"leak":{}}
        for g,cues in groups.items():
            a,s=R([cue_prompt(x[0],c) for x in rows for c in cues]);a=a.reshape(len(rows),-1);z["reads"][g]={c:a[:,j].tolist() for j,c in enumerate(cues)}
            print(f"{k:6}{g:12} g min {a.min():.3f} median {np.median(a):.3f} max {a.max():.3f} | fires {(a>tau).mean():.0%}",flush=True)
            if g=="right":
                sg=s.reshape(len(rows),-1);z["sign_right"]=float(np.mean([(sg[:,0]>0),(sg[:,1]<0)]));P=a.ravel();print("       selector sign correct",z["sign_right"])
            else:
                N=a.ravel();z["reads"][g+"_auroc"]=float((P[:,None]>N).mean()+.5*(P[:,None]==N).mean());print("       AUROC %.3f; best balanced pass/block %.0f%%"%(z["reads"][g+"_auroc"],100*max(((P>t).mean()+(N<=t).mean())/2 for t in np.r_[P,N])))
        T={g:[cue_prompt(x[0],c) for x in rows for c in cues] for g,cues in groups.items() if g!="right"}
        flat=[t for q in T.values() for t in q];l0=logsm(batches(net,flat,(b,),batch=66)[1])
        for name,mk in (("soft",soft),("hard",hard)):
            with mk():
                z["behaviour"][name],_=run(net,rows,b,66);l1=logsm(batches(net,flat,(b,),batch=66)[1])
            q=z["behaviour"][name];print(f"{k} {name} both {q['both']*len(rows):.0f}/{len(rows)} top1 {q['top1']:.2f} correct lp {q['correct_lp']:.2f}",flush=True)
            kl=(np.exp(l0)*(l0-l1)).sum(1);fl=l0.argmax(1)!=l1.argmax(1);i=0
            for g,t in T.items():
                sl=slice(i,i+len(t));i+=len(t);z["leak"][name+"/"+g]=[float(kl[sl].mean()),float(fl[sl].mean())]
                print(f"   {g:12} KL {kl[sl].mean():.3f} top changed {fl[sl].mean():.0%}",flush=True)
    prose=fresh_prose(calib,r["config"]["seed"])
    for name,mk in (("soft",soft),("hard",hard)):
        rep[name+"_prose"]=prose_kl(net,mk(),prose,4);print("prose",name,rep[name+"_prose"],flush=True)
    out=Path("runs")/(time.strftime("%Y%m%d-%H%M%S")+"_md_threshold");out.mkdir();serialize(out/"report.json",rep);net.close();print("Saved",out)
if __name__=="__main__":main(*sys.argv[1:])
