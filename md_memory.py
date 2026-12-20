"""One cue, then memory. Joins the refitted cue gate to a held sign s, and to the trained Phase 4A controller.
Every trial is a separate prompt, so nothing is carried by the context window; only s survives.
 cue gate fires  -> act, and s := sign read at the cue
 bare query slot -> act using s (a second read, fitted here on countries, finds "Input: X / Result:")
 wrong word, prose, empty memory -> silent
The sign register is engineered. What is tested: does the hand obey it, stay quiet elsewhere, and avoid storing mistakes.
Exp 2 uses NO cue: frozen CorticalTransformer Phase 4A controllers pick the operation from noisy success bits."""
import itertools,json,random,sys,time
from pathlib import Path
import numpy as np,torch
from compile_gated import Patch,CUES,cue_prompt,paired_rows,prose_kl,capture
from duel import score
from duel_data import split,blocked
from frozen_state_eval import STATES,NEW_CUES,load_frozen
from gated_math import fit_keys
from md_refit import WRAP,FIT,VAL,TEST,TREAL,LOOK

from md_threshold import AM,AD,NONCE,REAL
from portable import serialize
from tasks import prompt,clean_lines,NOUNS
CT=Path("../CorticalTransformer")
LEAK=.9508   # slow-memory retention measured in CorticalTransformer phase 3

class Hand:
    def __init__(s,mlp,ids,w,m,d,kc,tc,ks,kq,tq,bare,mem=0.,cue=True):
        f=lambda x:torch.as_tensor(np.asarray(x,np.float32),device=mlp.down_proj.weight.device)
        s.mlp=mlp;s.kc,s.ks,s.kq,s.m,s.d=map(f,(kc,ks,kq,m,d));s.tc,s.tq,s.bare,s.mem,s.cue=tc,tq,bare,mem,cue
        s.p=Patch(mlp,ids,{**w,"down":w["down"]*0});s.last=None
    def hook(s,mod,a,out):
        x=a[0].float();c=(x@s.kc>s.tc) if s.cue else torch.zeros(x.shape[:-1],dtype=torch.bool,device=x.device)
        sg=torch.sign(x@s.ks);q=(x@s.kq>s.tq)&~c&(s.mem!=0);s.last=(c,sg,q)
        y=c.float()[...,None]*(AM*s.m+AD*sg[...,None]*s.d)+q.float()[...,None]*(s.bare[0]*s.m+s.bare[1]*s.mem*s.d)
        return (out.float()+y).to(out.dtype)
    def __enter__(s):s.p.on();s.h=s.mlp.register_forward_hook(s.hook);return s
    def __exit__(s,*_):s.h.remove();s.p.off()

def main(rundir,calib,refit="runs/20261220-160301_md_refit"):
    t0=time.time();r,meta,ids,w,old,values,sha=load_frozen(rundir);Z=np.load(Path(refit)/"new_gate.npz");tau_old=json.loads((Path(refit)/"report.json").read_text())["tau"][0]
    from model import HF
    net=HF(meta["model"]);mlp=net.layers[meta["block"]].mlp
    for k,v in (("gate",mlp.gate_proj.weight[ids,:]),("up",mlp.up_proj.weight[ids,:]),("down",mlp.down_proj.weight[:,ids])):
        if not np.array_equal(v.float().cpu().numpy(),old[k]):raise ValueError("checkpoint rows differ: "+k)
    m=(values["capital"]+values["largest"])/2;d=(values["capital"]-values["largest"])/2;ks=Z["ks"]
    new=(Z["hard_key"],float(Z["hard_tau"]));oldg=(w["gate"][0]/r["effective_gate"]["alpha"],tau_old)
    L=clean_lines(Path(calib).read_text(encoding="utf-8",errors="ignore").splitlines(),blocked()|set(CUES.values())|{"drask","plim"});random.Random(r["config"]["seed"]).shuffle(L)
    L=list(dict.fromkeys(" ".join(x.split()[:32]) for x in L));sp=split(0);F,V=paired_rows(net,sp["fit"]),paired_rows(net,sp["val"])
    # --- query-slot read: bare endpoints yes; any word-cued endpoint, answers, prose no
    def recs(rows,words,prose,per,seed):
        g=random.Random(seed);o=[]
        for q in rows:
            for W in WRAP:
                x=W.format(q[0]);p=prompt(x);n=len(net.enc(p))-1;o.append((p,n,1.,0.,"positive"))
                o+=[(p+" "+a,n,1.,0.,"answer_suffix_negative") for a in q[1:] if net.continuation_ids(p,a)]
                o+=[(cue_prompt(x,c),-1,0.,0.,"uncued") for c in [*CUES.values(),*g.sample(words,per)]]
        return o+[(s,-1,0.,0.,"prose") for s in prose]
    x,y,h,_=capture(net,mlp,recs(F,FIT,L[400:1000],12,1),16,True);xv,yv,_,_=capture(net,mlp,recs(V,VAL,L[1400:1600],13,2),16,True);P=yv[:,0]>0;best=None
    for rg,off in itertools.product((.05,.2),(0.,-.5)):
        k=fit_keys(x,y,rg,hard=h,off_target=off)[0];g=xv@k;e=(float(g[P].min()-g[~P].max()),k,float(g[P].min()),float(g[~P].max()),rg,off)
        if best is None or e[0]>best[0]:best=e
    kq,tq=best[1],(best[2]+best[3])/2;print(f"query read: val yes>={best[2]:.3f} no<={best[3]:.3f} tau {tq:.3f} ({time.time()-t0:.0f}s)",flush=True)
    H=lambda mem,bare=(AM,AD),gate=new,cue=True:Hand(mlp,ids,w,m,d,*gate,ks,kq,tq,bare,mem,cue)
    def bare_tab(rows,mem,bare,patch=True):
        t=[prompt(q[0]) for q in rows]
        if patch:
            with H(mem,bare):lp,raw=score(net,rows,t,66)
        else:lp,raw=score(net,rows,t,66)
        return lp,np.array([z["first_top_id"] for z in raw[0::2]]),np.array([[raw[2*i]["first_id"],raw[2*i+1]["first_id"]] for i in range(len(rows))])
    def summ(a,b):  # a: s=+1 table, b: s=-1 table
        both=((a[0][:,0]>a[0][:,1])&(b[0][:,1]>b[0][:,0])).mean();return float(both),float(np.mean([a[1]==a[2][:,0],b[1]==b[2][:,1]]))
    # --- strength at the bare slot, chosen on countries only
    C=F+V;pick=None
    for am,ad in itertools.product((.25,.5,.75,1.),(1.,1.3,1.7)):
        q=summ(bare_tab(C,1.,(am,ad)),bare_tab(C,-1.,(am,ad)))
        if pick is None or sum(q)>sum(pick[0]):pick=(q,(am,ad))
    bare=pick[1];print("bare strength from countries",bare,pick[0],flush=True)
    rows=list(STATES);A=bare_tab(rows,1.,bare);B=bare_tab(rows,-1.,bare);U=bare_tab(rows,0.,bare,False)
    rep={"query_val":best[2:4],"query_tau":tq,"bare_strength":bare,"hand_states":summ(A,B),"hand_states_at_cued_strength":summ(bare_tab(rows,1.,(AM,AD)),bare_tab(rows,-1.,(AM,AD))),
         "unpatched_top1":[float((U[1]==U[2][:,j]).mean()) for j in (0,1)]}
    print("states, memory given by hand: both %.2f top1 %.2f"%rep["hand_states"],"| at cued strength both %.2f top1 %.2f"%rep["hand_states_at_cued_strength"],"| unpatched top1",rep["unpatched_top1"],flush=True)
    grid=(1.,.75,.5,.35,.2,.1,0.001);G={s:(bare_tab(rows,s,bare),bare_tab(rows,-s,bare)) for s in grid};rep["graded_memory"]={s:summ(*G[s]) for s in grid};print("graded s",rep["graded_memory"],flush=True)
    # --- one-shot context baseline: model sees a worked answer for another state, unpatched
    g=random.Random(5);rep["context_baseline"]={}
    for gap in (0,8):
        ok=[]
        for j in (0,1):
            t=[]
            for q in rows:
                e=g.choice([z for z in rows if z[0]!=q[0]]);t.append(prompt(e[0])+" "+e[1+j]+"\n\n"+"".join(l+"\n\n" for l in g.sample(L[1700:2000],gap))+prompt(q[0]))
            _,raw=score(net,rows,t,16);ok+=[raw[2*i]["first_top_id"]==raw[2*i+j]["first_id"] for i in range(len(rows))]
        rep["context_baseline"][gap]=float(np.mean(ok))
    print("unpatched, worked example in context, top1:",rep["context_baseline"],flush=True)
    # --- what each kind of event does to gates and to the model, memory loaded
    def gates(texts,gate):
        o=[];
        with H(1.,bare,gate) as hh,torch.inference_mode():
            for i in range(0,len(texts),66):
                ii,mask,rr,ll=net.inputs(texts[i:i+66]);net.base(input_ids=ii,attention_mask=mask,use_cache=False);c,sg,q=hh.last;M=mask.bool();c=c&M;q=q&M
                # memory write rule: the LAST cue firing in the prompt sets s; 0 = no write
                pos=torch.where(c,torch.arange(c.shape[1],device=c.device),-1).max(1).values
                o+=[(int(sg[a,pos[a]]) if pos[a]>=0 else 0,bool(q[a].any())) for a in range(len(pos))]
        return o
    words=[*TEST,*TREAL,*LOOK,*NEW_CUES,*NONCE,*REAL];pr=L[1700:2000]
    ev={"cue":[cue_prompt(q[0],c) for q in rows for c in CUES.values()],"bare":[prompt(q[0]) for q in rows],"wrong":[cue_prompt(q[0],c) for q in rows for c in words],"prose":pr,"noun":[prompt(n) for n in NOUNS]}
    E={n:{k:gates(t,gg) for k,t in ev.items()} for n,gg in (("new",new),("old",oldg))}
    for n in E:
        want=[1,-1]*len(rows);z=E[n];rep["events_"+n]=q={"cue_stored_right":float(np.mean([a[0]==b for a,b in zip(z["cue"],want)])),**{k+"_overwrites":float(np.mean([a[0]!=0 for a in z[k]])) for k in ("bare","wrong","prose","noun")},**{k+"_acts_from_memory":float(np.mean([a[1] for a in z[k]])) for k in z}}
        print(n,"gate",{k:round(v,4) for k,v in q.items()},flush=True)
    rep["prose_memory_loaded"]=prose_kl(net,H(1.,bare),pr,32);print("prose KL, memory loaded",rep["prose_memory_loaded"]["kl_per_token"],flush=True)
    # --- Exp 1 streams: cue at 0, opposite cue at 30, 60 events, distractors between. Deterministic model outputs are looked up.
    cueT=[]
    with H(0.,bare):
        for j,c in enumerate(CUES.values()):_,raw=score(net,rows,[cue_prompt(q[0],c) for q in rows],66);cueT.append([raw[2*i]["first_top_id"]==raw[2*i+j]["first_id"] for i in range(len(rows))])
    okb=lambda tab,j:tab[1]==tab[2][:,j]
    S={"plus":(okb(A,0),okb(A,1)),"minus":(okb(B,0),okb(B,1)),"none":(okb(U,0),okb(U,1))};GS={(s,o):(okb(G[s][o],0),okb(G[s][o],1)) for s in grid for o in (0,1)}
    def streams(n,seed):
        g=np.random.default_rng(seed);res={a:{} for a in ("memory","wiped","shuffled","leaky","old_gate","oracle")};wr=len(words);N=60;plan=[]
        for _ in range(n):
            first=int(g.integers(2));e=[]
            for t in range(N):
                rule=first if t<30 else 1-first
                if t in (0,30):e.append(("cue",rule,int(g.integers(33)),0))
                else:e.append((str(g.choice(["bare","wrong","prose"],p=[.5,.25,.25])),rule,int(g.integers(33)),int(g.integers(10**6))))
            plan.append(e)
        for a in res:
            s=np.zeros(n)
            for t in range(N):
                for i,e in enumerate(plan):
                    k,rule,u,v=e[t];key="old" if a=="old_gate" else "new"
                    if k=="bare":
                        if not E[key]["bare"][u][1]:tab=S["none"]
                        elif a=="oracle":tab=S["minus" if rule else "plus"]
                        elif a=="wiped":tab=S["none"]
                        else:
                            q=s[(i+1)%n] if a=="shuffled" else s[i]
                            tab=GS[(min(grid,key=lambda z:abs(z-abs(q))),int(q<0))] if a=="leaky" else S["plus" if q>0 else "minus" if q<0 else "none"]
                        res[a].setdefault(t%30,[]).append(bool(tab[rule][u]))
                for i,e in enumerate(plan):
                    k,rule,u,v=e[t];key="old" if a=="old_gate" else "new"
                    if a=="leaky":s[i]*=LEAK
                    z=E[key];o=z["cue"][2*u+rule][0] if k=="cue" else z["wrong"][u*wr+v%wr][0] if k=="wrong" else z["prose"][v%len(pr)][0] if k=="prose" else 0
                    if o:s[i]=o
        return {a:{"all":float(np.mean(sum(q.values(),[]))),"n":len(sum(q.values(),[])),**{nm:float(np.mean(sum([q.get(t,[]) for t in R],[]))) for nm,R in (("lag1_5",range(1,6)),("lag6_15",range(6,16)),("lag16_29",range(16,30)))}} for a,q in res.items()}
    rep["streams"]=streams(400,11)
    for a,q in rep["streams"].items():print(f"stream {a:9}",{k:round(v,3) for k,v in q.items()},flush=True)
    print("cued trial top1",np.mean(cueT))
    # --- live check: one real sequential pass with s updated inside the loop
    g=random.Random(3);agree=[];held=[];s=0.
    with H(0.,bare) as hh,torch.inference_mode():
        for t in range(120):
            rule=(t//40)%2;k="cue" if t%40==0 else g.choice(["bare","bare","wrong","prose"]);u=g.randrange(33);v=g.randrange(len(words));pl=g.randrange(len(pr))
            tx={"cue":cue_prompt(rows[u][0],list(CUES.values())[rule]),"bare":prompt(rows[u][0]),"wrong":cue_prompt(rows[u][0],words[v]),"prose":pr[pl]}[k]
            hh.mem=s;ii,mask,rr,ll=net.inputs([tx]);top=int(net.model.lm_head(net.base(input_ids=ii,attention_mask=mask,use_cache=False).last_hidden_state[rr,ll]).argmax(-1));c,sg,_=hh.last
            if c.any():s=float(sg[0,int(torch.nonzero(c[0])[-1])])
            held.append(s==(1. if rule==0 else -1.))
            if k=="bare":agree.append((top==int((A if rule==0 else B)[1][u]),top==int(A[2][u,rule])))
    rep["live"]={"memory_correct":float(np.mean(held)),"same_token_as_table":float(np.mean([a for a,_ in agree])),"top1":float(np.mean([b for _,b in agree])),"bare_trials":len(agree)};print("live",rep["live"],flush=True)
    # --- Exp 2: Phase 4A controllers, frozen, choose the operation; no cue anywhere
    sys.path.append(str(CT.resolve()));import reversal as RV
    keep=A[2][:,0]!=A[2][:,1];pool=RV.Pool(A[2][keep],np.stack([A[1],B[1]],1)[keep]);body=pool.accuracy_matrix();rep["body_matrix"]=body.tolist();print("SmolLM body P(correct | chosen op, true rule)",body.round(3).tolist(),"states",int(keep.sum()))
    J=json.loads((CT/"results/phase4a/summary.json").read_text());hz,no=float(J["settings"]["hazard"]),float(J["settings"]["noise"]);rep["feedback"]={}
    for nm in ("fixed","adaptive","last_evidence","bayes","ablated","shuffled"):
        out=[]
        for q in J["runs"]:
            sc=RV.scenario(np.random.default_rng(77+q["seed"]),256,256,len(pool.targets),hz,no)
            if nm in ("fixed","adaptive","ablated","shuffled"):
                M=RV.ErrorController("fixed" if nm=="fixed" else "adaptive")
                for k,v in q["weights"][M.mode].items():M.params[k].data=np.array(v)
            else:M=RV.LastEvidence(no) if nm=="last_evidence" else RV.BayesController(hz,no+(1-2*no)*body)
            z=RV.evaluate(M,pool,sc,nm if nm in ("ablated","shuffled") else "normal",seed=99);out.append([z["rule_accuracy"],z["payload_accuracy"],z["false_switch"]])
        rep["feedback"][nm]=np.mean(out,0).tolist();print(f"feedback {nm:14} right operation {np.mean(out,0)[0]:.3f} SmolLM answer top1 {np.mean(out,0)[1]:.3f} false switch {np.mean(out,0)[2]:.3f}",flush=True)
    od=Path("runs")/(time.strftime("%Y%m%d-%H%M%S")+"_md_memory");od.mkdir();serialize(od/"report.json",rep);np.savez_compressed(od/"query_gate.npz",kq=kq,tq=tq,bare=bare);net.close();print("Saved",od,f"{time.time()-t0:.0f}s")
if __name__=="__main__":main(*sys.argv[1:])
