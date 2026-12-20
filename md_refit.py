"""Refit ONLY the gate reads (closed form) with many wrong words and several wordings. m, d, strengths, neurons frozen.
Fit: 8 fit countries, 3 wordings, FIT words. Settings and cutoffs: validation countries, VAL words. Test: US states
("US state of" never used in fitting), TEST words never used before anywhere, lookalikes of blick/vurn, earlier words."""
import itertools,random,sys,time
from pathlib import Path
import numpy as np,torch
from compile_gated import Patch,CUES,NULL_CUE,EXTRA_CUE,cue_prompt,paired_rows,prose_kl,capture
from duel_data import split,blocked
from frozen_state_eval import STATES,NEW_CUES,load_frozen,fresh_prose
from gated_math import fit_keys,fit_product_up,coefficients,write_geometry
from md_scale import run
from md_threshold import Hard,NONCE,REAL,AM,AD
from portable import serialize
from tasks import prompt,clean_lines
WRAP=("{}","the country of {}","the nation called {}")
FIT=("drask plim blorn crant vesk mard tolk frim gorse lunt sabe pring hulb wexel dript zorn kelb strim nofe jurd plaff cribe smolt "
     "varn blunt brisk vern stick churn wander chair river nine orange paper window doctor silver quiet jump write number city answer "
     "north money summer bread engine letter shadow crisp flint grove").split()
VAL="thrup yelm gask brund slick virn clup mosk dreft lamp garden twelve purple teacher walk".split()
TEST="gribble snaft hovel pelk zund twirm quosh brelt frob lisk narv opple stend cridge wumph yalt jorb skeld plonk vosh".split()
TREAL="horse eleven yellow kitchen dance winter butter pencil laugh mountain".split()
LOOK="block black blink flick brick click burn urn turn vurt".split()
assert not (set(FIT)|set(VAL))&(set(TEST)|set(TREAL)|set(LOOK)|set(NONCE)|set(REAL)|set(NEW_CUES))

def recs(net,rows,words,prose,per,seed):
    rng=random.Random(seed);o=[]
    for r in rows:
        for W in WRAP:
            x=W.format(r[0])
            for s,op in ((1.,"capital"),(-1.,"largest")):
                p=cue_prompt(x,CUES[op]);n=len(net.enc(p))-1;o.append((p,n,1.,s,"positive"))
                for a in r[1:]:
                    if net.continuation_ids(p,a) is not None:o.append((p+" "+a,n,1.,s,"answer_suffix_negative"))
            o+=[(q,-1,0.,0.,"uncued") for q in [prompt(x)]+[cue_prompt(x,c) for c in rng.sample(words,per)]]
    return o+[(s,-1,0.,0.,"prose") for s in prose]

def main(rundir,calib,nprose="600"):
    t0=time.time();r,meta,ids,w,old,values,sha=load_frozen(rundir)
    from model import HF
    net=HF(meta["model"]);b=meta["block"];mlp=net.layers[b].mlp
    for k,v in (("gate",mlp.gate_proj.weight[ids,:]),("up",mlp.up_proj.weight[ids,:]),("down",mlp.down_proj.weight[:,ids])):
        if not np.array_equal(v.float().cpu().numpy(),old[k]):raise ValueError("checkpoint rows differ: "+k)
    m=(values["capital"]+values["largest"])/2;d=(values["capital"]-values["largest"])/2;M,D=AM*m,AD*d
    al0=r["effective_gate"]["alpha"];k0=w["gate"][0]/al0;ks=w["up"][1]
    base=blocked()|set(CUES.values())|{"drask","plim"};seed=r["config"]["seed"]
    L=clean_lines(Path(calib).read_text(encoding="utf-8",errors="ignore").splitlines(),base);random.Random(seed).shuffle(L)
    L=list(dict.fromkeys(" ".join(x.split()[:32]) for x in L))
    nprose=int(nprose);FP,VP=(L[:64],L[64:88]) if nprose==64 else (L[400:400+nprose],L[1400:1600])  # test prose: L[112:...] and L[1700:2000]
    sp=split(0);mention=["The word {} appears in this sentence.".format(c) for c in CUES.values()]
    x,y,h,_=capture(net,mlp,recs(net,paired_rows(net,sp["fit"]),FIT,FP+mention,14,1),16,True)
    xv,yv,hv,_=capture(net,mlp,recs(net,paired_rows(net,sp["val"]),VAL,VP+mention,15,2),16,True)
    P,H=yv[:,0]>0,hv;print(f"captured fit {x.shape} (right {int((y[:,0]>0).sum())}, hard wrong {int(h.sum())}) val {xv.shape} {time.time()-t0:.0f}s",flush=True)
    def sep(k):g=xv@k;return float(g[P].min()),float(g[~P].max())
    best=None;bs=None;log={}
    for rg,off in itertools.product((.01,.05,.2,1.),(0.,-.5)):
        K=fit_keys(x,y,rg,hard=h,off_target=off);lo,hi=sep(K[0]);log[f"gate_r{rg}_off{off}"]=[lo,hi]
        if best is None or lo-hi>best[0]:best=(lo-hi,K[0],rg,off,lo,hi)
        for al in (4.,8.):
            up=fit_product_up(x,y,K,al,1.,rg,h);q=write_geometry(coefficients(xv,K,al,up),yv,hv,M,D)
            e=max(q["positive_relative_error_mean"]/.2,q["hard_negative_max"]/.09,q["negative_q95"]/.05);log[f"soft_r{rg}_off{off}_a{al}"]=q
            if bs is None or e<bs[0]:bs=(e,K[0],al,up,f"r{rg} off{off} a{al}",q)
    lo0,hi0=sep(k0);tau0=(lo0+hi0)/2;tau1=(best[4]+best[5])/2
    print(f"val separation  old gate right>={lo0:.3f} wrong<={hi0:.3f}  new gate right>={best[4]:.3f} wrong<={best[5]:.3f} (ridge {best[2]} off {best[3]})")
    print("soft choice",bs[4],{k:round(v,3) for k,v in bs[5].items()},flush=True)
    silu=lambda z:z/(1+np.exp(-z));new={"gate":np.stack([bs[2]*bs[1]]*2).astype(np.float32),"up":bs[3],"down":np.stack([M,D],1).astype(np.float32)/silu(bs[2])}
    def hard(k,t):return Hard(mlp,ids,{**w,"gate":np.stack([al0*k]*2)},m,d,t,al0)
    ARMS={"old_soft":lambda:Patch(mlp,ids,{**w,"down":w["down"]*np.array([AM,AD],np.float32)}),"old_hard_newcut":lambda:hard(k0,tau0),
          "new_soft":lambda:Patch(mlp,ids,new),"new_hard":lambda:hard(best[1],tau1)}
    G={"fresh_nonsense":TEST,"fresh_real":TREAL,"lookalike":LOOK,"earlier":[*NEW_CUES,*NONCE,*REAL],"no_cue":[None]}
    rep={"tau":[tau0,tau1],"val":[[lo0,hi0],best[4:6]],"selection":log,"soft_choice":bs[4],"results":{},"prose":{}}
    for k,f in (("plain","{}"),("typed","US state of {}")):
        rows=[(f.format(q[0]),*q[1:]) for q in STATES];z=rep["results"][k]={}
        T=[(g,c,q[0]) for g,cs in G.items() for c in cs for q in rows];texts=[prompt(x) if c is None else cue_prompt(x,c) for _,c,x in T]
        KL={a:[] for a in ARMS};FL={a:[] for a in ARMS};gr=[]
        order=sorted(range(len(texts)),key=lambda i:len(net.enc(texts[i])))
        with torch.inference_mode():
            for i in range(0,len(order),66):
                ii,mask,rr,ll=net.inputs([texts[j] for j in order[i:i+66]]);box={}
                f_=lambda:net.model.lm_head(net.base(input_ids=ii,attention_mask=mask,use_cache=False).last_hidden_state[rr,ll]).float().log_softmax(-1)
                hk=mlp.register_forward_pre_hook(lambda mod,a:box.__setitem__("x",a[0]));l0=f_();hk.remove()
                X=box["x"][rr,ll].float().cpu().numpy();gr.append(np.stack([X@k0,X@best[1]],1))
                for a,mk in ARMS.items():
                    with mk():l1=f_()
                    KL[a]+=(l0.exp()*(l0-l1)).sum(1).tolist();FL[a]+=(l0.argmax(1)!=l1.argmax(1)).tolist()
        lab=np.array([T[j][0] for j in order]);wd=np.array([str(T[j][1]) for j in order]);gr=np.concatenate(gr)
        for a,mk in ARMS.items():
            with mk():q,_=run(net,rows,b,66)
            z[a]={"right":q,"wrong":{}};print(f"{k:6}{a:16} both {q['both']*33:.0f}/33 top1 {q['top1']:.2f} lp {q['correct_lp']:.2f}",end=" |")
            for g in G:
                s=lab==g;e={"kl":float(np.mean(np.array(KL[a])[s])),"flip":float(np.mean(np.array(FL[a])[s]))}
                if "hard" in a:e["fires"]=float((gr[s,int(a[:3]=="new")]>(tau1 if a[:3]=="new" else tau0)).mean())
                z[a]["wrong"][g]=e;print(f" {g} {e['kl']:.2f}/{e['flip']:.0%}"+(f"/fires {e['fires']:.0%}" if "fires" in e else ""),end=";")
            print(flush=True)
        z["worst_words_new"]=sorted(((float((gr[wd==c,1]>tau1).mean()),c) for c in set(wd)),reverse=True)[:8];print("   new gate fires most on",z["worst_words_new"])
        from md_threshold import reads
        for nm,fn in (("right",lambda x,c:cue_prompt(x,c)),("alt_template",lambda x,c:cue_prompt(x,c,True))):
            t=[fn(q[0],c) for q in rows for c in CUES.values()];g0,_=reads(net,mlp,t,k0,ks);g1,_=reads(net,mlp,t,best[1],ks)
            z["fires_"+nm]=[float((g0>tau0).mean()),float((g1>tau1).mean())];print(f"   {nm}: fires old {z['fires_'+nm][0]:.0%} new {z['fires_'+nm][1]:.0%}",flush=True)
    pr=fresh_prose(calib,seed);rep["prose_fit_lines"]=nprose;assert not set(pr)&set(FP+VP)
    for a,mk in ARMS.items():rep["prose"][a]=[prose_kl(net,mk(),pr,4),prose_kl(net,mk(),L[1700:2000],32)];print("prose",a,*[(round(q["kl_per_token"],6),round(q["ppl_ratio"],5)) for q in rep["prose"][a]],flush=True)
    out=Path("runs")/(time.strftime("%Y%m%d-%H%M%S")+"_md_refit");out.mkdir();serialize(out/"report.json",rep)
    np.savez_compressed(out/"new_gate.npz",hard_key=best[1],hard_tau=tau1,ks=ks,M=M,D=D,indices=np.array(ids),**new);net.close();print("Saved",out,f"{time.time()-t0:.0f}s")
if __name__=="__main__":main(*sys.argv[1:])
