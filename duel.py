"""Matched country-to-city operation transfer, with validation-only socket search."""
import argparse, gc, hashlib, json, random, time
from pathlib import Path
import numpy as np
from bridge import fit, delta, quality, match
from calibration import calibration_samples
from tasks import prompt, few, clean_lines, NOUNS
from portable import batches, noun_states, noun_check, save_library, serialize
from duel_data import OPS,CUE,ROWS,SENSITIVE,split,blocked

def eligible(net,rows):
    return [r for r in rows if all(net.continuation_ids(prompt(r[0]),y) is not None for y in r[1:])]

def icl(net,rows,fit_rows,op,seed):
    j=1+OPS.index(op)
    return [CUE[op]+"\n\n"+few(r[0],[(q[0],q[j]) for q in random.Random(f"{seed}:{r[0]}").sample(
                [q for q in fit_rows if q[0]!=r[0]],min(5,len(fit_rows)-(r[0] in {q[0] for q in fit_rows})))])
            for i,r in enumerate(rows)]

def score(net,rows,texts,batch,edit=None):
    """Two complete strings per identical query, no candidates written into the prompt."""
    inputs=[p for p in texts for _ in range(2)]
    answers=[s for r in rows for s in r[1:]]
    out=[]
    for i in range(0,len(inputs),batch):
        out.extend(net.continuations(inputs[i:i+batch],answers[i:i+batch],edit))
    return np.array([x["lp"] for x in out]).reshape(-1,2),out

def joint(a,b):
    # a and b each hold both candidate log probabilities. Positive margin
    # means capital; negative means largest. Same exact input and candidates.
    ma=a[:,0]-a[:,1];mb=b[:,1]-b[:,0]
    return {"n":len(a),"capital":float(np.mean(ma>0)),"largest":float(np.mean(mb>0)),
            "both":float(np.mean((ma>0)&(mb>0))),
            "capital_margin":float(ma.mean()),"largest_margin":float(mb.mean()),
            "selectivity":float((ma+mb).mean())}

def rank_validation(s):
    # First require joint wins, then balanced endpoint accuracy, then
    # mean signed margin. No map and no held-out test data involved.
    return (s["both"],min(s["capital"],s["largest"]),s["selectivity"])

def gate(s,args):
    return s["n"]>=args.min_val and s["both"]>=args.joint_gate and min(s["capital"],s["largest"])>=args.arm_gate

def scan(net,splits,args,which):
    fr=splits["fit"];val=eligible(net,splits["val"])
    # Discard both candidate rows when either cannot be scored.
    for op in OPS:
        val=[r for r,p in zip(val,icl(net,val,fr,op,args.seed+321))
             if all(net.continuation_ids(p,y) is not None for y in r[1:])]
    # The demonstrations are deterministic and recomputed for the final paired set.
    # Filtering is not based on output quality.
    if len(val)<args.min_val:
        return None,{"gate":False,"reason":"insufficient paired tokenization","eligible_val":len(val)}
    vp=[prompt(r[0]) for r in val]
    fitp=[prompt(r[0]) for r in fr]
    given=args.source_blocks if which=="source" else args.recipient_blocks
    blocks=sorted(set(given or [round((net.n-1)*f) for f in (.44,.51,.58,.64,.67,.71,.75)]))
    if any(b<0 or b>=net.n-1 for b in blocks):
        raise ValueError("scan blocks must precede the final block")
    base,_=score(net,val,vp,args.batch)
    ref={}
    for op in OPS:
        p=icl(net,val,fr,op,args.seed+321)
        if not all(net.continuation_ids(q,y) is not None for q,r in zip(p,val) for y in r[1:]):
            return None,{"gate":False,"reason":"ICL tokenization after filtering","eligible_val":len(val)}
        ref[op],_=score(net,val,p,args.batch)
    ref_score=joint(ref["capital"],ref["largest"])
    bare,_=batches(net,fitp,blocks,batch=args.batch)
    pulses={};cues={}
    for op in OPS:
        st,_=batches(net,icl(net,fr,fr,op,args.seed+100),blocks,batch=args.batch)
        cue,_=batches(net,[CUE[op]+"\n\n"+p for p in fitp],blocks,batch=args.batch)
        pulses[op]={b:(st[b]-bare[b]).mean(0) for b in blocks}
        cues[op]={b:(cue[b]-bare[b]).mean(0) for b in blocks}
    scored=[];best=None
    for b in blocks:
        raw={op:pulses[op][b] for op in OPS}
        if args.centered:
            mean=(raw["capital"]+raw["largest"])/2
            raw={op:v-mean for op,v in raw.items()}
        for scale in args.doses:
            pred={op:score(net,val,vp,args.batch,(b,raw[op]*scale))[0] for op in OPS}
            s=joint(pred["capital"],pred["largest"])
            row={"block":b,"dose":scale,**s}
            scored.append(row)
            if best is None or rank_validation(s)>rank_validation(best[0]):
                best=(row,{op:v*scale for op,v in raw.items()}, {op:cues[op][b]*scale for op in OPS})
        print(which,"native block",b,"best joint",max(x["both"] for x in scored if x["block"]==b),flush=True)
    row,vecs,cuevec=best
    # Both ICL and native pulses must validate. No choice from test.
    report={"gate":gate(row,args) and gate(ref_score,args),"eligible_val":len(val),
            "val_countries":[r[0] for r in val],"bare":joint(base,base),"icl":ref_score,
            "selected":row,"grid":scored}
    return (row["block"],vecs,cuevec),report

def test_arms(net,rows,arms,block,args):
    p=[prompt(r[0]) for r in rows]
    metrics={};trials={};baseline=None
    for name,pair in arms.items():
        a,ar=score(net,rows,p,args.batch,None if pair is None else (block,pair["capital"]))
        b,br=score(net,rows,p,args.batch,None if pair is None else (block,pair["largest"]))
        metrics[name]=joint(a,b)
        if name=="bare":baseline=a
        metrics[name]["capital_lift"]=float((a[:,0]-baseline[:,0]).mean())
        metrics[name]["largest_lift"]=float((b[:,1]-baseline[:,1]).mean())
        safe=np.array([r[0] not in SENSITIVE for r in rows])
        if safe.any():metrics[name]["core_subset"]=joint(a[safe],b[safe])
        tr=[]
        for i,r in enumerate(rows):
            row={"country":r[0],"capital":r[1],"largest":r[2],"definition_sensitive":r[0] in SENSITIVE,
                 "under_capital":dict(zip(OPS,ar[i*2:i*2+2])),
                 "under_largest":dict(zip(OPS,br[i*2:i*2+2])),
                 "capital_margin":float(a[i,0]-a[i,1]),"largest_margin":float(b[i,1]-b[i,0]),
                 "capital_lift":float(a[i,0]-baseline[i,0]),"largest_lift":float(b[i,1]-baseline[i,1]),
                 "crossover":bool((a[i,0]>a[i,1]) and (b[i,1]>b[i,0]))}
            tr.append(row)
        trials[name]=tr
    return metrics,trials

def main(args):
    rng=np.random.default_rng(args.seed)
    splits=split(args.seed)
    if args.toy:
        from duel_toy import DuelToy
        factory=lambda name:DuelToy(name,args.seed,ROWS)
        lines=[f"neutral corpus synthetic sample entry {i} context note" for i in range(250)]
    else:
        from model import HF
        factory=lambda name:HF(name,args.device,args.dtype)
        if not args.calib_file:raise SystemExit("Supply --calib-file (reuse NotARepo corpus).")
        lines=Path(args.calib_file).read_text(encoding="utf-8",errors="ignore").splitlines()
    clean=clean_lines(lines,blocked())
    random.Random(args.seed+99).shuffle(clean)
    fl,hl,_,cal=calibration_samples(clean,args.max_lines,args.fit_anchors,args.held_anchors,0,64)
    cal.update(clean_lines=len(clean),fit_sha256=hashlib.sha256("\n".join(fl).encode()).hexdigest(),
               held_sha256=hashlib.sha256("\n".join(hl).encode()).hexdigest())
    out=Path(args.out)/(time.strftime("%Y%m%d-%H%M%S")+"_"+f"city_duel_s{args.seed}")
    out.mkdir(parents=True,exist_ok=False)
    report={"status":"partial","synthetic":args.toy,"config":vars(args),"splits":splits,"calibration":cal,"gates":[]}
    def save(phase):
        report["phase"]=phase;serialize(out/"report.json",report)
    save("design")
    A=factory(args.donor)
    if not args.toy:A.validate_continuations()
    source,sv=scan(A,splits,args,"source")
    report["source"]={"model":A.name,"revision":A.revision,"validation":sv}
    if not sv["gate"]:report["gates"].append("source native validation failed")
    save("source_validation")
    if source and (sv["gate"] or args.diagnostic):
        a,pA,cueA=source
        source_meta={"model":A.name,"revision":A.revision,"block":a,"dose":1.0,
                     "seed":args.seed,"task":"city_duel","source_only":True,
                     "prompt":"Input: {input}\nResult:","synthetic":args.toy}
        save_library(out/"source_library.npz",pA,source_meta)
        nwords=[w for w in NOUNS if A.token("Object:",w) is not None]
        AN=noun_states(A,a,nwords,args.batch) if nwords else np.empty((0,A.h),np.float32)
        x=A.anchors(fl,(a,),args.batch)[a];xh=A.anchors(hl,(a,),args.batch)[a]
    A.close();del A;gc.collect()
    B=factory(args.recipient)
    if not args.toy:B.validate_continuations()
    recipient,bv=scan(B,splits,args,"recipient")
    report["recipient"]={"model":B.name,"revision":B.revision,"validation":bv}
    if not bv["gate"]:report["gates"].append("recipient native validation failed")
    save("recipient_validation")
    if not (source and recipient and (sv["gate"] and bv["gate"] or args.diagnostic)):
        report["status"]="native_gate_failed";report["interpretation"]="no_reading";save("stopped_before_transfer")
        B.close();print("NO READING: native gate failed. Saved",out);return out
    b,pB,cueB=recipient
    y=B.anchors(fl,(b,),args.batch)[b];yh=B.anchors(hl,(b,),args.batch)[b]
    m=fit(x,y,args.rank,args.ridge);q=quality(m,xh,yh)
    report["map"]={"source_block":a,"recipient_block":b,"quality_r2_standardized":q}
    np.savez(out/"map_early.npz",**m)
    del x,xh,y,yh
    if q<args.map_gate:report["gates"].append("neutral map held-out quality failed")
    inds=[i for i,w in enumerate(nwords) if B.token("Object:",w) is not None]
    words=[nwords[i] for i in inds]
    perm=rng.permutation(B.h);sign=rng.choice([-1.,1.],B.h)
    if len(words)>=4:
        native=noun_states(B,b,words,args.batch)
        v=np.stack([match(delta(m,AN[i]),float(np.linalg.norm(native[j]))) for j,i in enumerate(inds)])
        sh=v[:,perm]*sign
        nc={"n":len(words),"native":noun_check(B,b,words,native,args.batch),
            "mapped":noun_check(B,b,words,v,args.batch),"shuffled":noun_check(B,b,words,sh,args.batch)}
        report["noun_control"]=nc
        if None in (nc["native"],nc["mapped"],nc["shuffled"]) or nc["native"]<=1/len(words) or nc["mapped"]<=max(nc["shuffled"],1/len(words)):
            report["gates"].append("noun bridge control failed")
    else:report["gates"].append("too few shared noun controls")
    # Freeze all directions before looking at test. No recipient task norm/dose tuning.
    mapped={op:delta(m,pA[op]) for op in OPS}
    cue={op:delta(m,cueA[op]) for op in OPS}
    other={"capital":"largest","largest":"capital"}
    norm={op:float(np.linalg.norm(mapped[op])) for op in OPS}
    common=(mapped["capital"]+mapped["largest"])/2
    arms={"bare":None,"native":pB,"mapped":mapped,
          "wrong_raw":{op:mapped[other[op]] for op in OPS},
          "wrong_equal_norm":{op:match(mapped[other[op]],norm[op]) for op in OPS},
          "common":{op:common for op in OPS},
          "cue_only_mapped":cue,
          "cue_only_equal_norm":{op:match(cue[op],norm[op]) for op in OPS},
          "shuffled":{op:mapped[op][perm]*sign for op in OPS}}
    if pA["capital"].shape==(B.h,):
        arms["untransported"]={op:match(pA[op],norm[op]) for op in OPS}
    # Independent random axes but preserve the two directions' relative angle.
    # This avoids making random unnecessarily easy to beat.
    rand=np.linalg.qr(rng.normal(size=(B.h,2)))[0]
    cosine=float(np.clip(np.dot(mapped["capital"],mapped["largest"])/max(norm["capital"]*norm["largest"],1e-12),-1,1))
    arms["random"]={"capital":norm["capital"]*rand[:,0],
                    "largest":norm["largest"]*(cosine*rand[:,0]+np.sqrt(max(0,1-cosine*cosine))*rand[:,1])}
    report["norms"]={op:{"source":float(np.linalg.norm(pA[op])),"mapped":norm[op],"native":float(np.linalg.norm(pB[op]))} for op in OPS}
    save_library(out/"mapped_library.npz",mapped,{"model":B.name,"revision":B.revision,"block":b,
                    "source_model":args.donor,"seed":args.seed,"task":"city_duel","dose_applied":1.0,
                    "source_only":False,"prompt":"Input: {input}\nResult:","synthetic":args.toy})
    rows=eligible(B,splits["test"])
    if len(rows)<args.min_val:
        report["gates"].append("insufficient test pairs")
        report["status"]="test_gate_failed";save("stopped");B.close();return out
    metrics,trials=test_arms(B,rows,arms,b,args)
    report["results"]=metrics;report["eligible_test"]=len(rows)
    report["excluded_test"]=[r[0] for r in splits["test"] if r not in rows]
    report["status"]="complete"
    if args.toy:report["gates"].append("SYNTHETIC constructed backend: not language-model evidence")
    report["interpretation"]="diagnostic_only" if report["gates"] else "checks_passed_not_a_statistical_verdict"
    serialize(out/"trials.json",trials);save("test")
    B.close()
    print(json.dumps({"gates":report["gates"],"results":metrics},indent=2))
    print("Saved",out,flush=True)
    return out

def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--donor",default="Qwen/Qwen3-1.7B")
    p.add_argument("--recipient",default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--calib-file");p.add_argument("--out",default="runs")
    p.add_argument("--seed",type=int,default=0);p.add_argument("--batch",type=int,default=4)
    p.add_argument("--source-blocks",nargs="+",type=int);p.add_argument("--recipient-blocks",nargs="+",type=int)
    p.add_argument("--doses",nargs="+",type=float,default=[.5,1.,1.5])
    p.add_argument("--rank",type=int,default=256);p.add_argument("--ridge",type=float,default=.05)
    p.add_argument("--fit-anchors",type=int,default=16384);p.add_argument("--held-anchors",type=int,default=4096)
    p.add_argument("--max-lines",type=int,default=20000);p.add_argument("--map-gate",type=float,default=.1)
    p.add_argument("--min-val",type=int,default=5);p.add_argument("--joint-gate",type=float,default=.5)
    p.add_argument("--arm-gate",type=float,default=.65)
    p.add_argument("--device",default="auto");p.add_argument("--dtype",choices=["auto","float32","float16","bfloat16"],default="auto")
    p.add_argument("--centered",action="store_true",help="separate exploratory run; contrast around mean ICL pulse")
    p.add_argument("--diagnostic",action="store_true",help="continue after failed native gate, never claim a decisive result")
    p.add_argument("--toy",action="store_true")
    a=p.parse_args(argv)
    if min(a.batch,a.rank,a.fit_anchors,a.held_anchors,a.max_lines,a.min_val)<1 or a.ridge<=0 or min(a.doses)<=0:
        p.error("positive batch/rank/anchors/lines/doses/ridge/min-val required")
    if any(not 0<x<=1 for x in (a.joint_gate,a.arm_gate)):p.error("gates must be in (0,1]")
    return a

if __name__=="__main__":main(parse())
