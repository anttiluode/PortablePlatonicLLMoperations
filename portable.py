"""Portable instruction library and causal transfer benchmark. Run --help."""
import argparse, json, random, time, gc, hashlib
from pathlib import Path
import numpy as np
from bridge import fit,delta,quality,match,shuffled
from calibration import calibration_samples
from tasks import OPS, R, NOUNS, prompt,few,selection,skills,barred_words,clean_lines

def lp(logits):
    x=logits-np.max(logits,axis=-1,keepdims=True)
    return x-np.log(np.exp(x).sum(-1,keepdims=True))

def batches(net,texts,blocks=(),inject=None,batch=4):
    states={b:[] for b in blocks}; logits=[]
    for i in range(0,len(texts),batch):
        edit=None if inject is None else (inject[0],inject[1] if np.ndim(inject[1])==1 else inject[1][i:i+batch])
        s,l=net.run(texts[i:i+batch],blocks,edit)
        for b in states: states[b].append(s[b])
        logits.append(l)
    return {b:np.concatenate(s) for b,s in states.items()},np.concatenate(logits)

def demos_for(spec,x,seed):
    pool=[(a,b) for a,b,_ in spec["demos"] if a!=x]
    if not pool: raise ValueError("no demonstrations distinct from query")
    return random.Random(seed).sample(pool,min(5,len(pool)))

def eligible(net,rows):
    return [(x,y,f,net.token(prompt(x),y)) for x,y,f in rows if net.token(prompt(x),y) is not None]

def extract(net,spec,block,seed,batch):
    rows=spec["fit"]; bare=[prompt(x) for x,_,_ in rows]
    shown=[few(x,demos_for(spec,x,seed+i)) for i,(x,_,_) in enumerate(rows)]
    b,_=batches(net,bare,(block,),batch=batch)
    f,_=batches(net,shown,(block,),batch=batch)
    # No test answers, no success-filtering on test operands, no receiver oracle.
    return (f[block]-b[block]).mean(0)

def score(net,rows,logits,baseline=None,alternatives=None):
    if not rows: return []
    p=lp(logits);base=lp(baseline) if baseline is not None else p
    out=[]
    for i,(x,y,f,t) in enumerate(rows):
        top=int(logits[i].argmax()); a=None if alternatives is None else alternatives[i]
        out.append({"input":x,"answer":y,"family":f,"target_id":int(t),"top_id":top,
                    "top":net.decode(top),"hit":bool(top==t),"lp":float(p[i,t]),
                    "lift":float(p[i,t]-base[i,t]),
                    "margin":None if a is None else float(p[i,t]-p[i,a]),
                    "forced_hit":None if a is None else bool(p[i,t]>p[i,a])})
    return out

def summary(rows):
    if not rows:return {"n":0}
    out={"n":len(rows),"top1":float(np.mean([r["hit"] for r in rows])),
         "mean_lift":float(np.mean([r["lift"] for r in rows]))}
    if rows[0]["margin"] is not None:
        out.update(forced=float(np.mean([r["forced_hit"] for r in rows])),
                   margin=float(np.mean([r["margin"] for r in rows])))
    return out

def alternatives(net,op,rows):
    if op not in OPS:return None
    return [net.token(prompt(x),x.split(", ")[-1 if op=="first" else 0]) for x,_,_,_ in rows]

def rows_for(net,op,rows):
    v=eligible(net,rows)
    if op in OPS:
        v=[r for r in v if (a:=alternatives(net,op,[r])[0]) is not None and a!=r[3]]
    return v

def native_validation(net,ops,specs,pulses,block,args):
    result={}
    for op in ops:
        rows=rows_for(net,op,specs[op]["val"])
        if not rows: result[op]={"n":0};continue
        texts=[prompt(x) for x,_,_,_ in rows];alt=alternatives(net,op,rows)
        _,base=batches(net,texts,batch=args.batch)
        _,native=batches(net,texts,inject=(block,pulses[op]*args.dose),batch=args.batch)
        icl=[few(x,demos_for(specs[op],x,args.seed+100+i)) for i,(x,_,_,_) in enumerate(rows)]
        _,icl_logits=batches(net,icl,batch=args.batch)
        # Explicitly verify that the same target ID denotes a single token in the ICL prompt.
        icl_rows=[(i,r) for i,r in enumerate(rows) if net.token(icl[i],r[1])==r[3]]
        sr=score(net,rows,native,base,alt)
        ir=score(net,[r for _,r in icl_rows],icl_logits[[i for i,_ in icl_rows]],
                 base[[i for i,_ in icl_rows]],None if alt is None else [alt[i] for i,_ in icl_rows])
        result[op]={"n":len(rows),"bare":summary(score(net,rows,base,base,alt)),
                    "pulse":summary(sr),"icl":summary(ir)}
    return result

def lexical_match(net,text,block,token,response,baseline,target,args):
    """Match actual source log-prob lift using the true local gradient and a
    predeclared scalar grid. Validation is per source collision, never receiver."""
    raw=net.gradient(text,block,token)
    n=float(np.linalg.norm(response))
    if not np.all(np.isfinite(raw)) or np.linalg.norm(raw)<1e-10 or n<1e-10:
        return np.zeros_like(response),{"valid":False,"reason":"zero gradient or delta"}
    direction=match(raw,n)
    grid=np.array([0.,.0625,.125,.25,.5,1.,2.,4.,8.],np.float32)
    _,l=batches(net,[text]*len(grid),inject=(block,grid[:,None]*direction),batch=args.batch)
    lifts=lp(l)[:,token]-baseline
    idx=int(np.argmin(np.abs(lifts-target)))
    err=float(abs(lifts[idx]-target))
    valid=bool(target>.10 and err<=max(.25,.10*abs(target)))
    return grid[idx]*direction,{"valid":valid,"target_lift":float(target),"lexical_lift":float(lifts[idx]),"error":err,"dose":float(grid[idx]),"response_norm":n}

def collision_responses(net,ops,pulses,early,late,collision,args):
    result={op:[] for op in ops}
    # A and B have identical query, correct answer and bare prompt.
    # No cherry picking by successful donor outcome.
    for x,y,f in collision:
        text=prompt(x);t=net.token(text,y)
        if t is None:continue
        clean,c=batches(net,[text],(late,),batch=args.batch)
        base=float(lp(c)[0,t])
        for op in ops:
            st,l=batches(net,[text],(late,),inject=(early,pulses[op]*args.dose),batch=args.batch)
            d=st[late][0]-clean[late][0]
            # Reinject delta to measure the actual local output effect.
            _,re=net.run([text],inject=(late,d))
            wanted=float(lp(re)[0,t]-base)
            g,meta=lexical_match(net,text,late,t,d,base,wanted,args)
            result[op].append({"input":x,"answer":y,"delta":d,"lexical":g,"match":meta,
                     "donor_hit":int(l[0].argmax())==t,"reinjection_error":float(np.max(np.abs(re-l)))})
    return result

def noun_states(net,b,words,batch):
    st,_=batches(net,["Object: "+w for w in words],(b,),batch=batch)
    v=st[b];return v-v.mean(0)

def noun_check(net,b,words,vectors,batch):
    neutral="Object:"
    pairs=[(w,net.token(neutral,w)) for w in words]
    if any(t is None for w,t in pairs) or len({t for w,t in pairs})!=len(words):return None
    ids=[t for w,t in pairs]
    _,base=net.run([neutral])
    _,logits=batches(net,[neutral]*len(words),inject=(b,vectors),batch=batch)
    change=lp(logits)[:,ids]-lp(base)[0,ids]
    return float(np.mean(change.argmax(-1)==np.arange(len(words))))

def serialize(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def save_library(path,pulses,meta):
    np.savez_compressed(path,meta=np.array(json.dumps(meta)),**pulses)

def blocks(net,args,source):
    a=args.source if source else args.recipient_block
    b=args.late_source if source else args.late_recipient
    early=round(.64*(net.n-1)) if a is None else a
    late=round(.78*(net.n-1)) if b is None else b
    if not 0<=early<late<net.n: raise ValueError(f"{net.name}: require 0 <= early ({early}) < late ({late}) < {net.n}")
    return early,late

def lexical_valid(record):
    return bool(record["match"]["valid"] and record["reinjection_error"]<.75)

def main(args):
    rng=np.random.default_rng(args.seed)
    if args.task=="selection":specs,collision=selection(args.seed,args.items);requested=list(OPS)
    else:
        requested=list(R) if args.task=="skills" else [args.task]
        # Include another trained pulse as a wrong-operation control even for single-task runs.
        all_ops=list(R)
        specs,collision=skills(args.seed,all_ops if len(requested)>1 else [requested[0],next(o for o in all_ops if o!=requested[0])])
    ops=list(specs)
    if args.toy:
        if args.task!="selection":raise ValueError("--toy supports selection only")
        from toy import Toy
        factory=lambda name:Toy(name,args.seed)
        lines=[f"neutral corpus synthetic sample entry {i} context note" for i in range(200)]
    else:
        from model import HF
        factory=lambda name:HF(name,args.device,args.dtype)
        if not args.calib_file:raise SystemExit("Supply --calib-file calib.txt (reuse NotARepo corpus or run makecalib.py).")
        lines=Path(args.calib_file).read_text(encoding="utf-8",errors="ignore").splitlines()
    clean=clean_lines(lines,barred_words(specs,collision))
    random.Random(args.seed+99).shuffle(clean)
    fit_lines,held_lines,_,cal=calibration_samples(clean,args.max_lines,args.fit_anchors,args.held_anchors,0,64)
    cal.update(clean_lines=len(clean),fit_sha256=hashlib.sha256("\n".join(fit_lines).encode()).hexdigest(),
               held_sha256=hashlib.sha256("\n".join(held_lines).encode()).hexdigest())
    out=Path(args.out)/(time.strftime("%Y%m%d-%H%M%S")+"_"+args.task+f"_s{args.seed}")
    out.mkdir(parents=True,exist_ok=False)
    report={"config":vars(args),"status":"partial","synthetic":args.toy,"calibration":cal,
            "splits":specs,"gates":[]}
    def checkpoint(stage):
        report["completed_phase"]=stage;serialize(out/"partial_report.json",report)
    checkpoint("design")
    print("Donor:",args.donor,flush=True)
    A=factory(args.donor);a,al=blocks(A,args,True)
    pA={op:extract(A,specs[op],a,args.seed,args.batch) for op in ops}
    av=native_validation(A,requested,specs,pA,a,args)
    meta={"model":A.name,"revision":A.revision,"block":a,"dose":args.dose,"seed":args.seed,
          "task":args.task,"source_only":True,"prompt":"Input: {input}\nResult:"}
    save_library(out/"source_library.npz",pA,meta)
    report["source"]={"model":A.name,"revision":A.revision,"early":a,"late":al,"native_validation":av}
    late=collision_responses(A,ops,pA,a,al,collision,args) if collision else {}
    report["source_collisions"]={op:[{k:v for k,v in x.items() if k not in ("delta","lexical")} for x in rows] for op,rows in late.items()}
    noun_words=[w for w in NOUNS if A.token("Object:",w) is not None]
    A_anchors=A.anchors(fit_lines,(a,al) if collision else (a,),args.batch)
    A_held=A.anchors(held_lines,(a,al) if collision else (a,),args.batch)
    A_nouns=noun_states(A,a,noun_words,args.batch)
    A.close();del A;gc.collect()
    checkpoint("source_finished")
    print("Recipient:",args.recipient,flush=True)
    B=factory(args.recipient);b,bl=blocks(B,args,False)
    pB={op:extract(B,specs[op],b,args.seed,args.batch) for op in requested}
    bv=native_validation(B,requested,specs,pB,b,args)
    report["recipient"]={"model":B.name,"revision":B.revision,"early":b,"late":bl,"native_validation":bv}
    B_anchors=B.anchors(fit_lines,(b,bl) if collision else (b,),args.batch)
    B_held=B.anchors(held_lines,(b,bl) if collision else (b,),args.batch)
    maps={}
    for label,aa,bb in [("early",a,b)]+([("late",al,bl)] if collision else []):
        m=fit(A_anchors.pop(aa),B_anchors.pop(bb),args.rank,args.ridge)
        q=quality(m,A_held.pop(aa),B_held.pop(bb));maps[label]=m
        report.setdefault("map",{})[label]={"quality_r2_standardized":q,"source_block":aa,"recipient_block":bb}
        np.savez(out/f"map_{label}.npz",**m)
        if q<args.map_gate:report["gates"].append(f"{label} neutral map R2={q:.3f} below {args.map_gate}")
    del A_anchors,B_anchors,A_held,B_held
    early_map=maps["early"]
    mapped={op:delta(early_map,pA[op])*args.dose for op in ops}
    save_library(out/"mapped_library.npz",mapped,{"model":B.name,"revision":B.revision,"block":b,"dose_applied":args.dose,
                    "source_model":meta["model"],"seed":args.seed,"task":args.task,"source_only":False,
                    "prompt":meta["prompt"],"synthetic":args.toy})
    valid_n=[i for i,w in enumerate(noun_words) if B.token("Object:",w) is not None]
    words=[noun_words[i] for i in valid_n]
    if len(words)>=4:
        native=noun_states(B,b,words,args.batch)
        norms=np.linalg.norm(native,axis=1)
        V=np.stack([match(delta(early_map,A_nouns[i]),norms[j]) for j,i in enumerate(valid_n)])
        Sh=np.stack([match(shuffled(early_map,A_nouns[i],rng),norms[j]) for j,i in enumerate(valid_n)])
        report["noun_control"]={"n":len(words),"native":noun_check(B,b,words,native,args.batch),
             "mapped":noun_check(B,b,words,V,args.batch),"shuffled":noun_check(B,b,words,Sh,args.batch)}
        nc=report["noun_control"]
        if nc["native"] is None or nc["native"]<=1/len(words) or nc["mapped"] is None or nc["shuffled"] is None or nc["mapped"]<=max(nc["shuffled"],1/len(words)):report["gates"].append("early noun bridge did not beat shuffled/chance")
    else:report["gates"].append("too few shared single-token noun controls")
    for name,val in [("source",av),("recipient",bv)]:
        for op,v in val.items():
            metric="forced" if op in OPS else "top1"
            threshold=args.selection_gate if op in OPS else args.skill_gate
            if v.get("n",0)<4 or min(v.get("pulse",{}).get(metric,0),v.get("icl",{}).get(metric,0))<threshold:
                report["gates"].append(f"{name} {op} native validation failed ({metric})")
    if collision:
        for op,rs in late.items():
            if len(rs)<4 or np.mean([x["donor_hit"] for x in rs])<args.selection_gate:
                report["gates"].append(f"{op} donor collision competence failed")
            if sum(lexical_valid(x) for x in rs)<4:
                report["gates"].append(f"{op} fewer than 4 validated lexical matches; late lexical inference unresolved")
    checkpoint("maps_and_gates")
    result={}; trials={}
    for op in requested:
        print("Test:",op,flush=True)
        other=next(k for k in ops if k!=op)
        rows=rows_for(B,op,specs[op]["test"])
        if len(rows)<4:
            report["gates"].append(f"{op} fewer than 4 eligible held-out targets")
            continue
        x=[prompt(r[0]) for r in rows]; alt=alternatives(B,op,rows)
        _,base=batches(B,x,batch=args.batch)
        real=mapped[op]; n=float(np.linalg.norm(real))
        arm={"bare":None,"native":(b,pB[op]*args.dose),"mapped":(b,real),
             "wrong_operation":(b,match(mapped[other],n)),
             "wrong_operation_raw":(b,mapped[other]),
             "shuffled":(b,match(shuffled(early_map,pA[op],rng),n)),
             "random":(b,match(rng.normal(size=B.h),n))}
        if pA[op].shape==(B.h,):
            arm["untransported"]=(b,match(pA[op],n))
        valid=[]; donor_records=[]
        if collision and late[op] and len(late[op])==len(late[other]):
            # Fixed balanced source collision schedule, shared for both operations.
            ix=np.arange(len(rows))%len(late[op])
            records=[late[op][i] for i in ix];wrong=[late[other][i] for i in ix]
            if any(r["input"]!=w["input"] or r["answer"]!=w["answer"] for r,w in zip(records,wrong)):
                raise RuntimeError("collision pairs not aligned")
            m=maps["late"]
            v=np.stack([delta(m,r["delta"]) for r in records])
            wrong_mat=np.stack([delta(m,w["delta"]) for w in wrong])
            # Both raw wrong-op and equal-recipient-norm wrong-op arms.
            equal=np.stack([match(w,float(np.linalg.norm(z))) for z,w in zip(v,wrong_mat)])
            sh=np.stack([match(shuffled(m,r["delta"],rng),float(np.linalg.norm(z))) for r,z in zip(records,v)])
            lex=np.stack([delta(m,r["lexical"]) for r in records])
            arm.update(late_mapped=(bl,v),late_wrong_raw=(bl,wrong_mat),late_wrong_equal_norm=(bl,equal),
                       late_shuffled=(bl,sh),late_lexical_matched=(bl,lex))
            valid=[i for i,(r,w) in enumerate(zip(records,wrong)) if lexical_valid(r) and lexical_valid(w)]
            donor_records=[{"input":r["input"],"answer":r["answer"],"lexical_match":r["match"],
                            "paired_match":bool(i in valid)} for i,r in enumerate(records)]
        all_rows={}
        for name,edit in arm.items():
            if edit is None:l=base
            else:_,l=batches(B,x,inject=edit,batch=args.batch)
            all_rows[name]=score(B,rows,l,base,alt)
            if donor_records:
                for i,row in enumerate(all_rows[name]):row["collision"]=donor_records[i]
        result[op]={"test_total":len(specs[op]["test"]),"eligible":len(rows),
                    "arms":{k:summary(v) for k,v in all_rows.items()}}
        if valid:
            result[op]["validated_lexical_subset"]={"n":len(valid),
                 **{k:summary([v[i] for i in valid]) for k,v in all_rows.items() if k.startswith("late_")}}
        if op in OPS:
            result[op]["early_selectivity_margin"]=float(np.mean([p["margin"]-q["margin"]
                        for p,q in zip(all_rows["mapped"],all_rows["wrong_operation"])]))
            if "late_mapped" in all_rows:
                result[op]["late_selectivity_margin"]=float(np.mean([p["margin"]-q["margin"]
                           for p,q in zip(all_rows["late_mapped"],all_rows["late_wrong_equal_norm"])]))
        trials[op]=all_rows
    # Joint paired selection score: restrict to inputs eligible in both conditions.
    # Both flips are required, not just preferentially selecting an endpoint.
    if all(op in trials for op in OPS):
        result["paired_selection"]={}
        for arm in trials["first"]:
            if arm not in trials["last"]:continue
            f={r["input"]:r for r in trials["first"][arm]};l={r["input"]:r for r in trials["last"][arm]}
            common=sorted(f.keys()&l.keys())
            if common:
                result["paired_selection"][arm]={"n":len(common),"both_forced_correct":float(np.mean([f[x]["forced_hit"] and l[x]["forced_hit"] for x in common])),
                    "both_top1":float(np.mean([f[x]["hit"] and l[x]["hit"] for x in common]))}
                if arm.startswith("late_"):
                    vv=[x for x in common if f[x]["collision"]["paired_match"] and l[x]["collision"]["paired_match"]]
                    if vv:
                        result["paired_selection"][arm]["validated_lexical_subset"]={
                            "n":len(vv),
                            "both_forced_correct":float(np.mean([f[x]["forced_hit"] and l[x]["forced_hit"] for x in vv])),
                            "both_top1":float(np.mean([f[x]["hit"] and l[x]["hit"] for x in vv]))}
    report["results"]=result;report["status"]="complete";report["completed_phase"]="test"
    report["gate_status"]="checks_failed_or_synthetic" if report["gates"] or args.toy else "checks_passed_not_a_statistical_verdict"
    if args.toy:report["gates"].append("SYNTHETIC constructed backend: not language-model evidence")
    serialize(out/"trials.json",trials);serialize(out/"report.json",report)
    (out/"partial_report.json").unlink(missing_ok=True)
    B.close()
    print(json.dumps({"gates":report["gates"],"results":result},indent=2),flush=True)
    print("Saved",out,flush=True)
    return out

def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=["selection","skills",*R],default="selection")
    p.add_argument("--donor",default="Qwen/Qwen3-1.7B")
    p.add_argument("--recipient",default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--calib-file");p.add_argument("--out",default="runs")
    p.add_argument("--seed",type=int,default=0);p.add_argument("--items",type=int,default=24)
    p.add_argument("--source",type=int);p.add_argument("--recipient-block",type=int)
    p.add_argument("--late-source",type=int);p.add_argument("--late-recipient",type=int)
    p.add_argument("--rank",type=int,default=256);p.add_argument("--ridge",type=float,default=.05)
    p.add_argument("--fit-anchors",type=int,default=16384);p.add_argument("--held-anchors",type=int,default=4096)
    p.add_argument("--max-lines",type=int,default=20000);p.add_argument("--batch",type=int,default=4)
    p.add_argument("--dose",type=float,default=1.0);p.add_argument("--map-gate",type=float,default=.10)
    p.add_argument("--selection-gate",type=float,default=.65);p.add_argument("--skill-gate",type=float,default=.40)
    p.add_argument("--device",default="auto");p.add_argument("--dtype",choices=["auto","float32","float16","bfloat16"],default="auto")
    p.add_argument("--toy",action="store_true",help="constructed CPU plumbing; never model evidence")
    a=p.parse_args(argv)
    if not 1<=a.items<=200 or a.batch<1 or a.rank<1 or a.ridge<=0 or a.dose<=0:
        p.error("positive batch/rank/ridge/dose and items in 1..200 required")
    if a.task=="selection" and (a.items<4 or a.items%2):p.error("selection needs an even --items >=4 for counterbalanced order")
    if min(a.fit_anchors,a.held_anchors)<2 or a.max_lines<2:p.error("need fit and held anchors and lines")
    return a

if __name__=="__main__":main(parse())
