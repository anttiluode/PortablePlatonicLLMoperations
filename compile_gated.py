"""Compile one validated native, then foreign city-contrast pair into two SwiGLU units.

Foreign compilation requires real five-seed replication. Explicit native-only
compilation tests the weight mechanism independently of foreign replication.
Only temporary in-memory replacements; checkpoint weights are never overwritten.
"""
import argparse,json,math,random,time
from pathlib import Path
import numpy as np
from replicate import summarize,read,sample_hashes
from contrast_duel import load_run,library,sharpen,components,norm,cos,file_hash
from gated_math import fit_keys,coefficients,program_rows,write_geometry,fit_product_up
from duel import score,joint,icl,rank_validation
from duel_data import OPS,blocked
from tasks import prompt,clean_lines
from portable import batches,serialize

CUES={"capital":"blick","largest":"vurn"}
NULL_CUE="drask"
EXTRA_CUE="plim"

def cue_prompt(country,cue,alternate=False):
    return (f"Task: {cue}\nQuery: {country}\nAnswer:" if alternate else
            f"Operation: {cue}\nInput: {country}\nResult:")

class GateRefusal(ValueError):
    """An expected experimental stop, not a software crash."""


def describe_manifest(path):
    r=read(path);cfg=r["config"]
    summary=summarize(r["entries"],cfg["seeds"],cfg["toy"])
    print("\nREPLICATION RECEIPTS")
    for e in r["entries"]:
        msg=f"  seed {e['seed']}: {e.get('status','unknown')}"
        if e.get("status")=="complete":
            msg+=f" | clean={e.get('clean')} | all contrast flags={e.get('all_flags')} | gain={e.get('selectivity_gain',0):+.3f} nats"
        for k in ("gates","error","exit_code","missing"):
            if e.get(k):msg+=f" | {k}: {e[k]}"
        print(msg)
        for k in ("duel_path","contrast_path"):
            if e.get(k):print(f"      {k}: {e[k]}")
        # Distinguish failing the prompted task from failing the extracted pulse.
        if e.get("duel_path"):
            dp=Path(e["duel_path"])/"report.json"
            if dp.is_file():
                d=read(dp);dc=d.get("config",{})
                for role in ("source","recipient"):
                    v=d.get(role,{}).get("validation",{})
                    if not v:continue
                    print(f"      {role} native gate: {v.get('gate')}; n={v.get('eligible_val')}")
                    if v.get("reason"):print("        reason:",v["reason"])
                    for arm in ("icl","selected"):
                        j=v.get(arm)
                        if not j:continue
                        passed=(j["n"]>=dc.get("min_val",5) and j["both"]>=dc.get("joint_gate",.5) and
                                min(j["capital"],j["largest"])>=dc.get("arm_gate",.65))
                        print(f"        {arm}: {'PASS' if passed else 'FAIL'}, both={j['both']:.3f}, cap={j['capital']:.3f}, largest={j['largest']:.3f}, selectivity={j['selectivity']:+.3f}")
            else:print("      native report not present locally")
    print(f"Fresh clean runs: {summary['new_clean']}; fresh all-flags passes: {summary['new_all_flags']}")
    print(f"Fresh median gain: {summary['new_median_gain']}; country-macro gain: {summary['new_country_macro_gain']}")
    print("Foreign compiler gate:","PASS" if summary["can_attempt_compiler"] else "NOT MET")
    for k,v in summary["gate_flags"].items():
        if not v:print("  not met:",k)
    return summary


def gate_manifest(path,native_only=False):
    r=read(path);cfg=r["config"]
    # Recompute the decision, rather than trusting a convenient saved boolean.
    s=summarize(r["entries"],cfg["seeds"],cfg["toy"])
    # Native compilation tests the recipient's own operation values. It cannot
    # establish portability and has no scientific dependency on foreign success.
    # The explicit native-only path still requires the original real clean pilot.
    if cfg["toy"] or cfg["random_draws"]<3:
        raise GateRefusal("Real pilot with the original controls required")
    if not native_only and not s["can_attempt_compiler"]:
        raise GateRefusal("Foreign replication gate not met; foreign weights will not be edited.")
    if not s["gate_flags"]["pilot_all_flags"]:
        raise GateRefusal("Original real pilot did not pass; cannot test native compiler from its saved receipts.")
    if (cfg["rank"],cfg["fit_anchors"],cfg["held_anchors"])!=(256,16384,4096):
        raise ValueError("compiler requires the predeclared default replication map configuration")
    for e in r["entries"]:
        if e.get("status")!="complete" or (native_only and e["seed"]!=0):continue
        dr=Path(e["duel_path"])/"report.json"
        crp=Path(e["contrast_path"])/"contrast_report.json"
        if (file_hash(dr)!=e.get("duel_report_sha256") or file_hash(crp)!=e.get("contrast_report_sha256") or
            file_hash(crp.parent/"contrast_trials.json")!=e.get("contrast_trials_sha256") or
            file_hash(crp.parent/"native_library.npz")!=e.get("native_library_sha256")):
            raise ValueError(f"replication receipt changed for seed {e['seed']}")
    entry=next(e for e in r["entries"] if e["seed"]==0)
    # Seed 0 fixed before running replicas to avoid selecting best test country split.
    d=read(Path(entry["contrast_path"])/"contrast_report.json")
    if not all(d["diagnostic"]["flags"].values()) or d["synthetic"] or d["status"]!="complete":
        raise ValueError("fixed pilot did not pass")
    return r,entry,d

def records(net,countries,prose,include_answers):
    out=[]
    for row in countries:
        x=row[0]
        for j,op in enumerate(OPS):
            p=cue_prompt(x,CUES[op]);n=len(net.enc(p))-1
            g,s=1.,1. if op=="capital" else -1.
            out.append((p,n,g,s,"positive"))
            if include_answers:
                for a in row[1:]:
                    ids=net.continuation_ids(p,a)
                    if ids is not None:out.append((p+" "+a,n,g,s,"answer_suffix_negative"))
        for q in (prompt(x),cue_prompt(x,NULL_CUE),cue_prompt(x,EXTRA_CUE)):
            out.append((q,-1,0.,0.,"uncued"))
    for s in prose:out.append((s,-1,0.,0.,"prose"))
    return out

def capture(net,mlp,rows,batch,return_hard=False):
    import torch
    xx=[];yy=[];hh=[];aa=[]
    with torch.inference_mode():
        for i in range(0,len(rows),batch):
            sub=rows[i:i+batch];ids,mask,_,_=net.inputs([r[0] for r in sub]);captured=[]
            def hook(module,a,kwargs):
                x=a[0] if a else kwargs["hidden_states"]
                captured.append(x[mask.bool()].float().cpu().numpy())
            h=mlp.register_forward_pre_hook(hook,with_kwargs=True)
            try:net.base(input_ids=ids,attention_mask=mask,use_cache=False)
            finally:h.remove()
            if len(captured)!=1:raise RuntimeError("expected one MLP input capture")
            target=np.zeros((sum(len(net.enc(r[0])) for r in sub),2),np.float32)
            offset=0;hard=np.zeros(len(target),dtype=bool);anchor=np.zeros(len(target),dtype=bool)
            for t,idx,g,s,tag in sub:
                n=len(net.enc(t))
                if idx>=0:
                    if idx>=n:raise RuntimeError("cue anchor outside prompt")
                    target[offset+idx]=[g,s];anchor[offset+idx]=True
                # Explicit wrong/absent cue endpoints and post-answer positions
                # get higher weight only in the new sharpened detector fit.
                if tag=="uncued":hard[offset+n-1]=True;anchor[offset+n-1]=True
                elif tag=="answer_suffix_negative" and idx>=0:hard[offset+idx+1:offset+n]=True
                offset+=n
            if len(target)!=len(captured[0]):raise RuntimeError("state/label count mismatch")
            xx.append(captured[0]);yy.append(target);hh.append(hard);aa.append(anchor)
    result=(np.concatenate(xx),np.concatenate(yy))
    return (*result,np.concatenate(hh),np.concatenate(aa)) if return_hard else result

def detector_metrics(x,y,keys,alpha,gain=1.,up_keys=None):
    c=gain*coefficients(x,keys,alpha,up_keys);pos=y[:,0]>0;neg=~pos
    if not pos.any() or not neg.any():raise ValueError("invalid gate evaluation split")
    return {"positive_count":int(pos.sum()),"negative_count":int(neg.sum()),
            "common_mean_abs_error":float(abs(c[pos,0]-1).mean()),
            "signed_mean_abs_error":float(abs(c[pos,1]-y[pos,1]).mean()),
            "signed_correct":float(np.mean(c[pos,1]*y[pos,1]>0)),
            "negative_abs_q95":float(np.quantile(np.max(abs(c[neg]),axis=1),.95)),
            "negative_abs_max":float(np.max(abs(c[neg])))}

def detector_checks(g):
    return {"signed_accuracy":g["signed_correct"]>=.85,
            "common_error":g["common_mean_abs_error"]<=.5,"signed_error":g["signed_mean_abs_error"]<=.5,
            "negative_q95":g["negative_abs_q95"]<=.05}


def sharpen_gate(x,y,hard,xv,yv,hv,baseline,alpha,ridge,values):
    """Fit read keys on fit states only. Select on validation write geometry,
    not on city-answer scores, keeping the same two neurons and target pair."""
    cm=components(values);summary={};best=None
    variants=[("balanced_zero",baseline,(alpha,4.,8.))]
    for off in (0.,-.5,-1.):
        name=f"hard_off_{off:g}"
        variants.append((name,fit_keys(x,y,ridge,hard=hard,off_target=off),(1.,4.,8.) if off==0 else (4.,8.)))
    for name,k,alphas in variants:
        for a in dict.fromkeys(alphas):
            for gain in (1.,1.1,1.2):
                label=f"{name}_a{a:g}_gain{gain:g}"
                c=gain*coefficients(xv,k,a)
                geom=write_geometry(c,yv,hv,cm["m"],cm["d"])
                dm=detector_metrics(xv,yv,k,a,gain);passed=all(detector_checks(dm).values())
                # Target max hard-off leakage < .1, with a little room for
                # quantization/removal of the original units. Actual patch is tested separately.
                quiet=geom["hard_negative_max"]<=.09 and geom["negative_q95"]<=.05
                obj=max(geom["positive_relative_error_mean"]/.20,geom["hard_negative_max"]/.09,geom["negative_q95"]/.05)
                summary[label]={"alpha":a,"gain":gain,"detector":dm,"geometry":geom,"detector_pass":passed,"quiet_predicted":quiet,"max_normalized_error":obj}
                key=(passed,quiet,-geom["positive_relative_error_mean"] if quiet else -obj,-geom["hard_negative_max"])
                if best is None or key>best[0]:best=(key,label,k,a,gain)
    _,label,k,a,gain=best
    print("Selected sharpened gate:",label,summary[label]["geometry"],flush=True)
    return k,a,gain,{"selected_validation_geometry_only":label,"candidates":summary}


def decouple_up(x,y,hard,anchor,xv,yv,hv,keys,alpha,gain,ridge,values):
    """Same fixed gate and two weight slots; fit only anchor/product up reads.
    Select decoupled arm using validation write geometry, never city scores.
    The fixed sharp gate is kept and actually measured as the control.
    """
    cm=components(values);summary={};best=None
    labels=np.column_stack([anchor.astype(float),np.zeros(len(anchor))])
    const=fit_keys(x,labels,ridge)[0]
    variants=[("fixed_sharp_coupled",keys.copy()),("anchor_constant_common",np.stack([const,keys[1]]))]
    for r in (.01,.05,.2):
        up=fit_product_up(x,y,keys,alpha,gain,r,hard)
        variants.extend([(f"product_common_r{r:g}",np.stack([up[0],keys[1]])),(f"product_both_r{r:g}",up)])
    for name,up in variants:
        c=gain*coefficients(xv,keys,alpha,up)
        geom=write_geometry(c,yv,hv,cm["m"],cm["d"])
        dm=detector_metrics(xv,yv,keys,alpha,gain,up);passed=all(detector_checks(dm).values())
        quiet=geom["hard_negative_max"]<=.09 and geom["negative_q95"]<=.05
        amplitude=geom["positive_norm_ratio_max"]<=1.2
        obj=max(geom["positive_relative_error_mean"]/.20,geom["positive_relative_error_max"]/.35,
                geom["hard_negative_max"]/.09,geom["negative_q95"]/.05,geom["positive_norm_ratio_max"]/1.2)
        summary[name]={"detector":dm,"geometry":geom,"detector_pass":passed,"quiet_predicted":quiet,
                       "amplitude_cap_predicted":amplitude,"max_normalized_error":obj}
        if name=="fixed_sharp_coupled":continue
        key=(passed,quiet and amplitude,-geom["positive_relative_error_mean"] if quiet and amplitude else -obj,-geom["hard_negative_max"])
        if best is None or key>best[0]:best=(key,name,up)
    _,name,up=best
    print("Selected decoupled up:",name,summary[name]["geometry"],flush=True)
    return up,{"selected_validation_geometry_only":name,"candidates":summary}


def quiet_units(net,mlp,x):
    """Rank existing units by measured max absolute write norm on fit states only."""
    import torch
    with torch.inference_mode():
        peak=torch.zeros(mlp.up_proj.out_features,device=net.device,dtype=torch.float32)
        for k in range(0,len(x),128):
            h=torch.as_tensor(x[k:k+128],device=net.device,dtype=mlp.up_proj.weight.dtype)
            a=mlp.act_fn(mlp.gate_proj(h))*mlp.up_proj(h)
            peak=torch.maximum(peak,a.float().abs().amax(0))
        write=peak*mlp.down_proj.weight.float().norm(dim=0)
        ids=write.argsort()[:2]
        return ids.cpu().numpy().tolist(),write[ids].cpu().numpy().tolist()

class Patch:
    """Reversible two-neuron replacement. No edits to saved checkpoint."""
    def __init__(self,mlp,indices,rows):
        import torch
        self.mlp=mlp;self.ids=indices;self.rows=rows
        self.old={"gate":mlp.gate_proj.weight[indices,:].detach().clone(),
                  "up":mlp.up_proj.weight[indices,:].detach().clone(),
                  "down":mlp.down_proj.weight[:,indices].detach().clone()}
        self.active=False
    def on(self):
        import torch
        if self.active:raise RuntimeError("patch already active")
        # Set the active flag first, so an exception cannot leave a partial edit.
        self.active=True
        try:
            with torch.no_grad():
                for kind,proj in (("gate",self.mlp.gate_proj),("up",self.mlp.up_proj),("down",self.mlp.down_proj)):
                    v=torch.as_tensor(self.rows[kind],device=proj.weight.device,dtype=proj.weight.dtype)
                    if not torch.isfinite(v).all():raise ValueError("nonfinite cast patch")
                    if kind=="down":proj.weight[:,self.ids]=v
                    else:proj.weight[self.ids,:]=v
        except BaseException:
            self.off();raise
    def off(self):
        import torch
        if not self.active:return
        with torch.no_grad():
            self.mlp.gate_proj.weight[self.ids,:]=self.old["gate"]
            self.mlp.up_proj.weight[self.ids,:]=self.old["up"]
            self.mlp.down_proj.weight[:,self.ids]=self.old["down"]
        self.active=False
        if not (torch.equal(self.mlp.gate_proj.weight[self.ids,:],self.old["gate"]) and
                torch.equal(self.mlp.up_proj.weight[self.ids,:],self.old["up"]) and
                torch.equal(self.mlp.down_proj.weight[:,self.ids],self.old["down"])):
            raise RuntimeError("patch did not restore original weights exactly")
    def __enter__(self):self.on();return self
    def __exit__(self,*_):self.off()
    def save(self,path,meta):
        np.savez_compressed(path,meta=np.array(json.dumps(meta)),indices=np.asarray(self.ids),**self.rows,
                            **{"old_"+k:v.float().cpu().numpy() for k,v in self.old.items()})

def paired_rows(net,rows,alternate=False):
    return [r for r in rows if all(net.continuation_ids(cue_prompt(r[0],CUES[op],alternate),y) is not None for op in OPS for y in r[1:])]

def eval_pairs(net,rows,block,batch,values=None,alternate=False):
    a=score(net,rows,[cue_prompt(r[0],CUES["capital"],alternate) for r in rows],batch,None if values is None else (block,values["capital"]))[0]
    b=score(net,rows,[cue_prompt(r[0],CUES["largest"],alternate) for r in rows],batch,None if values is None else (block,values["largest"]))[0]
    return pair_summary(a,b,rows)

def pair_summary(a,b,rows):
    s=joint(a,b)
    t=[{"country":r[0],"capital":r[1],"largest":r[2],"capital_cue_logp":a[i].tolist(),"largest_cue_logp":b[i].tolist(),
         "capital_margin":float(a[i,0]-a[i,1]),"largest_margin":float(b[i,1]-b[i,0]),
         "crossover":bool((a[i,0]>a[i,1]) and (b[i,1]>b[i,0]))} for i,r in enumerate(rows)]
    return s,t

def native_competent(s):
    return s["n"]>=5 and s["both"]>=.5 and min(s["capital"],s["largest"])>=.65


def cue_candidates(net,fit,block,batch,old_values,seed):
    """All estimated directions use fit countries only, at the exact cued socket.
    Compensation tries to reproduce the bare + original-pulse state. Re-extraction
    instead uses an operation-conditioned ICL state with the same cued query suffix.
    Neither makes earlier context/KV identical; direct validation decides usefulness.
    """
    bare,_=batches(net,[prompt(r[0]) for r in fit],(block,),batch=batch)
    offset={};fresh={}
    for op in OPS:
        cued=[cue_prompt(r[0],CUES[op]) for r in fit]
        demonstration=icl(net,fit,fit,op,seed+100)
        prefixes=[]
        for r,p,c in zip(fit,demonstration,cued):
            end=prompt(r[0])
            if not p.endswith(end):raise ValueError("unexpected ICL query suffix")
            prefixes.append(p[:-len(end)]+c)
        h,_=batches(net,cued,(block,),batch=batch)
        ref,_=batches(net,prefixes,(block,),batch=batch)
        offset[op]=(bare[block]-h[block]).mean(0)
        fresh[op]=(ref[block]-h[block]).mean(0)
    for scale in (.5,1.,1.5,2.):
        yield f"original_x{scale:g}",{op:old_values[op]*scale for op in OPS}
        yield f"context_compensated_x{scale:g}",{op:old_values[op]*scale+offset[op] for op in OPS}
        yield f"cued_icl_x{scale:g}",{op:fresh[op]*scale for op in OPS}


def select_cue_candidate(net,fit,val,block,batch,old_values,seed):
    bare,rows=eval_pairs(net,val,block,batch)
    summary={};trials={"bare":rows};best=None
    for name,pair in cue_candidates(net,fit,block,batch,old_values,seed):
        m,rows=eval_pairs(net,val,block,batch,pair)
        gain=m["selectivity"]-bare["selectivity"]
        passed=native_competent(m) and gain>=.5
        summary[name]={**m,"selectivity_gain_vs_cued_bare":gain,"direct_gate":passed,
                       "norms":{op:norm(pair[op]) for op in OPS}}
        trials[name]=rows
        key=(passed,*rank_validation(m))
        if best is None or key>best[0]:best=(key,name,pair)
        print("cued direct",name,"both",round(m["both"],3),"selectivity",round(m["selectivity"],3),"pass",passed,flush=True)
    _,name,pair=best
    return pair,{"selected_validation_only":name,"passed":summary[name]["direct_gate"],"bare":bare,"candidates":summary},trials


def fidelity(net,rows,block,batch,patch,values,return_deltas=False):
    prompts=[cue_prompt(r[0],CUES[op]) for op in OPS for r in rows]
    negatives=[p for r in rows for p in (prompt(r[0]),cue_prompt(r[0],NULL_CUE),cue_prompt(r[0],EXTRA_CUE))]
    texts=prompts+negatives
    old,_=batches(net,texts,(block,),batch=batch)
    with patch:new,_=batches(net,texts,(block,),batch=batch)
    diff=new[block]-old[block];want=[values[op] for op in OPS for _ in rows]
    n=len(want);c=[cos(x,y) for x,y in zip(diff[:n],want)]
    scale=float(np.mean([norm(v) for v in want]))
    ratios=[norm(x)/max(norm(y),1e-10) for x,y in zip(diff[:n],want)]
    errors=[norm(x-y)/max(norm(y),1e-10) for x,y in zip(diff[:n],want)]
    result={"cosine_mean":float(np.mean([v if v is not None else 0 for v in c])),
            "relative_error_mean":float(np.mean(errors)),"relative_error_max":float(max(errors)),
            "positive_norm_ratio_mean":float(np.mean(ratios)),"positive_norm_ratio_min":float(min(ratios)),"positive_norm_ratio_max":float(max(ratios)),
            "positive_cases":[{"country":r[0],"op":op,"ratio":float(ratios[i]),"cosine":c[i],"relative_error":float(errors[i])}
                              for i,(op,r) in enumerate((op,r) for op in OPS for r in rows)],
            "negative_norm_ratio_mean":float(np.mean(np.linalg.norm(diff[n:],axis=1))/max(scale,1e-10)),
            "negative_norm_ratio_max":float(np.max(np.linalg.norm(diff[n:],axis=1))/max(scale,1e-10)),
            "negative_cases":[{"country":r[0],"cue":cue,"ratio":float(norm(diff[n+i*3+j])/max(scale,1e-10))}
                              for i,r in enumerate(rows) for j,cue in enumerate(("absent",NULL_CUE,EXTRA_CUE))]}
    return (result,diff[:n].copy()) if return_deltas else result


def replay_write(net,rows,block,batch,values,deltas):
    """With patch OFF, replay either the local measured delta's norm in the
    intended direction or its exact measured vector. Per-item oracle diagnostic;
    it is not an available autonomous program or selection criterion."""
    diagnostics={};trials={}
    for mode in ("norm_matched_direct","exact_final_write_direct"):
        preds={op:[] for op in OPS}
        for j,op in enumerate(OPS):
            for i,r in enumerate(rows):
                delta=deltas[j*len(rows)+i]
                value=delta if mode=="exact_final_write_direct" else values[op]*(norm(delta)/max(norm(values[op]),1e-10))
                p=cue_prompt(r[0],CUES[op])
                a,_=score(net,[r],[p],batch,(block,value))
                preds[op].append(a[0])
        diagnostics[mode],trials[mode]=pair_summary(np.stack(preds["capital"]),np.stack(preds["largest"]),rows)
    return diagnostics,trials


def prose_kl(net,patch,prose,batch):
    """All next-token positions of held-out prose, not only the final token."""
    import torch
    kl=0.;nll0=0.;nll1=0.;same=0;n=0
    def forward(ids,mask,ri,ci):
        h=net.base(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
        return net.model.lm_head(h[ri,ci]).float().log_softmax(-1)
    with torch.inference_mode():
        for i in range(0,len(prose),batch):
            ids,mask,_,_=net.inputs(prose[i:i+batch])
            ri,ci=torch.where((mask[:,:-1]!=0)&(mask[:,1:]!=0))
            if not len(ri):continue
            t=ids[ri,ci+1]
            a=forward(ids,mask,ri,ci)
            with patch:b=forward(ids,mask,ri,ci)
            kl+=float((a.exp()*(a-b)).sum());nll0-=float(a.gather(1,t[:,None]).sum());nll1-=float(b.gather(1,t[:,None]).sum())
            same+=int((a.argmax(-1)==b.argmax(-1)).sum());n+=len(t)
    if not n:raise ValueError("no prose tokens")
    return {"tokens":n,"kl_per_token":kl/n,"ppl_before":math.exp(nll0/n),"ppl_after":math.exp(nll1/n),
            "ppl_ratio":math.exp((nll1-nll0)/n),"top_token_unchanged":same/n}

def main(args):
    manifest,entry,cr=gate_manifest(args.manifest,args.native_only)
    run=Path(entry["duel_path"]);contrast=Path(entry["contrast_path"])
    orig,A,M,W,errors=load_run(run)
    c=orig["config"];cal=orig["calibration"]
    if sample_hashes(args.calib_file,c["seed"],c["fit_anchors"],c["held_anchors"])!=(cal["fit_sha256"],cal["held_sha256"]):
        raise ValueError("calibration corpus does not reproduce pilot sampled-prose hashes")
    for artifact,sha in cr["artifact_sha256"].items():
        if file_hash(run/artifact)!=sha:raise ValueError("original artifact changed since contrast experiment: "+artifact)
    B,bm=library(contrast/"native_library.npz")
    if (bm["model"]!=orig["recipient"]["model"] or bm["revision"]!=orig["recipient"]["revision"] or
        bm["block"]!=orig["map"]["recipient_block"] or bm["seed"]!=c["seed"] or bm["source_only"] or bm["synthetic"]):
        raise ValueError("reconstructed native library metadata mismatch")
    for op in OPS:
        if not np.isclose(norm(B[op]),cr["native_reconstruction"][op]["reconstructed_norm"],rtol=2e-5):raise ValueError("native pulse norm mismatch")
    foreign=None if args.native_only else sharpen(M,float(cr["selected_beta_validation_only"]),cr["config"]["mode"])
    from model import HF
    import torch
    cfg=orig["config"]
    out=contrast/f"compile_{'native_only_' if args.native_only else ''}{time.strftime('%Y%m%d-%H%M%S')}";out.mkdir(exist_ok=False)
    report={"status":"partial","pilot_path":str(run),"contrast_path":str(contrast),"manifest":args.manifest,
            "manifest_sha256":file_hash(Path(args.manifest)),"contrast_report_sha256":file_hash(contrast/"contrast_report.json"),
            "gate_type":"two SwiGLU units with common gate and signed selector","cues":CUES,
            "beta":None if args.native_only else cr["selected_beta_validation_only"],
            "scope":"native_only_no_transport_claim" if args.native_only else "native_then_foreign",
            "cue_adaptation_exploratory":args.adapt_cue,"gate_sharpening_exploratory":args.sharpen_gate,"decoupled_up_exploratory":args.decouple_up,
            "replication_gate":manifest["summary"],"config":vars(args)}
    trials={}
    def save():
        serialize(out/"compile_report.json",report);serialize(out/"compile_trials.json",trials)
    save()
    net=HF(orig["recipient"]["model"],cfg["device"],cfg["dtype"])
    try:
        if orig["recipient"]["revision"] and net.revision!=orig["recipient"]["revision"]:raise ValueError("model revision mismatch")
        net.validate_continuations()
        b=orig["map"]["recipient_block"];batch=args.batch or cfg["batch"]
        mlp=net.layers[b].mlp
        if not all(hasattr(mlp,k) for k in ("gate_proj","up_proj","down_proj","act_fn")):raise ValueError("unsupported recipient MLP")
        for proj in (mlp.gate_proj,mlp.up_proj,mlp.down_proj):
            if proj.bias is not None:raise ValueError("this compiler does not handle projection biases")
        probe=torch.linspace(-3,3,13,device=net.device,dtype=mlp.up_proj.weight.dtype)
        if not torch.allclose(mlp.act_fn(probe),torch.nn.functional.silu(probe),atol=.01,rtol=.01):raise ValueError("this compiler requires SwiGLU")
        lines=clean_lines(Path(args.calib_file).read_text(encoding="utf-8",errors="ignore").splitlines(),blocked()|set(CUES.values())|{NULL_CUE,EXTRA_CUE})
        random.Random(args.seed).shuffle(lines)
        lines=[" ".join(x.split()[:32]) for x in lines]
        lines=list(dict.fromkeys(lines))
        if len(lines)<112:raise ValueError("need 112 unrelated prose excerpts")
        prose={"fit":lines[:64],"val":lines[64:88],"test":lines[88:112]}
        # Same cue words in unrelated, disjoint prose contexts are negative controls.
        cue_contexts={"fit":"The codeword {} was written at the top of a notebook.",
                      "val":"Someone whispered {} while looking for the station.",
                      "test":"She painted the word {} on an old wooden sign."}
        for k,template in cue_contexts.items():
            prose[k].extend(template.format(cue) for cue in [*CUES.values(),NULL_CUE,EXTRA_CUE])
        # Gate labels use only cue/sign, never a desired city answer.
        fr=orig["splits"]["fit"];val=paired_rows(net,orig["splits"]["val"])
        test=paired_rows(net,orig["splits"]["test"])
        if min(len(val),len(test))<5:raise ValueError("too few paired cued cases")
        report["eligible"]={"val":[r[0] for r in val],"test":[r[0] for r in test]}
        report["prose_sha256"]={k:__import__("hashlib").sha256("\n".join(v).encode()).hexdigest() for k,v in prose.items()}
        x,y,hard,anchor=capture(net,mlp,records(net,fr,prose["fit"],True),batch,True)
        xv,yv,hv,av=capture(net,mlp,records(net,val,prose["val"],args.sharpen_gate),batch,True)
        keys=fit_keys(x,y,args.ridge)
        baseline_keys=keys.copy();effective_alpha=args.alpha;gain=1.;up_keys=None
        report["gate_fit"]=detector_metrics(x,y,keys,args.alpha)
        report["gate_validation"]=detector_metrics(xv,yv,keys,args.alpha)
        indices,write=quiet_units(net,mlp,x)
        report["selected_neurons"]={"indices":indices,"fit_max_old_write_norm":write,"block":b,"parameters_replaced":6*net.h}
        report["gate_checks"]=detector_checks(report["gate_validation"])
        if not args.sharpen_gate and not all(report["gate_checks"].values()):
            report["status"]="detector_gate_failed";save();print("NO WEIGHT EDIT: detector validation failed",out);return out
        report["native"]={};save()
        if args.adapt_cue:
            print("Scanning native cue-context compensation/re-extraction on validation only",flush=True)
            B,report["cue_adaptation"],trials["cue_adaptation"]=select_cue_candidate(net,fr,val,b,batch,B,cfg["seed"])
            save()
        if args.sharpen_gate:
            report["baseline_detector"]={"fit":report["gate_fit"],"val":report["gate_validation"],"checks":report["gate_checks"]}
            print("Scanning sharp off-state gates on validation geometry only",flush=True)
            keys,effective_alpha,gain,report["gate_sharpening"]=sharpen_gate(x,y,hard,xv,yv,hv,baseline_keys,args.alpha,args.ridge,B)
            if args.decouple_up:
                print("Fitting constant anchor and exact gated-product up rows; fixed sharp gate",flush=True)
                up_keys,report["up_decoupling"]=decouple_up(x,y,hard,anchor,xv,yv,hv,keys,effective_alpha,gain,args.ridge,B)
            report["gate_fit"]=detector_metrics(x,y,keys,effective_alpha,gain,up_keys)
            report["gate_validation"]=detector_metrics(xv,yv,keys,effective_alpha,gain,up_keys)
            report["gate_checks"]=detector_checks(report["gate_validation"])
            report["effective_gate"]={"alpha":effective_alpha,"gain":gain}
            save()
            if not all(report["gate_checks"].values()):
                if not args.decouple_up:
                    report["status"]="sharpened_detector_gate_failed";save();print("NO WEIGHT EDIT: sharpened detector failed",out);return out
                print("Decoupled detector failed: reversible diagnostic only, no patch can be saved",flush=True)
        del x,y,hard,anchor,xv,yv,hv,av
        # First prove that the correct native values are usable in the cued socket,
        # then that the weight program reproduces the actual residual write.
        arms=[("native",B)] if args.native_only else [("native",B),("foreign",foreign)]
        for mode,values in arms:
            s=report.setdefault(mode,{})
            cm=components(values);patch=Patch(mlp,indices,program_rows(keys,cm["m"],cm["d"],effective_alpha,gain,up_keys))
            s["validation"]={};trials[mode]={"val":{},"test":{}}
            v=s["validation"]
            for name,p in (("bare",None),("direct",values)):
                v[name],trials[mode]["val"][name]=eval_pairs(net,val,b,batch,p)
            direct_ok=native_competent(v["direct"])
            if args.adapt_cue and mode=="native":direct_ok=direct_ok and v["direct"]["selectivity"]-v["bare"]["selectivity"]>=.5
            if mode=="native" and not direct_ok and not args.adapt_cue:
                report["status"]="native_cued_direct_gate_failed";save();print("NO WEIGHT EDIT: native direct cued ceiling failed",out);return out
            if mode=="native" and not direct_ok:
                print("Direct cue task failed; measuring temporary weight-write mechanism ONLY. No skill or patch claim.",flush=True)
            if mode=="foreign" and v["direct"]["selectivity"]<=0:
                report["status"]="foreign_cued_direct_gate_failed";save();print("NO FOREIGN WEIGHT EDIT: no positive cued selectivity",out);return out
            v["fidelity"],vdeltas=fidelity(net,val,b,batch,patch,values,True)
            with patch:v["compiled"],trials[mode]["val"]["compiled"]=eval_pairs(net,val,b,batch)
            v["prose"]=prose_kl(net,patch,prose["val"],batch)
            if args.decouple_up:
                fixed_sharp=Patch(mlp,indices,program_rows(keys,cm["m"],cm["d"],effective_alpha,gain))
                with fixed_sharp:v["fixed_sharp_compiled"],trials[mode]["val"]["fixed_sharp_compiled"]=eval_pairs(net,val,b,batch)
                v["fixed_sharp_fidelity"],sdeltas=fidelity(net,val,b,batch,fixed_sharp,values,True)
                v["replay"],trials[mode]["val"]["replay"]=replay_write(net,val,b,batch,values,vdeltas)
                v["fixed_sharp_replay"],trials[mode]["val"]["fixed_sharp_replay"]=replay_write(net,val,b,batch,values,sdeltas)
            f=v["fidelity"];p=v["prose"]
            s["checks"]={"write_cosine":f["cosine_mean"]>=.8,"write_relative_error":f["relative_error_mean"]<=.5,
                         "quiet_wrong_or_absent_cue":f["negative_norm_ratio_max"]<=.1,
                         "prose_kl":p["kl_per_token"]<=.05,"prose_ppl":p["ppl_ratio"]<=1.05,
                         "selectivity_fidelity":v["compiled"]["selectivity"]>=v["direct"]["selectivity"]-.75,
                         "joint_fidelity":v["compiled"]["both"]>=v["direct"]["both"]-1/len(val)-1e-8}
            if mode=="native":
                if args.decouple_up:s["checks"]["detector_pass"]=all(report["gate_checks"].values())
                s["checks"]["native_competence"]=native_competent(v["compiled"])
                s["checks"]["native_direct_competence"]=direct_ok
                if args.adapt_cue:s["checks"]["compiled_gain_vs_cued_bare"]=v["compiled"]["selectivity"]-v["bare"]["selectivity"]>=.5
            s["gate"]=all(s["checks"].values());save()
            if not s["gate"] and not args.sharpen_gate:
                report["status"]="native_mechanism_diagnostic_cued_task_failed" if mode=="native" and not direct_ok else mode+"_compilation_gate_failed"
                save();print("STOP: failed "+mode+" validation",out);return out
            if s["gate"]:
                patch.save(out/f"{mode}_patch.npz",{"model":net.name,"revision":net.revision,"block":b,"cues":CUES,"mode":mode,
                            "validated":True,"note":"replaces two selected MLP units; apply only against verified original rows"})
            else:print("Validation gate failed; held-out measurements are diagnostic ONLY; no patch saved",flush=True)
            # Gate selection is finished. Test the same program; no editing while looking at test.
            s["test"]={}
            for name,p in (("bare",None),("direct",values)):
                s["test"][name],trials[mode]["test"][name]=eval_pairs(net,test,b,batch,p)
            with patch:s["test"]["compiled"],trials[mode]["test"]["compiled"]=eval_pairs(net,test,b,batch)
            s["test"]["fidelity"],tdeltas=fidelity(net,test,b,batch,patch,values,True)
            s["test"]["prose"]=prose_kl(net,patch,prose["test"],batch)
            if args.decouple_up:
                with fixed_sharp:s["test"]["fixed_sharp_compiled"],trials[mode]["test"]["fixed_sharp_compiled"]=eval_pairs(net,test,b,batch)
                s["test"]["fixed_sharp_fidelity"],sdeltas=fidelity(net,test,b,batch,fixed_sharp,values,True)
                s["test"]["fixed_sharp_prose"]=prose_kl(net,fixed_sharp,prose["test"],batch)
                s["test"]["replay"],trials[mode]["test"]["replay"]=replay_write(net,test,b,batch,values,tdeltas)
                s["test"]["fixed_sharp_replay"],trials[mode]["test"]["fixed_sharp_replay"]=replay_write(net,test,b,batch,values,sdeltas)
            if args.sharpen_gate:
                # Fixed previous gate as a comparator, after selection is finished.
                baseline_patch=Patch(mlp,indices,program_rows(baseline_keys,cm["m"],cm["d"],args.alpha))
                with baseline_patch:s["test"]["baseline_compiled"],trials[mode]["test"]["baseline_compiled"]=eval_pairs(net,test,b,batch)
                s["test"]["baseline_fidelity"]=fidelity(net,test,b,batch,baseline_patch,values)
                s["test"]["baseline_prose"]=prose_kl(net,baseline_patch,prose["test"],batch)
            # New wording is descriptive only, never selected or fit.
            alt=paired_rows(net,test,True)
            if alt:
                s["test"]["alternate_direct"],trials[mode]["test"]["alternate_direct"]=eval_pairs(net,alt,b,batch,values,True)
                with patch:s["test"]["alternate_compiled"],trials[mode]["test"]["alternate_compiled"]=eval_pairs(net,alt,b,batch,None,True)
            save()
            if not s["gate"]:
                report["status"]="native_compilation_diagnostic_failed";save();print("Saved held-out diagnostic (validation failed)",out,flush=True);return out
        report["status"]="complete";save();print("Saved",out,flush=True);return out
    finally:
        net.close()

def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest");p.add_argument("--calib-file")
    p.add_argument("--native-only",action="store_true",help="test native SmolLM weight programming only; no foreign transport or patch")
    p.add_argument("--status",action="store_true",help="print per-seed receipts and gate status, without loading a model")
    p.add_argument("--adapt-cue",action="store_true",help="native-only fit-context compensation/re-extraction; validate all candidate directions first")
    p.add_argument("--sharpen-gate",action="store_true",help="fit signed off-state gates and select by validation write geometry; run held-out diagnostics even on failed compiler gate")
    p.add_argument("--decouple-up",action="store_true",help="fixed sharp gate; compare constant-anchor and closed-form product-fit up rows, with per-item write replay")
    p.add_argument("--batch",type=int);p.add_argument("--ridge",type=float,default=.05)
    p.add_argument("--alpha",type=float,default=1.);p.add_argument("--seed",type=int,default=395)
    a=p.parse_args(argv)
    if a.decouple_up and not a.sharpen_gate:p.error("--decouple-up requires --sharpen-gate --native-only --adapt-cue")
    if a.sharpen_gate and not (a.native_only and a.adapt_cue):p.error("--sharpen-gate requires --native-only --adapt-cue")
    if a.adapt_cue and not a.native_only:p.error("--adapt-cue is an exploratory native-only experiment; use --native-only")
    if not a.status and not a.calib_file:p.error("--calib-file required unless --status")
    if a.ridge<=0 or a.alpha<=0 or a.batch is not None and a.batch<1:p.error("positive ridge/alpha/batch required")
    return a
if __name__=="__main__":
    args=parse()
    if args.status:
        describe_manifest(args.manifest)
    else:
        try:main(args)
        except GateRefusal as exc:
            print("STOP:",exc)
            describe_manifest(args.manifest)
            if not args.native_only:
                print("Independent native weight test: rerun this command with --native-only. This does not claim transfer.")
            raise SystemExit(2)
