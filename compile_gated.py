"""Compile one validated native, then foreign city-contrast pair into two SwiGLU units.

Refuses to edit weights unless the real five-seed replication manifest passes.
Only temporary in-memory replacements; checkpoint weights are never overwritten.
"""
import argparse,json,math,random,time
from pathlib import Path
import numpy as np
from replicate import summarize,read,sample_hashes
from contrast_duel import load_run,library,sharpen,components,norm,cos,file_hash
from gated_math import fit_keys,coefficients,program_rows
from duel import score,joint
from duel_data import OPS,blocked
from tasks import prompt,clean_lines
from portable import batches,serialize

CUES={"capital":"blick","largest":"vurn"}
NULL_CUE="drask"
EXTRA_CUE="plim"

def cue_prompt(country,cue,alternate=False):
    return (f"Task: {cue}\nQuery: {country}\nAnswer:" if alternate else
            f"Operation: {cue}\nInput: {country}\nResult:")

def gate_manifest(path):
    r=read(path);cfg=r["config"]
    # Recompute the decision, rather than trusting a convenient saved boolean.
    s=summarize(r["entries"],cfg["seeds"],cfg["toy"])
    if not s["can_attempt_compiler"] or cfg["toy"] or cfg["random_draws"]<3:
        raise ValueError(f"Replication gate not met: {s['gate_flags']}")
    if (cfg["rank"],cfg["fit_anchors"],cfg["held_anchors"])!=(256,16384,4096):
        raise ValueError("compiler requires the predeclared default replication map configuration")
    for e in r["entries"]:
        if e.get("status")!="complete":continue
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

def capture(net,mlp,rows,batch):
    import torch
    xx=[];yy=[]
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
            offset=0
            for t,idx,g,s,_ in sub:
                n=len(net.enc(t))
                if idx>=0:
                    if idx>=n:raise RuntimeError("cue anchor outside prompt")
                    target[offset+idx]=[g,s]
                offset+=n
            if len(target)!=len(captured[0]):raise RuntimeError("state/label count mismatch")
            xx.append(captured[0]);yy.append(target)
    return np.concatenate(xx),np.concatenate(yy)

def detector_metrics(x,y,keys,alpha):
    c=coefficients(x,keys,alpha);pos=y[:,0]>0;neg=~pos
    if not pos.any() or not neg.any():raise ValueError("invalid gate evaluation split")
    return {"positive_count":int(pos.sum()),"negative_count":int(neg.sum()),
            "common_mean_abs_error":float(abs(c[pos,0]-1).mean()),
            "signed_mean_abs_error":float(abs(c[pos,1]-y[pos,1]).mean()),
            "signed_correct":float(np.mean(c[pos,1]*y[pos,1]>0)),
            "negative_abs_q95":float(np.quantile(np.max(abs(c[neg]),axis=1),.95)),
            "negative_abs_max":float(np.max(abs(c[neg])))}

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
    s=joint(a,b)
    t=[{"country":r[0],"capital":r[1],"largest":r[2],"capital_cue_logp":a[i].tolist(),"largest_cue_logp":b[i].tolist(),
         "capital_margin":float(a[i,0]-a[i,1]),"largest_margin":float(b[i,1]-b[i,0]),
         "crossover":bool((a[i,0]>a[i,1]) and (b[i,1]>b[i,0]))} for i,r in enumerate(rows)]
    return s,t

def fidelity(net,rows,block,batch,patch,values):
    prompts=[cue_prompt(r[0],CUES[op]) for op in OPS for r in rows]
    negatives=[p for r in rows for p in (prompt(r[0]),cue_prompt(r[0],NULL_CUE),cue_prompt(r[0],EXTRA_CUE))]
    texts=prompts+negatives
    old,_=batches(net,texts,(block,),batch=batch)
    with patch:new,_=batches(net,texts,(block,),batch=batch)
    diff=new[block]-old[block];want=[values[op] for op in OPS for _ in rows]
    n=len(want);c=[cos(x,y) for x,y in zip(diff[:n],want)]
    scale=float(np.mean([norm(v) for v in want]))
    return {"cosine_mean":float(np.mean([v if v is not None else 0 for v in c])),
            "relative_error_mean":float(np.mean([norm(x-y)/max(norm(y),1e-10) for x,y in zip(diff[:n],want)])),
            "positive_norm_ratio_mean":float(np.mean([norm(x)/max(norm(y),1e-10) for x,y in zip(diff[:n],want)])),
            "negative_norm_ratio_mean":float(np.mean(np.linalg.norm(diff[n:],axis=1))/max(scale,1e-10)),
            "negative_norm_ratio_max":float(np.max(np.linalg.norm(diff[n:],axis=1))/max(scale,1e-10))}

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
    manifest,entry,cr=gate_manifest(args.manifest)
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
    foreign=sharpen(M,float(cr["selected_beta_validation_only"]),cr["config"]["mode"])
    from model import HF
    import torch
    cfg=orig["config"]
    out=contrast/f"compile_{time.strftime('%Y%m%d-%H%M%S')}";out.mkdir(exist_ok=False)
    report={"status":"partial","pilot_path":str(run),"contrast_path":str(contrast),"manifest":args.manifest,
            "manifest_sha256":file_hash(Path(args.manifest)),"contrast_report_sha256":file_hash(contrast/"contrast_report.json"),
            "gate_type":"two SwiGLU units with common gate and signed selector","cues":CUES,
            "beta":cr["selected_beta_validation_only"],"replication_gate":manifest["summary"],"config":vars(args)}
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
        x,y=capture(net,mlp,records(net,fr,prose["fit"],True),batch)
        xv,yv=capture(net,mlp,records(net,val,prose["val"],False),batch)
        keys=fit_keys(x,y,args.ridge)
        report["gate_fit"]=detector_metrics(x,y,keys,args.alpha)
        report["gate_validation"]=detector_metrics(xv,yv,keys,args.alpha)
        indices,write=quiet_units(net,mlp,x)
        report["selected_neurons"]={"indices":indices,"fit_max_old_write_norm":write,"block":b,"parameters_replaced":6*net.h}
        del x,y,xv,yv
        g=report["gate_validation"]
        report["gate_checks"]={"signed_accuracy":g["signed_correct"]>=.85,
            "common_error":g["common_mean_abs_error"]<=.5,"signed_error":g["signed_mean_abs_error"]<=.5,
            "negative_q95":g["negative_abs_q95"]<=.05}
        if not all(report["gate_checks"].values()):
            report["status"]="detector_gate_failed";save();print("NO WEIGHT EDIT: detector validation failed",out);return out
        report["native"]={};save()
        # First prove that the correct native values are usable in the cued socket,
        # then that the weight program reproduces the actual residual write.
        for mode,values in (("native",B),("foreign",foreign)):
            s=report.setdefault(mode,{})
            cm=components(values);patch=Patch(mlp,indices,program_rows(keys,cm["m"],cm["d"],args.alpha))
            s["validation"]={};trials[mode]={"val":{},"test":{}}
            v=s["validation"]
            for name,p in (("bare",None),("direct",values)):
                v[name],trials[mode]["val"][name]=eval_pairs(net,val,b,batch,p)
            if mode=="native" and (v["direct"]["both"]<.5 or min(v["direct"]["capital"],v["direct"]["largest"])<.65):
                report["status"]="native_cued_direct_gate_failed";save();print("NO WEIGHT EDIT: native direct cued ceiling failed",out);return out
            if mode=="foreign" and v["direct"]["selectivity"]<=0:
                report["status"]="foreign_cued_direct_gate_failed";save();print("NO FOREIGN WEIGHT EDIT: no positive cued selectivity",out);return out
            v["fidelity"]=fidelity(net,val,b,batch,patch,values)
            with patch:v["compiled"],trials[mode]["val"]["compiled"]=eval_pairs(net,val,b,batch)
            v["prose"]=prose_kl(net,patch,prose["val"],batch)
            f=v["fidelity"];p=v["prose"]
            s["checks"]={"write_cosine":f["cosine_mean"]>=.8,"write_relative_error":f["relative_error_mean"]<=.5,
                         "quiet_wrong_or_absent_cue":f["negative_norm_ratio_max"]<=.1,
                         "prose_kl":p["kl_per_token"]<=.05,"prose_ppl":p["ppl_ratio"]<=1.05,
                         "selectivity_fidelity":v["compiled"]["selectivity"]>=v["direct"]["selectivity"]-.75,
                         "joint_fidelity":v["compiled"]["both"]>=v["direct"]["both"]-1/len(val)-1e-8}
            if mode=="native":s["checks"]["native_competence"]=v["compiled"]["both"]>=.5 and min(v["compiled"]["capital"],v["compiled"]["largest"])>=.65
            s["gate"]=all(s["checks"].values());save()
            if not s["gate"]:
                report["status"]=mode+"_compilation_gate_failed";save();print("STOP: failed "+mode+" validation",out);return out
            patch.save(out/f"{mode}_patch.npz",{"model":net.name,"revision":net.revision,"block":b,"cues":CUES,"mode":mode,
                        "validated":True,"note":"replaces two selected MLP units; apply only against verified original rows"})
            # Gate selection is finished. Test the same program; no editing while looking at test.
            s["test"]={}
            for name,p in (("bare",None),("direct",values)):
                s["test"][name],trials[mode]["test"][name]=eval_pairs(net,test,b,batch,p)
            with patch:s["test"]["compiled"],trials[mode]["test"]["compiled"]=eval_pairs(net,test,b,batch)
            s["test"]["fidelity"]=fidelity(net,test,b,batch,patch,values)
            s["test"]["prose"]=prose_kl(net,patch,prose["test"],batch)
            # New wording is descriptive only, never selected or fit.
            alt=paired_rows(net,test,True)
            if alt:
                s["test"]["alternate_direct"],trials[mode]["test"]["alternate_direct"]=eval_pairs(net,alt,b,batch,values,True)
                with patch:s["test"]["alternate_compiled"],trials[mode]["test"]["alternate_compiled"]=eval_pairs(net,alt,b,batch,None,True)
            save()
        report["status"]="complete";save();print("Saved",out,flush=True);return out
    finally:
        net.close()

def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest");p.add_argument("--calib-file",required=True)
    p.add_argument("--batch",type=int);p.add_argument("--ridge",type=float,default=.05)
    p.add_argument("--alpha",type=float,default=1.);p.add_argument("--seed",type=int,default=395)
    a=p.parse_args(argv)
    if a.ridge<=0 or a.alpha<=0 or a.batch is not None and a.batch<1:p.error("positive ridge/alpha/batch required")
    return a
if __name__=="__main__":main(parse())
