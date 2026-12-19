"""Exploratory pulse-gated comparison of ridge and scaled raw Procrustes.
Uses the original validation-selected sockets/doses from the stopped seed reports,
not a new socket search. Calibrate once per seed, compare two frozen maps on exactly
the same neutral anchors, and keep the original strict replication ledger intact.
No weight edits; results cannot unlock the existing foreign compiler gate.
"""
import argparse, gc, hashlib, json, random, time
from pathlib import Path
import numpy as np
from bridge import fit,delta,match
from calibration import calibration_samples
from contrast_duel import (alignment,geometry,sharpen,rotate_like,beta_name,eval_pair,
                           reproduced,components,norm,cos,file_hash,BETAS)
from duel import icl,eligible,score,rank_validation
from duel_data import OPS,blocked
from portable import batches,noun_states,noun_check,serialize,save_library
from tasks import prompt,clean_lines,NOUNS
from compile_gated import cue_prompt,CUES,paired_rows,eval_pairs


def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))


def pulse_pass(v,c):
    s=v.get("selected")
    return bool(s and s["n"]>=c["min_val"] and s["both"]>=c["joint_gate"] and min(s["capital"],s["largest"])>=c["arm_gate"])


def raw_procrustes(x,y):
    """One scalar times an orthogonal matrix, in RAW residual coordinates.
    No per-coordinate standardization (which would reintroduce raw-space shear).
    Widths must match: rectangular maps do not preserve all angles in general.
    Optimal positive scale is computed on fit-only neutral centered anchors.
    """
    x=np.asarray(x,np.float32);y=np.asarray(y,np.float32)
    if x.shape!=y.shape or x.ndim!=2 or len(x)<2:raise ValueError("equal-width paired anchor matrices required for a raw isometry")
    mx=x.mean(0);my=y.mean(0);a=x-mx;b=y-my
    rmsx=max(float(np.sqrt(np.mean(a*a))),1e-10);rmsy=max(float(np.sqrt(np.mean(b*b))),1e-10)
    a=a/rmsx;b=b/rmsy
    u,s,vt=np.linalg.svd(a.T@b,full_matrices=False)
    q=u@vt
    gain=max(float(s.astype(np.float64).sum()/max(float(np.sum(a*a,dtype=np.float64)),1e-10)),1e-10)
    return {"mx":mx,"my":my,"sx":np.full(x.shape[1],rmsx,np.float32),
            "sy":np.full(y.shape[1],rmsy*gain,np.float32),"w":q.astype(np.float32)}


def map_quality(m,x,y,fit_y):
    p=delta(m,x-m["mx"])+m["my"];z=y-y.mean(0);err=p-y
    sy=np.maximum(fit_y.std(0),1e-6)
    def r2(a,b):return float(1-np.sum(a*a,dtype=np.float64)/max(float(np.sum(b*b,dtype=np.float64)),1e-10))
    return {"raw_r2":r2(err,z),"same_target_standardization_r2":r2(err/sy,z/sy)}


def reconstruct_role(net,r,role,batch):
    c=r["config"];selected=r[role]["validation"]["selected"];b=selected["block"]
    fr=r["splits"]["fit"];bare,_=batches(net,[prompt(q[0]) for q in fr],(b,),batch=batch)
    values={}
    for op in OPS:
        h,_=batches(net,icl(net,fr,fr,op,c["seed"]+100),(b,),batch=batch)
        values[op]=(h[b]-bare[b]).mean(0)*selected["dose"]
    val=[q for q in r["splits"]["val"] if q[0] in set(r[role]["validation"]["val_countries"])]
    if eligible(net,val)!=val:raise ValueError("original native val tokenization changed")
    base=score(net,val,[prompt(q[0]) for q in val],batch)[0]
    result,_=eval_pair(net,val,base,values,b,batch)
    replay=reproduced(result,selected)
    if not replay["pass"]:raise ValueError(f"{role} native pulse replay failed: {replay}")
    return values,b,replay


def sampled_corpus(path,r):
    c=r["config"]
    all_lines=clean_lines(Path(path).read_text(encoding="utf-8",errors="ignore").splitlines(),blocked())
    random.Random(c["seed"]+99).shuffle(all_lines)
    fl,hl,_,cal=calibration_samples(all_lines,c["max_lines"],c["fit_anchors"],c["held_anchors"],0,64)
    hashes=[hashlib.sha256("\n".join(z).encode()).hexdigest() for z in (fl,hl)]
    if hashes!=[r["calibration"]["fit_sha256"],r["calibration"]["held_sha256"]]:raise ValueError("neutral text samples do not reproduce the original receipt")
    return fl,hl,hashes


def per_map(net,r,m,name,A,B,AN,words,xh,yh,fit_y,b,batch,output):
    rng=np.random.default_rng(r["config"]["seed"]+831)
    M={op:delta(m,A[op]) for op in OPS}
    result={"quality":map_quality(m,xh,yh,fit_y),"geometry_raw":geometry(A,M,m),"alignment":alignment(M,B,512,738),"val":{},"test":{}}
    # Use the same native reference norms for BOTH methods before beta sweeping.
    # This separates direction comparisons from calibration-scale differences.
    matched={op:match(M[op],norm(B[op])) for op in OPS}
    result["norms"]={op:{"native":norm(B[op]),"raw_mapped":norm(M[op]),"norm_matched":norm(matched[op])} for op in OPS}
    mc=components(matched)
    result["norm_matched_geometry"]={"pair_cos":cos(matched[OPS[0]],matched[OPS[1]]),"m_d_cos":cos(mc["m"],mc["d"]),"alignment":alignment(matched,B,512,738)}
    if len(words)>=4:
        native=noun_states(net,b,words,batch)
        transported=np.stack([match(delta(m,AN[i]),norm(native[i])) for i in range(len(words))])
        perm=rng.permutation(len(B["capital"]));sign=rng.choice([-1.,1.],len(perm))
        result["noun_control"]={"n":len(words),"native":noun_check(net,b,words,native,batch),"mapped":noun_check(net,b,words,transported,batch),"shuffled":noun_check(net,b,words,transported[:,perm]*sign,batch)}
    val=[q for q in r["splits"]["val"] if q[0] in set(r["recipient"]["validation"]["val_countries"])]
    test=eligible(net,r["splits"]["test"])
    if len(val)<5 or len(test)<5:raise ValueError("too few paired cases")
    data={"val":val,"test":test};base={k:score(net,rows,[prompt(q[0]) for q in rows],batch)[0] for k,rows in data.items()}
    trials={"val":{},"test":{}}
    def evaluate(label,pair,split):
        result[split][label],trials[split][label]=eval_pair(net,data[split],base[split],pair,b,batch)
    # No test scores enter beta selection (country pool has been seen before).
    for key,pair in (("bare",None),("native",B),("raw_mapped",M)):
        evaluate(key,pair,"val")
    candidates={}
    for beta in BETAS:
        try:pair=sharpen(matched,beta)
        except ValueError:continue
        key="beta_"+beta_name(beta);candidates[key]=pair;evaluate(key,pair,"val")
    chosen=max(candidates,key=lambda k:rank_validation(result["val"][k]));selected=candidates[chosen]
    result["selected_beta_validation_only"]=chosen
    controls={"wrong_operation_equal_norm":{op:match(selected[OPS[1-i]],norm(selected[op])) for i,op in enumerate(OPS)},
              "identical_common":{op:components(selected)["m"] for op in OPS}}
    perm=rng.permutation(len(B["capital"]));sign=rng.choice([-1.,1.],len(perm))
    controls["shuffled_selected"]={op:selected[op][perm]*sign for op in OPS}
    for j in range(3):controls[f"random_angle_{j}"]=rotate_like(matched,selected,rng)
    for key,pair in (("bare",None),("native",B),("raw_mapped",M),("beta_1",matched),("selected",selected),*controls.items()):evaluate(key,pair,"test")
    result["test_gain_vs_matched_unsharpened"]=result["test"]["selected"]["selectivity"]-result["test"]["beta_1"]["selectivity"]
    result["test_selected_beats_random_angles"]=result["test"]["selected"]["selectivity"]>max(result["test"][f"random_angle_{j}"]["selectivity"] for j in range(3))
    result["excluded_test"]=[q[0] for q in r["splits"]["test"] if q not in test]
    meta={"task":"pulse_bridge_exploratory","model":net.name,"revision":net.revision,"block":b,"source_model":r["source"]["model"],"seed":r["config"]["seed"],"map":name,"beta":chosen,"source_only":False,"synthetic":bool(r.get("synthetic"))}
    save_library(output/f"{name}_selected.npz",selected,meta)
    # Separate cued-socket diagnostic: no new beta/dose search. The offset is
    # recipient-only on the ORIGINAL FIT countries. The familiar two arbitrary
    # cues choose which pulse to inject, but no gate or weights are installed.
    fr=r["splits"]["fit"];bare,_=batches(net,[prompt(q[0]) for q in fr],(b,),batch=batch)
    offset={}
    for op in OPS:
        h,_=batches(net,[cue_prompt(q[0],CUES[op]) for q in fr],(b,),batch=batch)
        offset[op]=(bare[b]-h[b]).mean(0)
    compensated={op:selected[op]+offset[op] for op in OPS};native_comp={op:B[op]+offset[op] for op in OPS}
    save_library(output/f"{name}_cued_compensated.npz",compensated,{**meta,"context_compensation":"recipient fit mean bare minus cued"})
    result["cued_socket"]={};trials["cued_socket"]={}
    for split,rows in data.items():
        er=paired_rows(net,rows);rr={"excluded_tokenization":[q[0] for q in rows if q not in er]};tt={}
        if er:
            for k,p in (("cued_bare",None),("foreign_direct",selected),("foreign_compensated",compensated),("native_compensated",native_comp)):
                rr[k],tt[k]=eval_pairs(net,er,b,batch,p)
        result["cued_socket"][split]=rr;trials["cued_socket"][split]=tt
    print(name,"beta",chosen,"test selectivity",result["test"]["selected"]["selectivity"],"test crossovers",result["test"]["selected"]["both"],flush=True)
    return result,trials


def run_seed(path,args,out):
    r=read(path);c=r["config"];seed=c["seed"]
    result={"seed":seed,"original_report":str(path),"original_report_sha256":file_hash(path),"original_status":r["status"],"original_gates":r["gates"],"pulse_gate":{k:pulse_pass(r[k]["validation"],c) for k in ("source","recipient")},"status":"partial","maps":{}}
    if r.get("synthetic") or c.get("centered"):raise ValueError("expected original real uncentered city duel report")
    if not all(result["pulse_gate"].values()):result["status"]="pulse_gate_failed_original";return result,{}
    fl,hl,hashes=sampled_corpus(args.calib_file,r);result["calibration_hashes"]=hashes
    from model import HF
    batch=args.batch or c["batch"]
    donor=HF(r["source"]["model"],c["device"],c["dtype"])
    try:
        if r["source"]["revision"] and donor.revision!=r["source"]["revision"]:raise ValueError("donor revision differs")
        donor.validate_continuations();A,a,ar=reconstruct_role(donor,r,"source",batch)
        x=donor.anchors(fl,(a,),batch)[a];xh=donor.anchors(hl,(a,),batch)[a]
        aw=[w for w in NOUNS if donor.token("Object:",w) is not None];AN=noun_states(donor,a,aw,batch) if aw else np.empty((0,donor.h),np.float32)
    finally:donor.close();del donor;gc.collect()
    receiver=HF(r["recipient"]["model"],c["device"],c["dtype"])
    try:
        if r["recipient"]["revision"] and receiver.revision!=r["recipient"]["revision"]:raise ValueError("recipient revision differs")
        receiver.validate_continuations();B,b,br=reconstruct_role(receiver,r,"recipient",batch)
        y=receiver.anchors(fl,(b,),batch)[b];yh=receiver.anchors(hl,(b,),batch)[b]
        result["native_replay"]={"source":ar,"recipient":br};result["blocks"]={"source":a,"recipient":b}
        inds=[i for i,w in enumerate(aw) if receiver.token("Object:",w) is not None];words=[aw[i] for i in inds];AN=AN[inds]
        sd=out/f"seed_{seed}";sd.mkdir(exist_ok=True)
        for role,values,block in (("source",A,a),("recipient",B,b)):
            info=r[role]
            save_library(sd/f"{role}_pulses.npz",values,{"task":"pulse_bridge_exploratory","model":info["model"],"revision":info["revision"],"block":block,"seed":seed,"source_only":role=="source","synthetic":False})
        trials={}
        for name,f in (("ridge",lambda:fit(x,y,c["rank"],c["ridge"])),("raw_scaled_procrustes",lambda:raw_procrustes(x,y))):
            try:
                m=f();np.savez(sd/f"{name}_map.npz",**m)
                result["maps"][name],trials[name]=per_map(receiver,r,m,name,A,B,AN,words,xh,yh,y,b,batch,sd)
                del m
            except Exception as exc:result["maps"][name]={"status":"error","error":str(exc)}
            serialize(sd/"report.json",result);serialize(sd/"trials.json",trials)
        result["status"]="complete" if all("test" in z for z in result["maps"].values()) else "partial_map_failure"
        return result,trials
    finally:receiver.close();gc.collect()


def main(args):
    man=read(args.manifest);out=Path(args.out)/f"{time.strftime('%Y%m%d-%H%M%S')}_pulse_bridge_study";out.mkdir(parents=True,exist_ok=False)
    summary={"scope":"exploratory pulse-gated ridge vs raw scaled Procrustes; not the original replication; no weight edits","manifest_sha256":file_hash(Path(args.manifest)),"entries":[]}
    for e in man["entries"]:
        if not e.get("duel_path"):summary["entries"].append({"seed":e["seed"],"status":"missing_original_report"});continue
        path=Path(e["duel_path"])/"report.json"
        # Default seed 0 stays a documented pilot, not counted as new replication.
        if e["seed"]==0 and not args.include_pilot:summary["entries"].append({"seed":0,"status":"original_pilot_not_rerun"});continue
        try:r,t=run_seed(path,args,out)
        except Exception as exc:r={"seed":e["seed"],"status":"error","error":str(exc)};t={}
        summary["entries"].append({**r,"maps":r.get("maps",{})});serialize(out/"report.json",summary)
        if t:
            sd=out/f"seed_{e['seed']}";serialize(sd/"report.json",r);serialize(sd/"trials.json",t)
        print("seed",e["seed"],r["status"],flush=True)
    serialize(out/"report.json",summary);print("Saved",out,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("manifest");p.add_argument("--calib-file",required=True)
    p.add_argument("--out",default="runs");p.add_argument("--batch",type=int);p.add_argument("--include-pilot",action="store_true");main(p.parse_args())
