"""Diagnose a saved city-duel bridge; no donor reload, map fit or weight edits."""
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
from bridge import delta
from duel import icl, eligible, score, joint, rank_validation
from duel_data import OPS, SENSITIVE, ROWS
from tasks import prompt
from portable import batches, save_library, serialize

EPS=1e-10
BETAS=(0.,1.,2.,4.,8.,float("inf"))

def norm(x):return float(np.linalg.norm(x))
def unit(x):
    n=norm(x)
    if n<EPS:raise ValueError("degenerate direction")
    return x/n
def cos(x,y):
    if min(norm(x),norm(y))<EPS:return None
    return float(np.clip(np.dot(unit(x),unit(y)),-1.,1.))
def ratio(x,y):return float(x/y) if abs(y)>EPS else None
def beta_name(b):return "inf" if math.isinf(b) else f"{b:g}"
def components(p):
    return {"m":(p["capital"]+p["largest"])/2,"d":(p["capital"]-p["largest"])/2}

def file_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for buf in iter(lambda:f.read(1024*1024),b""):h.update(buf)
    return h.hexdigest()

def library(path):
    with np.load(path,allow_pickle=False) as lib:
        p={op:np.asarray(lib[op],dtype=np.float32) for op in OPS}
        meta=json.loads(str(lib["meta"]))
    if any(v.ndim!=1 or not np.isfinite(v).all() for v in p.values()):
        raise ValueError(f"{path}: invalid pulse vector")
    if len({v.shape for v in p.values()})!=1:raise ValueError("pulse widths differ")
    return p,meta

def load_run(run):
    report=json.loads((run/"report.json").read_text(encoding="utf-8"))
    cfg=report["config"]
    if report["status"]!="complete" or cfg.get("task") not in (None,"city_duel") or "map" not in report:
        raise ValueError("Need a complete city_duel run, not a selection/skills or failed run.")
    A,am=library(run/"source_library.npz")
    M,mm=library(run/"mapped_library.npz")
    for meta,role,flag in ((am,"source",True),(mm,"recipient",False)):
        info=report[role]
        if (meta["task"]!="city_duel" or meta["seed"]!=cfg["seed"] or
            meta["block"]!=info["validation"]["selected"]["block"] or
            meta["model"]!=info["model"] or meta["revision"]!=info["revision"] or
            bool(meta["source_only"])!=flag or bool(meta.get("synthetic"))!=bool(report["synthetic"])):
            raise ValueError(f"{role} library metadata does not match report.json")
    if am.get("dose")!=1.0 or mm.get("dose_applied")!=1.0:
        raise ValueError("Expected already-dosed city-duel vectors")
    if mm.get("source_model")!=am["model"]:raise ValueError("source model mismatch")
    with np.load(run/"map_early.npz",allow_pickle=False) as f:
        W={key:f[key] for key in ("mx","my","sx","sy","w")}
    if any(not np.isfinite(a).all() for a in W.values()) or np.any(W["sx"]<=0) or np.any(W["sy"]<=0):
        raise ValueError("invalid map")
    ha,hb=len(A["capital"]),len(M["capital"])
    if W["w"].shape!=(ha,hb) or W["sx"].shape!=(ha,) or W["sy"].shape!=(hb,):
        raise ValueError("map/vector dimensions differ")
    errors={op:ratio(norm(delta(W,A[op])-M[op]),norm(M[op])) for op in OPS}
    if any(e is None or e>2e-5 for e in errors.values()):
        raise ValueError(f"saved mapped pulses disagree with saved source/map: {errors}")
    for op in OPS:
        for role,v in (("source",A[op]),("mapped",M[op])):
            if not np.isclose(norm(v),report["norms"][op][role],rtol=2e-5,atol=1e-5):
                raise ValueError(f"{op} {role} norm differs from original report")
    return report,A,M,W,errors

def geometry(A,M,W):
    a=components(A);m=components(M)
    result={"source_pair_cos":cos(A["capital"],A["largest"]),
            "mapped_pair_cos":cos(M["capital"],M["largest"]),
            "components":{}}
    for k in ("m","d"):
        z=a[k]/W["sx"];zout=z@W["w"]
        result["components"][k]={"source_norm":norm(a[k]),"mapped_norm":norm(m[k]),
            "raw_gain":ratio(norm(m[k]),norm(a[k])),
            "standardized_source_norm":norm(z),"standardized_mapped_norm":norm(zout),
            "standardized_gain":ratio(norm(zout),norm(z)),
            "linearity_error":norm(delta(W,a[k])-m[k])}
    for k in ("raw_gain","standardized_gain"):
        gm=result["components"]["m"][k]; gd=result["components"]["d"][k]
        result[k+"_contrast_over_common"]=None if gm is None or gd is None else ratio(gd,gm)
    result["source_d_over_m"]=ratio(norm(a["d"]),norm(a["m"]))
    result["mapped_d_over_m"]=ratio(norm(m["d"]),norm(m["m"]))
    result["source_m_d_cos"]=cos(a["m"],a["d"])
    result["mapped_m_d_cos"]=cos(m["m"],m["d"])
    return result

def rowspace(W,A,rank,seed):
    """Estimate retained standardized source subspace, without fitting any map.
    Randomized range finder on saved W; report approximation quality."""
    w=np.asarray(W["w"],dtype=np.float32)
    k=min(rank,min(w.shape))
    if k>512:return {"status":"skipped rank above 512"}
    rng=np.random.default_rng(seed)
    q,_=np.linalg.qr(w@rng.normal(size=(w.shape[1],min(k+12,min(w.shape)))).astype(np.float32),mode="reduced")
    compact=q.T@w
    u,s,_=np.linalg.svd(compact,full_matrices=False)
    if not len(s) or s[0]<EPS:return {"status":"zero map"}
    keep=min(k,int((s>s[0]*1e-6).sum()))
    basis=q@u[:,:keep]
    # The discarded energy includes both range-finder error and retained-rank cut.
    energy=float(np.sum(s[:keep].astype(np.float64)**2)/max(float(np.sum(w.astype(np.float64)**2)),EPS))
    out={"status":"approximate","retained_rank":keep,"map_frobenius_energy_fraction":min(1.,energy)}
    for k,v in components(A).items():
        z=v/W["sx"]
        out[k+"_standardized_squared_projection_fraction"]=ratio(norm(basis.T@z)**2,norm(z)**2)
    return out

def alignment(M,B,draws,seed):
    m,b=components(M),components(B)
    rng=np.random.default_rng(seed); null={k:[] for k in ("m","d")}
    for _ in range(draws):
        perm=rng.permutation(len(m["m"]));sgn=rng.choice([-1.,1.],len(perm))
        for k in null:
            c=cos(m[k][perm]*sgn,b[k])
            if c is not None:null[k].append(c)
    out={}
    for k in null:
        observed=cos(m[k],b[k]);n=np.asarray(null[k])
        out[k]={"cosine":observed,"null_mean":float(n.mean()) if len(n) else None,
                "null_p95":float(np.quantile(n,.95)) if len(n) else None,
                "null_abs_p95":float(np.quantile(abs(n),.95)) if len(n) else None,
                "positive_tail_empirical_p":float((1+np.sum(n>=observed))/(1+len(n))) if len(n) and observed is not None else None,
                "draws":len(n)}
    out["mapped_d_vs_native_m"]=cos(m["d"],b["m"])
    out["mapped_m_vs_native_d"]=cos(m["m"],b["d"])
    out["native_pair_cos"]=cos(B["capital"],B["largest"])
    out["native_d_over_m"]=ratio(norm(b["d"]),norm(b["m"]))
    return out

def sharpen(pair,beta,mode="angular",equal_norm=False):
    """Exact SemanticControlKnob geometry, or Gemini's signed m +/- beta*d.
    Each original norm is maintained unless equal_norm is explicitly requested."""
    c=components(pair)
    if norm(c["m"])<=1e-6*max(norm(v) for v in pair.values()) and beta!=1:
        if mode=="angular" or beta==0:raise ValueError("mean direction is degenerate")
    n={op:norm(v) for op,v in pair.items()}
    if equal_norm:n={op:sum(n.values())/len(n) for op in OPS}
    result={}
    if beta==1:
        return {op:np.asarray(unit(v)*n[op],dtype=np.float32) if equal_norm else v.copy() for op,v in pair.items()}
    for op,v in pair.items():
        if mode=="angular":
            u=unit(c["m"]);a=float(v@u);e=v-a*u
            direction=u if beta==0 else e if math.isinf(beta) else a*u+beta*e
            # Floating-point subtraction of parallel vectors can leave numerical
            # crumbs. Infinity is not a meaningful angle when e is negligible.
            if math.isinf(beta) and norm(e)<=1e-6*norm(v):raise ValueError("no resolved orthogonal contrast")
        else:
            d=c["d"]*(1 if op=="capital" else -1)
            direction=d if math.isinf(beta) else c["m"]+beta*d
        result[op]=np.asarray(unit(direction)*n[op],dtype=np.float32)
    return result

def rotate_like(original,turned,rng):
    """One random same-angle turn per operation, same norm as intervention."""
    result={}
    for op,v in original.items():
        u=unit(v);c=cos(v,turned[op])
        if c is None:raise ValueError("zero turn")
        if abs(1-c)<1e-7:result[op]=unit(v)*norm(turned[op]);continue
        z=rng.normal(size=len(v));z-=float(z@u)*u
        result[op]=np.asarray(norm(turned[op])*(c*u+math.sqrt(max(0,1-c*c))*unit(z)),dtype=np.float32)
    return result

def reconstruct(net,report,batch):
    cfg=report["config"]; chosen=report["recipient"]["validation"]["selected"]
    b=chosen["block"];dose=chosen["dose"]
    fr=report["splits"]["fit"];texts=[prompt(r[0]) for r in fr]
    bare,_=batches(net,texts,(b,),batch=batch)
    p={}
    for op in OPS:
        st,_=batches(net,icl(net,fr,fr,op,cfg["seed"]+100),(b,),batch=batch)
        p[op]=(st[b]-bare[b]).mean(0)
    if cfg.get("centered"):
        m=components(p)["m"];p={op:v-m for op,v in p.items()}
    return {op:v*dose for op,v in p.items()}

def eval_pair(net,rows,baseline,pair,block,batch):
    texts=[prompt(r[0]) for r in rows]
    if pair is None:a=b=baseline
    else:
        a,_=score(net,rows,texts,batch,(block,pair["capital"]))
        b,_=score(net,rows,texts,batch,(block,pair["largest"]))
    s=joint(a,b)
    s["capital_lift"]=float((a[:,0]-baseline[:,0]).mean())
    s["largest_lift"]=float((b[:,1]-baseline[:,1]).mean())
    core=np.array([r[0] not in SENSITIVE for r in rows])
    if core.any():s["core_subset"]=joint(a[core],b[core])
    trials=[{"country":r[0],"capital":r[1],"largest":r[2],
             "capital_pulse_logp":a[i].tolist(),"largest_pulse_logp":b[i].tolist(),
             "capital_margin":float(a[i,0]-a[i,1]),"largest_margin":float(b[i,1]-b[i,0]),
             "crossover":bool((a[i,0]>a[i,1]) and (b[i,1]>b[i,0]))} for i,r in enumerate(rows)]
    return s,trials

def reproduced(now,old,tolerance=.25):
    """Margin-level repeat check; allows small numerical precision differences."""
    checks={k:float(now[k]-old[k]) for k in ("capital_margin","largest_margin","selectivity")}
    # Count can differ by one on near ties, but large average-margin discrepancies
    # tell us the original model/socket/dtype is not being reproduced.
    ok=now["n"]==old["n"] and abs(now["both"]-old["both"])<=1/max(1,old["n"])+1e-8 and max(abs(x) for x in checks.values())<=tolerance
    return {"pass":bool(ok),"differences":checks,"n":now["n"],"expected_n":old["n"]}

def trial_reproduction(trials,old):
    checks={}
    for new_name,old_name in (("bare","bare"),("native","native"),("beta_1","mapped")):
        a=trials[new_name];b=old[old_name]
        if [(r["country"],r["capital"],r["largest"]) for r in a]!=[(r["country"],r["capital"],r["largest"]) for r in b]:
            checks[new_name]={"pass":False,"reason":"country or candidate order changed"}
            continue
        diffs=[abs(x[k]-y[k]) for x,y in zip(a,b) for k in ("capital_margin","largest_margin")]
        checks[new_name]={"pass":bool(max(diffs)<=.75 and np.mean(diffs)<=.25),
                          "max_absolute_margin_difference":float(max(diffs)),
                          "mean_absolute_margin_difference":float(np.mean(diffs))}
    return checks

def main(args):
    run=Path(args.run)
    rep,A,M,W,errors=load_run(run)
    out=run/f"contrast_{args.mode}_{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(exist_ok=False)
    report={"status":"geometry_only","original_run":str(run),"config":vars(args),"synthetic":rep["synthetic"],
            "artifact_sha256":{f:file_hash(run/f) for f in ("report.json","source_library.npz","mapped_library.npz","map_early.npz")},
            "original_gates":rep["gates"],"map_reproduction_relative_error":errors,
            "geometry":geometry(A,M,W)}
    if not args.skip_rowspace:
        report["retained_subspace"]=rowspace(W,A,rep["config"]["rank"],args.seed)
    def save():serialize(out/"contrast_report.json",report)
    if (run/"trials.json").exists():report["artifact_sha256"]["trials.json"]=file_hash(run/"trials.json")
    if not rep["recipient"]["revision"]:report["revision_warning"]="Original checkpoint revision unavailable; consistency checked by vectors and behavioral replay."
    save()
    print("Map geometry:",json.dumps(report["geometry"],indent=2),flush=True)
    if args.geometry_only:
        print("Saved",out,flush=True);return out
    cfg=rep["config"]
    batch=args.batch if args.batch is not None else cfg["batch"]
    if rep["synthetic"]:
        from duel_toy import DuelToy
        net=DuelToy(rep["recipient"]["model"],cfg["seed"],ROWS)
    else:
        from model import HF
        net=HF(rep["recipient"]["model"],args.device or cfg["device"],args.dtype or cfg["dtype"])
        net.validate_continuations()
    try:
        if rep["recipient"]["revision"] and net.revision!=rep["recipient"]["revision"]:raise ValueError("model revision differs")
        if net.h!=len(M["capital"]):raise ValueError("recipient width differs")
        block=rep["map"]["recipient_block"]
        if block!=rep["recipient"]["validation"]["selected"]["block"]:raise ValueError("block mismatch")
        B=reconstruct(net,rep,batch)
        report["native_reconstruction"]={op:{"original_norm":rep["norms"][op]["native"],"reconstructed_norm":norm(B[op]),
            "relative_error":abs(norm(B[op])-rep["norms"][op]["native"])/max(rep["norms"][op]["native"],EPS)} for op in OPS}
        report["alignment"]=alignment(M,B,args.null_draws,args.seed+19)
        save_library(out/"native_library.npz",B,{"model":net.name,"revision":net.revision,"block":block,
            "seed":cfg["seed"],"task":"city_duel_native_reconstructed","source_only":False,
            "prompt":"Input: {input}\nResult:","synthetic":rep["synthetic"]})
        # Freeze original eligible validation countries and original eligible test set.
        val_names=set(rep["recipient"]["validation"]["val_countries"])
        val=[r for r in rep["splits"]["val"] if r[0] in val_names]
        test=[r for r in rep["splits"]["test"] if r[0] not in rep["excluded_test"]]
        for rows in (val,test):
            if len(eligible(net,rows))!=len(rows):raise ValueError("original paired tokenization no longer reproduced")
        if len(test)!=rep["eligible_test"]:raise ValueError("test count differs")
        data={"val":val,"test":test}
        base={k:score(net,rows,[prompt(r[0]) for r in rows],batch)[0] for k,rows in data.items()}
        metrics={"val":{},"test":{}};trials={"val":{},"test":{}}
        def evaluate(name,pulse,which):
            for split in which:
                s,t=eval_pair(net,data[split],base[split],pulse,block,batch)
                metrics[split][name]=s;trials[split][name]=t
            print(name, "/".join(which),"selectivity",*[round(metrics[k][name]["selectivity"],3) for k in which],flush=True)
            if report["status"] in ("sweeping","validation_sweep_complete"):
                report["results"]=metrics
                serialize(out/"contrast_trials.json",trials);save()
        for name,p in (("bare",None),("native",B),("beta_1",M)):
            evaluate(name,p,("val","test"))
        report["reproduction"]={
            "native_validation":reproduced(metrics["val"]["native"],rep["recipient"]["validation"]["selected"]),
            "native_test":reproduced(metrics["test"]["native"],rep["results"]["native"]),
            "mapped_test":reproduced(metrics["test"]["beta_1"],rep["results"]["mapped"]),
            "bare_test":reproduced(metrics["test"]["bare"],rep["results"]["bare"])}
        if (run/"trials.json").exists():
            expected=json.loads((run/"trials.json").read_text(encoding="utf-8"))
            report["per_trial_reproduction"]=trial_reproduction(trials["test"],expected)
        else:report["per_trial_reproduction_warning"]="Original trials.json unavailable."
        if (any(x["relative_error"]>.02 for x in report["native_reconstruction"].values()) or
                not all(x["pass"] for x in report["reproduction"].values()) or
                not all(x["pass"] for x in report.get("per_trial_reproduction",{}).values())):
            report["status"]="reproduction_failed";report["results"]=metrics
            serialize(out/"contrast_trials.json",trials);save()
            print("NO READING: original run was not reproduced. Saved",out,flush=True);return out
        report["status"]="sweeping";report["results"]=metrics;save()
        # Predeclared angles. Choose beta on validation only; test grid is
        # exploratory because the original test rows already have been inspected.
        pair_by_beta={"1":M}
        geometry_by_beta={"1":{"norms":{op:norm(v) for op,v in M.items()},"angles_deg":{op:0. for op in OPS}}}
        skipped={};sweep_arms={}
        rng=np.random.default_rng(args.seed+41)
        for beta in BETAS:
            key=beta_name(beta)
            if beta==1:continue
            try:p=sharpen(M,beta,args.mode)
            except ValueError as e:skipped[key]=str(e);continue
            pair_by_beta[key]=p
            geometry_by_beta[key]={"norms":{op:norm(v) for op,v in p.items()},
                    "angles_deg":{op:math.degrees(math.acos(cos(M[op],p[op]))) for op in OPS},
                    "pair_cos":cos(p["capital"],p["largest"])}
            sweep_arms["beta_"+key]=p
            evaluate("beta_"+key,p,("val",))
            for j in range(args.random_draws):
                random_p=rotate_like(M,p,rng)
                name=f"random_{key}_{j}"
                geometry_by_beta[key].setdefault("random_angles_deg",[]).append(
                    {op:math.degrees(math.acos(cos(M[op],random_p[op]))) for op in OPS})
                sweep_arms[name]=random_p
                evaluate(name,random_p,("val",))
        chosen=max(pair_by_beta,key=lambda k:rank_validation(metrics["val"]["beta_"+k]))
        # Arbitrary tie-breaking prefers unchanged/least change, specified up front.
        best=rank_validation(metrics["val"]["beta_"+chosen])
        chosen=min([k for k in pair_by_beta if rank_validation(metrics["val"]["beta_"+k])==best],
                   key=lambda k:(abs(float(k)-1),float(k)))
        report["selected_beta_validation_only"]=chosen
        report["beta_geometry"]=geometry_by_beta;report["skipped_betas"]=skipped
        report["status"]="validation_sweep_complete";save()
        print("Frozen validation choice:",chosen,flush=True)
        for name,p in sweep_arms.items():evaluate(name,p,("test",))
        bsel=float(chosen)
        # Separate norm confound: exactly equal amplitude in both arms.
        for key in dict.fromkeys(("0","1",chosen)):
            if key not in pair_by_beta:continue
            try:p=sharpen(M,float(key),args.mode,equal_norm=True)
            except ValueError:continue
            evaluate("equal_norm_"+key,p,("val","test"))
        # Test the same selected angle/gain on the native pair as a diagnostic,
        # without selecting a new native beta from test results.
        if chosen!="1":
            try:native_sharp=sharpen(B,bsel,args.mode)
            except ValueError as e:report["native_selected_beta_skipped"]=str(e)
            else:evaluate("native_beta_"+chosen,native_sharp,("val","test"))
        # Same vector in both arms: guaranteed zero selectivity except numerical noise.
        cm=components(M)["m"]
        evaluate("common_identical",{op:cm for op in OPS},("val","test"))
        report["beta_geometry"]=geometry_by_beta;report["skipped_betas"]=skipped
        report["selected_beta_validation_only"]=chosen
        report["results"]=metrics
        tests=metrics["test"];chosen_result=tests["beta_"+chosen]
        controls=[tests[f"random_{chosen}_{j}"]["selectivity"] for j in range(args.random_draws) if f"random_{chosen}_{j}" in tests]
        improvement=chosen_result["selectivity"]-tests["beta_1"]["selectivity"]
        pval=report["alignment"]["d"]["positive_tail_empirical_p"]
        equal0=tests.get("equal_norm_1");equal1=tests.get("equal_norm_"+chosen)
        flags={"positive_directional_alignment_above_null":bool(pval is not None and pval<=.05 and report["alignment"]["d"]["cosine"]>0),
               "validation_chose_sharpening":bsel>1,
               "heldout_selectivity_lift_ge_0_5":improvement>=.5,
               "beats_all_angle_controls":bool(controls and chosen_result["selectivity"]>max(controls)),
               "joint_crossover_improved":chosen_result["both"]>tests["beta_1"]["both"],
               "equal_norm_selectivity_improved":bool(equal0 and equal1 and equal1["selectivity"]>equal0["selectivity"])}
        report["diagnostic"]={"flags":flags,"heldout_selectivity_improvement":improvement,
              "matched_angle_control_selectivities":controls,
              "interpretation":"exploratory_sharpening_signal_replicate" if all(flags.values()) and not rep["gates"] and not rep["synthetic"] else "not_decisive_inspect_geometry_and_controls",
              "warning":"The original test split was already observed; this is exploratory. Norm gain and cosine do not prove a subspace or a circuit."}
        if rep["synthetic"]:report["diagnostic"]["interpretation"]="synthetic_not_evidence"
        report["status"]="complete";serialize(out/"contrast_trials.json",trials);save()
        print("Selected beta (validation only):",chosen,"\n",json.dumps(report["diagnostic"],indent=2),"\nSaved",out,flush=True)
        return out
    finally:
        net.close()

def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",help="completed city-duel run directory with all three local .npz files")
    p.add_argument("--mode",choices=("angular","mixture"),default="angular")
    p.add_argument("--geometry-only",action="store_true",help="CPU-only source/map survival and retained-subspace check")
    p.add_argument("--skip-rowspace",action="store_true")
    p.add_argument("--random-draws",type=int,default=3)
    p.add_argument("--null-draws",type=int,default=512)
    p.add_argument("--seed",type=int,default=719)
    p.add_argument("--batch",type=int);p.add_argument("--device");p.add_argument("--dtype",choices=("auto","float32","float16","bfloat16"))
    a=p.parse_args(argv)
    if a.random_draws<1 or a.null_draws<20 or (a.batch is not None and a.batch<1):p.error("need >=1 random turn, >=20 null draws, and positive batch")
    return a

if __name__=="__main__":main(parse())
