"""Evaluate the saved native two-neuron patch, without fitting or selecting anything.
Fresh operand family: all US states whose 2020 Census largest place differs from
its capital. No new direction, gain, gate, cue or block is selected in this run.
"""
import argparse,hashlib,json,random,time
from pathlib import Path
import numpy as np
from compile_gated import Patch,CUES,OPS,cue_prompt,fidelity,prose_kl,pair_summary
from contrast_duel import file_hash,norm
from duel import score
from duel_data import blocked
from gated_math import silu
from portable import batches,serialize
from tasks import prompt,clean_lines

# Sources: US Census Bureau largest incorporated place/town/village in 2020:
# https://www2.census.gov/programs-surveys/sis/resources/slide-rule.pdf (page 3)
# State capital list: https://www2.census.gov/govs/pubs/cffr/cffr87.pdf (Appendix C)
# All 33 distinct pairs; not selected on model performance. City names use common
# English spellings; New York City is the Census table's New York.
STATES=(
    ("Alabama","Montgomery","Huntsville"),("Alaska","Juneau","Anchorage"),
    ("California","Sacramento","Los Angeles"),("Connecticut","Hartford","Bridgeport"),
    ("Delaware","Dover","Wilmington"),("Florida","Tallahassee","Jacksonville"),
    ("Illinois","Springfield","Chicago"),("Kansas","Topeka","Wichita"),
    ("Kentucky","Frankfort","Louisville"),("Louisiana","Baton Rouge","New Orleans"),
    ("Maine","Augusta","Portland"),("Maryland","Annapolis","Baltimore"),
    ("Michigan","Lansing","Detroit"),("Minnesota","St. Paul","Minneapolis"),
    ("Missouri","Jefferson City","Kansas City"),("Montana","Helena","Billings"),
    ("Nebraska","Lincoln","Omaha"),("Nevada","Carson City","Las Vegas"),
    ("New Hampshire","Concord","Manchester"),("New Jersey","Trenton","Newark"),
    ("New Mexico","Santa Fe","Albuquerque"),("New York","Albany","New York City"),
    ("North Carolina","Raleigh","Charlotte"),("North Dakota","Bismarck","Fargo"),
    ("Oregon","Salem","Portland"),("Pennsylvania","Harrisburg","Philadelphia"),
    ("South Carolina","Columbia","Charleston"),("South Dakota","Pierre","Sioux Falls"),
    ("Texas","Austin","Houston"),("Vermont","Montpelier","Burlington"),
    ("Virginia","Richmond","Virginia Beach"),("Washington","Olympia","Seattle"),
    ("Wisconsin","Madison","Milwaukee"),
)
NEW_CUES=("dax","flim","narg","zib")

def read_json(p):return json.loads(Path(p).read_text(encoding="utf-8"))

def load_frozen(run):
    """Use exactly this validation-passing receipt; the original weights will be
    checked by equality before any temporary replacement is activated."""
    run=Path(run);r=read_json(run/"compile_report.json")
    if r.get("status")!="complete" or not r.get("native",{}).get("gate") or not all(r["native"]["checks"].values()):
        raise ValueError("requires an actual validation-passing native receipt")
    if r.get("scope")!="native_only_no_transport_claim" or not r.get("decoupled_up_exploratory"):
        raise ValueError("this evaluator expects the native decoupled-up patch")
    path=run/"native_patch.npz"
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z["meta"]));ids=z["indices"].astype(int).tolist()
        rows={k:np.asarray(z[k],np.float32) for k in ("gate","up","down")}
        old={k:np.asarray(z["old_"+k],np.float32) for k in rows}
    if (meta.get("mode")!="native" or not meta.get("validated") or meta.get("cues")!=CUES or
        ids!=r["selected_neurons"]["indices"] or meta["block"]!=r["selected_neurons"]["block"]):
        raise ValueError("patch metadata disagrees with compiler receipt")
    a=r["effective_gate"]["alpha"];g=r["effective_gate"]["gain"]
    if g<=0 or a<=0:raise ValueError("invalid frozen gate scale")
    m,d=(rows["down"]*(silu(a)/g)).T
    values={"capital":(m+d).astype(np.float32),"largest":(m-d).astype(np.float32)}
    expected=r["cue_adaptation"]["candidates"][r["cue_adaptation"]["selected_validation_only"]]["norms"]
    if not all(np.isclose(norm(values[k]),expected[k],rtol=3e-5) for k in OPS):raise ValueError("saved pulse norms do not match selected receipt")
    if any(not np.isfinite(v).all() for v in [*rows.values(),*old.values()]):raise ValueError("nonfinite weights")
    return r,meta,ids,rows,old,values,file_hash(path)

def prompt_arm(x,op,arm):
    if arm=="language":
        action="Return the capital city of the U.S. state." if op=="capital" else "Return the largest city by population of the U.S. state."
        return action+"\n\n"+prompt(x)
    return cue_prompt(x,CUES[op])

def evaluate(net,rows,block,batch,arm,values=None):
    pairs={};raws={}
    for op in OPS:
        pairs[op],raws[op]=score(net,rows,[prompt_arm(r[0],op,arm) for r in rows],batch,None if values is None else (block,values[op]))
    s,trials=pair_summary(pairs["capital"],pairs["largest"],rows)
    for j,op in enumerate(OPS):
        good=0
        for i,row in enumerate(trials):
            target=raws[op][i*2+j];correct=int(target["first_top_id"])==int(target["first_id"])
            row[op+"_desired_first_token_top1"]=correct;row[op+"_first_top_token"]=target["first_top"];good+=correct
        s[op+"_first_token_top1"]=good/len(rows)
    return s,trials

def fresh_negatives(net,rows,block,batch,patch,values):
    prompts=[cue_prompt(row[0],cue) for row in rows for cue in NEW_CUES]
    a,_=batches(net,prompts,(block,),batch=batch)
    with patch:b,_=batches(net,prompts,(block,),batch=batch)
    ratios=np.linalg.norm(b[block]-a[block],axis=1)/max(float(np.mean([norm(v) for v in values.values()])),1e-10)
    return {"max":float(ratios.max()),"mean":float(ratios.mean()),"cases":[{"operand":r[0],"cue":c,"ratio":float(ratios[i*len(NEW_CUES)+j])} for i,r in enumerate(rows) for j,c in enumerate(NEW_CUES)]}

def fresh_prose(path,seed):
    import re
    blocked_base=blocked()|set(CUES.values())|{"drask","plim"}
    lines=clean_lines(Path(path).read_text(encoding="utf-8",errors="ignore").splitlines(),blocked_base)
    random.Random(seed).shuffle(lines)
    lines=list(dict.fromkeys(" ".join(x.split()[:32]) for x in lines))
    # Exact same original sampling order; exclude all prior 112 lines, then
    # filter state/city words. Avoid selecting prose on model results.
    extra=set(re.findall(r"\w+"," ".join(w.lower() for row in STATES for w in row)))|set(NEW_CUES)
    out=clean_lines(lines[112:],extra)[:64]
    if len(out)<64:raise ValueError("need 64 unused clean corpus lines")
    return out

def main(args):
    run=Path(args.compile_dir);r,meta,ids,rows,old,values,sha=load_frozen(run)
    source=read_json(run.parent.parent/"report.json");cfg=source["config"]
    from model import HF
    net=HF(meta["model"],cfg["device"],cfg["dtype"])
    out=Path(args.out)/f"{time.strftime('%Y%m%d-%H%M%S')}_frozen_states";out.mkdir(parents=True,exist_ok=False)
    report={"status":"partial","scope":"frozen native patch, fresh US state operand family, no refitting",
            "source_compile":str(run),"source_report_sha256":file_hash(run/"compile_report.json"),"patch_sha256":sha,
            "model":meta["model"],"revision":net.revision,"block":meta["block"],"indices":ids,"planned":len(STATES),"results":{}}
    trials={}
    def save():serialize(out/"report.json",report);serialize(out/"trials.json",trials)
    save()
    try:
        if meta["revision"] and meta["revision"]!=net.revision:raise ValueError("model revision differs")
        b=meta["block"];batch=args.batch or cfg["batch"]
        mlp=net.layers[b].mlp
        actual={"gate":mlp.gate_proj.weight[ids,:],"up":mlp.up_proj.weight[ids,:],"down":mlp.down_proj.weight[:,ids]}
        for k,v in actual.items():
            if not np.array_equal(v.detach().float().cpu().numpy(),old[k]):raise ValueError("saved original rows differ from loaded checkpoint: "+k)
        net.validate_continuations();patch=Patch(mlp,ids,rows)
        for label,operand in (("plain_state",lambda x:x),("typed_state",lambda x:"US state of "+x)):
            allrows=[(operand(x),c,l) for x,c,l in STATES]
            eligible=[q for q in allrows if all(net.continuation_ids(prompt_arm(q[0],op,a),city) is not None for op in OPS for a in ("language","cued") for city in q[1:])]
            if not eligible:raise ValueError("no scoreable state rows")
            s=report["results"].setdefault(label,{"excluded_tokenization":[q[0] for q in allrows if q not in eligible]});t=trials.setdefault(label,{})
            for arm,p in (("language",None),("bare",None),("direct",values)):
                s[arm],t[arm]=evaluate(net,eligible,b,batch,arm,p)
            with patch:s["compiled"],t["compiled"]=evaluate(net,eligible,b,batch,"compiled")
            s["fidelity"]=fidelity(net,eligible,b,batch,patch,values)
            s["novel_wrong_cues"]=fresh_negatives(net,eligible,b,batch,patch,values)
            print(label,"compiled",s["compiled"],"novel cue leak max",s["novel_wrong_cues"]["max"],flush=True);save()
        prose=fresh_prose(args.calib_file,r["config"]["seed"])
        report["fresh_prose_sha256"]=hashlib.sha256("\n".join(prose).encode()).hexdigest()
        report["fresh_prose"]=prose_kl(net,patch,prose,batch)
        report["status"]="complete";save();print("Saved frozen test",out,flush=True)
    finally:net.close()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("compile_dir");p.add_argument("--calib-file",required=True)
    p.add_argument("--batch",type=int);p.add_argument("--out",default="runs");a=p.parse_args();main(a)
