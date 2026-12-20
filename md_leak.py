"""Wrong-cue leakage and prose cost of the frozen patch at chosen m/d scales.
Write size AND its effect on the next-token distribution. Nothing is fitted."""
import sys,time
from pathlib import Path
import numpy as np
from compile_gated import Patch,CUES,NULL_CUE,EXTRA_CUE,cue_prompt,paired_rows,prose_kl
from duel_data import ROWS
from frozen_state_eval import STATES,NEW_CUES,load_frozen,fresh_prose,read_json
from portable import batches,serialize
from tasks import prompt

COND={"saved":(1,1),"m.75":(.75,1),"m.75_d1.3":(.75,1.3),"units_removed":(0,0)}

def logsm(x):
    x=x.astype(np.float64);x=x-x.max(1,keepdims=True);return x-np.log(np.exp(x).sum(1,keepdims=True))

def main(run,calib,ref="runs/20261219-190835_frozen_states"):
    r,meta,ids,w,old,values,sha=load_frozen(run)
    from model import HF
    net=HF(meta["model"]);b=meta["block"];mlp=net.layers[b].mlp
    for k,v in (("gate",mlp.gate_proj.weight[ids,:]),("up",mlp.up_proj.weight[ids,:]),("down",mlp.down_proj.weight[:,ids])):
        if not np.array_equal(v.float().cpu().numpy(),old[k]):raise ValueError("checkpoint rows differ: "+k)
    m=(values["capital"]+values["largest"])/2;d=(values["capital"]-values["largest"])/2;B=np.stack([m,d])
    unit=float(np.mean([np.linalg.norm(v) for v in values.values()]))
    P=lambda a:Patch(mlp,ids,{**w,"down":w["down"]*np.array(a,np.float32)})
    sets={"plain":[x[0] for x in STATES],"typed":["US state of "+x[0] for x in STATES],"country":[x[0] for x in paired_rows(net,ROWS)]}
    prose=fresh_prose(calib,r["config"]["seed"]);rep={"patch_sha256":sha,"unit":unit,"results":{}}
    for k,ops in sets.items():
        groups={"right":[cue_prompt(x,c) for x in ops for c in CUES.values()],"absent":[prompt(x) for x in ops],
                "known_wrong":[cue_prompt(x,c) for x in ops for c in (NULL_CUE,EXTRA_CUE)],
                "novel_wrong":[cue_prompt(x,c) for x in ops for c in NEW_CUES]}
        texts=[p for g in groups.values() for p in g]
        h0,l0=batches(net,texts,(b,),batch=4);l0=logsm(l0)
        for c,a in COND.items():
            with P(a):h1,l1=batches(net,texts,(b,),batch=4)
            l1=logsm(l1);D=h1[b]-h0[b];ratio=np.linalg.norm(D,axis=1)/unit
            coef=np.linalg.lstsq(B.T,D.T,rcond=None)[0].T;kl=(np.exp(l0)*(l0-l1)).sum(1);flip=l0.argmax(1)!=l1.argmax(1);i=0
            for g,q in groups.items():
                s=slice(i,i+len(q));i+=len(q)
                rep["results"].setdefault(k,{}).setdefault(c,{})[g]=z={"n":len(q),"write_mean":float(ratio[s].mean()),"write_max":float(ratio[s].max()),
                    "c_m_mean":float(coef[s,0].mean()),"c_d_absmean":float(abs(coef[s,1]).mean()),"kl_mean":float(kl[s].mean()),"kl_max":float(kl[s].max()),"top_flip":float(flip[s].mean()),
                    "per_prompt":[[float(x),float(y),bool(f)] for x,y,f in zip(ratio[s],kl[s],flip[s])]}
                print(f"{k:8}{c:14}{g:12} write mean {z['write_mean']:.3f} max {z['write_max']:.3f} | KL mean {z['kl_mean']:.3f} max {z['kl_max']:.2f} | top token changed {z['top_flip']:.0%}",flush=True)
    for c,a in COND.items():
        rep.setdefault("prose",{})[c]=z=prose_kl(net,P(a),prose,4);print("prose",c,{x:round(y,6) for x,y in z.items()},flush=True)
    R=read_json(Path(ref)/"report.json");S=R["results"]
    for k in ("plain","typed"):
        q=rep["results"][k]["saved"];print("receipt",k,"novel max",S[k+"_state"]["novel_wrong_cues"]["max"],q["novel_wrong"]["write_max"],
              "known max",S[k+"_state"]["fidelity"]["negative_norm_ratio_max"],max(q["known_wrong"]["write_max"],q["absent"]["write_max"]))
    print("receipt prose KL",R["fresh_prose"]["kl_per_token"],rep["prose"]["saved"]["kl_per_token"])
    out=Path("runs")/(time.strftime("%Y%m%d-%H%M%S")+"_md_leak");out.mkdir();serialize(out/"report.json",rep);net.close();print("Saved",out)
if __name__=="__main__":main(*sys.argv[1:])
