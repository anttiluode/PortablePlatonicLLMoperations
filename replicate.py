"""Run predeclared city-duel/contrast replicas sequentially, with resumable receipts."""
import argparse, hashlib, json, random, statistics, subprocess, sys, time
from functools import lru_cache
from pathlib import Path
from portable import serialize
from contrast_duel import file_hash
from calibration import calibration_samples
from duel_data import blocked
from tasks import clean_lines
from collections import defaultdict

DEFAULT_SEEDS=(0,1,2,3,4)
DONOR="Qwen/Qwen3-1.7B"
RECIPIENT="HuggingFaceTB/SmolLM2-1.7B"
ARTIFACTS=("report.json","source_library.npz","mapped_library.npz","map_early.npz","trials.json")

def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))

@lru_cache(maxsize=32)
def sample_hashes(path,seed,fit_anchors,held_anchors):
    lines=clean_lines(Path(path).read_text(encoding="utf-8",errors="ignore").splitlines(),blocked())
    random.Random(seed+99).shuffle(lines)
    fl,hl,_,_=calibration_samples(lines,20000,fit_anchors,held_anchors,0,64)
    return tuple(hashlib.sha256("\n".join(x).encode()).hexdigest() for x in (fl,hl))

def compatible(report,seed,a):
    c=report.get("config",{})
    expected={"seed":seed,"donor":a.donor,"recipient":a.recipient,"rank":a.rank,"ridge":.05,
              "fit_anchors":a.fit_anchors,"held_anchors":a.held_anchors,"max_lines":20000,
              "centered":False,"source_blocks":None,"recipient_blocks":None,"doses":[.5,1.,1.5],
              "batch":a.batch,"device":a.device,"dtype":a.dtype,
              "min_val":5,"joint_gate":.5,"arm_gate":.65,"map_gate":.1,"diagnostic":False}
    ok=report.get("synthetic")==a.toy and all(c.get(k)==v for k,v in expected.items())
    if not ok or a.toy:return ok
    expected_hashes=sample_hashes(a.calib_file,seed,a.fit_anchors,a.held_anchors)
    cal=report.get("calibration",{})
    return expected_hashes==(cal.get("fit_sha256"),cal.get("held_sha256"))

def contrast_ok(r,a):
    c=r.get("config",{})
    return (r.get("status")=="complete" and r.get("synthetic")==a.toy and
            c.get("mode")=="angular" and c.get("random_draws")==a.random_draws and
            c.get("null_draws")==512 and c.get("seed")==719 and not c.get("geometry_only") and
            not c.get("skip_rowspace") and c.get("batch") is None and c.get("dtype") is None and c.get("device") is None)

def get_run(a,seed):
    # Reuse the earliest compatible completed OR native-gate-failed attempt.
    # Do not silently search later attempts for a successful seed.
    candidates=[]
    for p in Path(a.out).glob(f"*_city_duel_s{seed}"):
        f=p/"report.json"
        if not f.exists():continue
        r=read(f)
        if compatible(r,seed,a):
            candidates.append(p)
    return min(candidates) if candidates else None

def run_command(args):
    print("RUN",subprocess.list2cmdline(args),flush=True)
    return subprocess.run(args,check=False).returncode

def one_seed(a,seed,entry,checkpoint):
    path=Path(entry["duel_path"]) if entry.get("duel_path") else get_run(a,seed)
    if path is None:
        cmd=[sys.executable,"duel.py","--out",a.out,"--seed",str(seed),"--donor",a.donor,"--recipient",a.recipient,
             "--rank",str(a.rank),"--fit-anchors",str(a.fit_anchors),"--held-anchors",str(a.held_anchors),
             "--batch",str(a.batch),"--device",a.device,"--dtype",a.dtype]
        if a.toy:cmd.append("--toy")
        else:cmd+=["--calib-file",a.calib_file]
        rc=run_command(cmd)
        path=get_run(a,seed)
        if path is None:return {**entry,"status":"duel_process_error","exit_code":rc}
        if rc:
            return {**entry,"status":"duel_process_error","duel_path":str(path),"exit_code":rc}
    entry.update(duel_path=str(path),status="duel_read");checkpoint()
    d=read(path/"report.json")
    if not compatible(d,seed,a):return {**entry,"status":"incompatible_duel"}
    if d["status"]!="complete":
        return {**entry,"status":d["status"],"gates":d.get("gates",[])}
    if not all((path/f).exists() for f in ARTIFACTS):
        return {**entry,"status":"missing_local_artifacts","missing":[f for f in ARTIFACTS if not (path/f).exists()]}
    # Earliest compatible *attempt* of contrast, including an explicit replay failure.
    candidates=[]
    for p in path.glob("contrast_angular_*"):
        f=p/"contrast_report.json"
        if f.exists():
            r=read(f);c=r.get("config",{})
            if (r.get("synthetic")==a.toy and c.get("random_draws")==a.random_draws and c.get("null_draws")==512 and
                c.get("seed")==719 and c.get("mode")=="angular" and not c.get("geometry_only") and
                not c.get("skip_rowspace") and c.get("batch") is None and c.get("device") is None and c.get("dtype") is None):
                candidates.append(p)
    contrast=Path(entry["contrast_path"]) if entry.get("contrast_path") else min(candidates) if candidates else None
    if contrast is None:
        cmd=[sys.executable,"contrast_duel.py",str(path),"--random-draws",str(a.random_draws)]
        rc=run_command(cmd)
        candidates=sorted(path.glob("contrast_angular_*"))
        if not candidates:return {**entry,"status":"contrast_process_error","exit_code":rc}
        contrast=candidates[-1]
        if rc:return {**entry,"status":"contrast_process_error","contrast_path":str(contrast),"exit_code":rc}
    entry.update(contrast_path=str(contrast));checkpoint()
    f=contrast/"contrast_report.json"
    if not f.exists():return {**entry,"status":"missing_contrast_report"}
    r=read(f)
    if not contrast_ok(r,a):return {**entry,"status":"incompatible_contrast" if r.get("status")=="complete" else r.get("status","incomplete")}
    for artifact in ("contrast_trials.json","native_library.npz"):
        if not (contrast/artifact).exists():return {**entry,"status":"missing_contrast_artifact","missing":artifact}
    t=r["results"]["test"];chosen=r["selected_beta_validation_only"];s=t["beta_"+chosen]
    delta=s["selectivity"]-t["beta_1"]["selectivity"]
    flags=r["diagnostic"]["flags"]
    clean=(not d["gates"] and not r["original_gates"] and
           all(x["pass"] for x in r["reproduction"].values()) and
           all(x["pass"] for x in r.get("per_trial_reproduction",{}).values()))
    # Require actual new result, not synthetic nor a missing flag.
    expected_flags={"positive_directional_alignment_above_null","validation_chose_sharpening",
        "heldout_selectivity_lift_ge_0_5","beats_all_angle_controls","joint_crossover_improved","equal_norm_selectivity_improved"}
    positive=clean and bool(expected_flags<=flags.keys() and all(flags[k] for k in expected_flags)) and not a.toy
    return {**entry,"status":"complete","clean":clean,"all_flags":positive,"contrast_report_sha256":file_hash(f),"duel_report_sha256":file_hash(path/"report.json"),"contrast_trials_sha256":file_hash(contrast/"contrast_trials.json"),"native_library_sha256":file_hash(contrast/"native_library.npz"),"diagnostic_flags":flags,"beta":chosen,
            "selectivity_before":t["beta_1"]["selectivity"],"selectivity_after":s["selectivity"],
            "selectivity_gain":delta,"joint_before":t["beta_1"]["both"],"joint_after":s["both"],
            "capital_margin":s["capital_margin"],"largest_margin":s["largest_margin"],
            "capital_lift":s["capital_lift"],"largest_lift":s["largest_lift"],
            "native_selectivity":t["native"]["selectivity"],"alignment_d":r["alignment"]["d"]["cosine"],
            "contrast_gain_ratio":r["geometry"]["standardized_gain_contrast_over_common"],
            "gates":d["gates"]}

def summarize(entries,seeds,toy):
    done=[e for e in entries if e.get("status")=="complete"]
    clean=[e for e in done if e.get("clean")]
    new=[e for e in clean if e["seed"]!=0];passed=[e for e in new if e["all_flags"]]
    # New seeds only: original seed 0 is an exploratory pilot, not replication.
    mean=statistics.mean(e["selectivity_gain"] for e in new) if new else None
    med=statistics.median(e["selectivity_gain"] for e in new) if new else None
    pilot=next((e for e in clean if e["seed"]==0 and e["all_flags"]),None)
    countries=defaultdict(list)
    for e in new:
        p=Path(e["contrast_path"])/"contrast_trials.json"
        if not p.exists():continue
        rows=read(p)["test"]
        orig={r["country"]:r for r in rows["beta_1"]}
        for r in rows["beta_"+e["beta"]]:
            a=orig[r["country"]]
            countries[r["country"]].append(r["capital_margin"]+r["largest_margin"]-a["capital_margin"]-a["largest_margin"])
    country_gain={k:float(statistics.mean(v)) for k,v in sorted(countries.items())}
    # These are descriptive aggregates, not a significance test: countries recur across seeds.
    gate_flags={"fixed_five_seed_protocol":set(seeds)==set(DEFAULT_SEEDS),
                "pilot_all_flags":pilot is not None,"at_least_three_new_clean":len(new)>=3,
                "at_least_two_new_all_flags":len(passed)>=2,
                "new_median_gain_at_least_half_nat":bool(med is not None and med>=.5),
                "new_country_macro_gain_positive":bool(country_gain and statistics.mean(country_gain.values())>0),
                "all_planned_attempts_recorded":len(entries)==len(seeds) and all(e.get("status") not in ("pending","running","duel_read") for e in entries),
                "real_not_synthetic":not toy}
    return {"planned":len(seeds),"completed":len(done),"clean_completed":len(clean),
            "new_clean":len(new),"new_all_flags":len(passed),
            "new_mean_gain":mean,"new_median_gain":med,"distinct_new_countries":len(country_gain),
            "new_country_macro_gain":statistics.mean(country_gain.values()) if country_gain else None,
            "new_country_mean_gains":country_gain,
            "gate_flags":gate_flags,"can_attempt_compiler":all(gate_flags.values()),
            "note":"Exploratory replication using overlapping countries; gate authorizes a compiler experiment, not a confirmed discovery."}

def main(a):
    path=Path(a.manifest) if a.manifest else Path(a.out)/f"replication_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    config={k:v for k,v in vars(a).items() if k not in ("manifest",)}
    if path.exists():
        r=read(path)
        # Compare normalized JSON (argparse tuple/list differences are harmless).
        if r["config"]!=json.loads(json.dumps(config)):raise ValueError("resume requires the exact original configuration")
    else:r={"config":config,"entries":[{"seed":s,"status":"pending"} for s in a.seeds]}
    def save():
        r["summary"]=summarize(r["entries"],a.seeds,a.toy)
        serialize(path,r)
    for e in r["entries"]:
        if e["status"] in ("running","duel_read"):e["status"]="interrupted"
    save()
    for i,e in enumerate(r["entries"]):
        if e["status"]!="pending":continue
        e["status"]="running";save()
        try:r["entries"][i]=one_seed(a,e["seed"],e,save)
        except Exception as exc:r["entries"][i]={**e,"status":"error","error":str(exc)}
        save()
    print(json.dumps(r["summary"],indent=2),flush=True)
    print("Manifest",path,flush=True)
    return path

def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calib-file");p.add_argument("--out",default="runs");p.add_argument("--manifest")
    p.add_argument("--seeds",type=int,nargs="+",default=list(DEFAULT_SEEDS))
    p.add_argument("--donor",default=DONOR);p.add_argument("--recipient",default=RECIPIENT)
    p.add_argument("--rank",type=int,default=256);p.add_argument("--fit-anchors",type=int,default=16384)
    p.add_argument("--held-anchors",type=int,default=4096);p.add_argument("--batch",type=int,default=4)
    p.add_argument("--device",default="auto");p.add_argument("--dtype",default="auto",choices=["auto","float32","float16","bfloat16"])
    p.add_argument("--random-draws",type=int,default=3);p.add_argument("--toy",action="store_true")
    a=p.parse_args(argv)
    if not a.toy and not a.calib_file:p.error("--calib-file required")
    if len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or min(a.rank,a.fit_anchors,a.held_anchors,a.batch,a.random_draws)<1:p.error("unique nonnegative seeds and positive dimensions required")
    return a
if __name__=="__main__":main(parse())
