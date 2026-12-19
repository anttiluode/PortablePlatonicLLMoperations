"""Apply one exported mapped instruction to new input, with no demonstrations."""
import argparse,json
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("library");p.add_argument("operation");p.add_argument("input")
    p.add_argument("--device",default="auto");p.add_argument("--dtype",default="auto")
    a=p.parse_args()
    with np.load(a.library,allow_pickle=False) as lib:
        meta=json.loads(str(lib["meta"]))
        if meta.get("synthetic") or meta.get("revision")=="constructed-toy":
            p.error("synthetic library is not a real LLM instruction library")
        if a.operation not in lib.files or a.operation=="meta":
            p.error("choose an operation: "+", ".join(k for k in lib.files if k!="meta"))
        pulse=lib[a.operation]
    from model import HF
    net=HF(meta["model"],a.device,a.dtype)
    if meta.get("revision") and meta["revision"]!=net.revision:
        raise SystemExit("Model revision differs; do not inject this library into different weights.")
    if pulse.shape!=(net.h,):raise SystemExit("library hidden width mismatch")
    text=meta["prompt"].format(input=a.input)
    if meta.get("source_only"):pulse=pulse*meta["dose"]
    _,logits=net.run([text],inject=(meta["block"],pulse))
    from portable import lp
    p=lp(logits)[0]
    print("Next-token candidates (not a complete generated response):")
    for i in np.argsort(p)[-10:][::-1]:print(f"{net.decode(i)!r}: {np.exp(p[i]):.5f}")
    net.close()

if __name__=="__main__":main()
