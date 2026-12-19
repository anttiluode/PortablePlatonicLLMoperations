"""Constructed, deterministic CPU integration fixture. NOT a neural model."""
import hashlib,re
import numpy as np
from tasks import POOLS,NOUNS

class Toy:
    def __init__(self,name,seed):
        self.name=name;self.revision="constructed-toy";self.n=8;self.h=16
        words=sorted(set(" ".join(POOLS.values()).split())|set(NOUNS))
        self.vocab=["<other>"]+words;self.ids={w:i for i,w in enumerate(self.vocab)}
        k=int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],"little")
        self.rot=np.linalg.qr(np.random.default_rng(k).normal(size=(self.h,self.h)))[0].astype(np.float32)
        self.nounvec={w:self._vector(w) for w in NOUNS}
    @staticmethod
    def _vector(s):
        k=int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],"little")
        return np.random.default_rng(k).normal(size=16).astype(np.float32)
    def token(self,prompt,answer):return self.ids.get(answer)
    def decode(self,i):return self.vocab[int(i)]
    def anchors(self,lines,blocks,batch):
        x=np.stack([self._vector(s+":"+str(i)) for s in lines for i in range(len(s.split()))])
        return {b:x@self.rot for b in blocks}
    def run(self,texts,blocks=(),inject=None):
        states={b:[] for b in blocks}; logits=[]
        for i,t in enumerate(texts):
            x=np.zeros(self.h,np.float32)
            demos=re.findall(r"Input: ([^\n]+)\nResult: ([^\n]+)",t)
            if demos:
                inp,ans=demos[0];words=inp.split(", ")
                x[0]=1 if ans==words[0] else -1;x[1]=1
            if t.startswith("Object: "):
                x=self.nounvec[t.removeprefix("Object: ")].copy()
            if inject is not None:
                b,d=inject
                z=d if np.ndim(d)==1 else d[i]
                x+=z@self.rot.T
            for b in blocks:states[b].append(x@self.rot)
            l=np.full(len(self.vocab),-3.,np.float32)
            if t.startswith("Object:"):
                for w,z in self.nounvec.items():l[self.ids[w]]=np.dot(x,z)/np.linalg.norm(z)
            else:
                inp=re.findall(r"Input: ([^\n]+)",t)[-1].split(", ")
                a,c=self.ids[inp[0]],self.ids[inp[-1]]
                l[a]=0.;l[c]=0.
                if a==c:l[a]+=3*x[1]
                else:
                    l[a]+=3*x[0]+x[1]
                    l[c]+=-3*x[0]+x[1]
            logits.append(l)
        return {b:np.asarray(v) for b,v in states.items()},np.asarray(logits)
    def gradient(self,text,block,token):
        x=np.zeros(self.h,np.float32);x[1]=1
        return x@self.rot
    def close(self):pass
