"""Constructed rotated city-selection positive control, not real model evidence."""
import re
import numpy as np
from toy import Toy
from duel_data import CUE

class DuelToy(Toy):
    def __init__(self,name,seed,rows):
        super().__init__(name,seed)
        self.city={r[0]:r[1:] for r in rows}
        self.vocab+=sorted({y for r in rows for y in r[1:]}-set(self.vocab))
        self.ids={w:i for i,w in enumerate(self.vocab)}
    def continuation_ids(self,prompt,answer):
        return ([0],[0,self.ids[answer]]) if answer in self.ids else None
    def run(self,texts,blocks=(),inject=None):
        if all(t.startswith("Object:") for t in texts):
            return super().run(texts,blocks,inject)
        states={b:[] for b in blocks}; logits=[]
        for i,t in enumerate(texts):
            x=np.zeros(self.h,np.float32)
            if t.startswith(CUE["capital"]):x[0]=1;x[1]=1
            if t.startswith(CUE["largest"]):x[0]=-1;x[1]=1
            if inject is not None:
                b,d=inject
                z=d if np.ndim(d)==1 else d[i]
                x+=z@self.rot.T
            for b in blocks:states[b].append(x@self.rot)
            country=re.findall(r"Input: ([^\n]+)",t)[-1]
            cap,big=self.city[country]
            l=np.full(len(self.vocab),-4.,np.float32)
            l[self.ids[cap]]=3*x[0]+x[1]
            l[self.ids[big]]=-3*x[0]+x[1]
            logits.append(l)
        return {b:np.asarray(v) for b,v in states.items()},np.asarray(logits)
    def continuations(self,prompts,answers,inject=None):
        from portable import lp
        _,logits=self.run(prompts,inject=inject)
        p=lp(logits)
        return [{"lp":float(p[i,self.ids[a]]),"token_count":1,"first_top":self.decode(logits[i].argmax()),
                 "first_top_id":int(logits[i].argmax()),"first_id":self.ids[a]} for i,a in enumerate(answers)]
