"""Paired selection tasks plus the six original compiler relations."""
import re
import random
from relations import R, CUES

OPS=("first","last")
# Distinct vocabulary by split, not merely distinct permutations.
POOLS={
    "fit": "red blue green black white orange purple yellow gray pink brown gold silver",
    "val": "cat dog horse bird fish mouse sheep rabbit duck lion tiger goat",
    "collision": "tea milk coffee juice water bread rice soup cake cheese butter honey",
    "test": "chair table shelf lamp desk door wall bed clock phone book pencil",
}
NOUNS="anchor compass canoe pebble orchid tunnel meadow lantern saddle chimney glacier mosaic".split()

def prompt(x):
    return f"Input: {x}\nResult:"

def few(x,demos):
    return "".join(prompt(a)+" "+b+"\n\n" for a,b in demos)+prompt(x)

def selection(seed,n):
    rng=random.Random(seed)
    pools={k:v.split() for k,v in POOLS.items()}
    def lists(split,count):
        p=pools[split]; used=set(); out=[]
        while len(out)<count:
            row=tuple(rng.sample(p,3))
            if row in used: continue
            used.update((row,row[::-1]));out.extend((row,row[::-1]))
        return out[:count]
    fit=lists("fit",24); val=lists("val",12); test=lists("test",n)
    res={}
    for op,k in [("first",0),("last",2)]:
        def make(rows): return [(", ".join(row),row[k],split) for row in rows for split in ["selection"]]
        res[op]={"demos":make(fit[:8]),"fit":make(fit[8:]),"val":make(val),"test":make(test)}
    c=pools["collision"]
    collision=[(", ".join((a,b,a)),a,"collision") for a,b in zip(c,c[1:]+c[:1])]
    return res,collision

def skills(seed,requested):
    res={}
    for op in requested:
        rows=R[op]
        fams=sorted({x[2] for x in rows})
        random.Random(seed).shuffle(fams)
        train=set(fams[2:])
        fit=[x for x in rows if x[2] in train]
        val=[x for x in rows if x[2]==fams[1]]
        test=[x for x in rows if x[2]==fams[0]]
        # Exclude duplicate input words across family boundaries, if present.
        seen={x[0].lower() for x in fit}
        val=[x for x in val if x[0].lower() not in seen]
        seen.update(x[0].lower() for x in val)
        test=[x for x in test if x[0].lower() not in seen]
        res[op]={"demos":fit,"fit":fit,"val":val,"test":test}
    return res,[]

def barred_words(tasks,collision):
    words=set("input result object first last opposite capital female past young kind".split()) | set(CUES.values()) | set(NOUNS)
    for spec in tasks.values():
        for rows in spec.values():
            for a,b,_ in rows: words.update(re.findall(r"\w+",a.lower()+" "+b.lower()))
    for a,b,_ in collision: words.update(re.findall(r"\w+",a.lower()+" "+b.lower()))
    return words

def clean_lines(lines,barred):
    return list(dict.fromkeys(" ".join(s.split()) for s in lines
                    if len(s.split())>=4 and not (set(re.findall(r"\w+",s.lower())) & barred)))
