"""One resident HF decoder at a time; hooks edit only the final real token."""
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class HF:
    def __init__(self, name, device="auto", dtype="auto"):
        self.name = name
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if dtype == "auto":
            dtype = "bfloat16" if self.device.startswith("cuda") and torch.cuda.is_bf16_supported() else ("float16" if self.device.startswith("cuda") else "float32")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=getattr(torch,dtype), attn_implementation="sdpa").to(self.device).eval()
        self.model.requires_grad_(False)
        self.base = self.model.model
        self.layers = self.base.layers
        self.n, self.h = len(self.layers), self.model.config.hidden_size
        self.revision = getattr(self.model.config, "_commit_hash", None)
        self.dtype = dtype
        if not self.tokenizer.is_fast:
            raise ValueError("a fast tokenizer is required for aligned word offsets")
        # Check that the selected-state shortcut matches the public LM forward.
        probe="The river flows."
        with torch.inference_mode():
            ids,mask,rows,last=self.inputs([probe])
            full=self.model(input_ids=ids,attention_mask=mask,use_cache=False).logits[rows,last].float().cpu().numpy()
            _,fast=self.run([probe])
            if not np.allclose(full,fast,atol=.5,rtol=.02):
                raise RuntimeError("Selected-state LM head does not match model forward")

    def enc(self, s):
        return self.tokenizer.encode(s, add_special_tokens=False)

    def decode(self, i):
        return self.tokenizer.decode([int(i)])

    def token(self, prompt, answer):
        # Encode actual prompt+answer, not an isolated guessed first token.
        p, q = self.enc(prompt), self.enc(prompt+" "+answer)
        if q[:len(p)] != p or len(q) != len(p)+1:
            return None
        return q[-1] if self.decode(q[-1]).strip() == answer else None

    def continuation_ids(self, prompt, answer):
        """Exact suffix tokenization at the actual prompt boundary."""
        p, q = self.enc(prompt), self.enc(prompt+" "+answer)
        if not p or q[:len(p)] != p or len(q)<=len(p):
            return None
        if self.tokenizer.decode(q[len(p):]).strip()!=answer:
            return None
        return p, q

    @torch.inference_mode()
    def continuations(self, prompts, answers, inject=None):
        """Teacher-forced complete answer prefix log-probs. Inject ONLY at the
        original prompt's final token, even when scoring a multi-token answer.
        No answer token is visible before its prediction."""
        if len(prompts)!=len(answers) or not prompts:
            raise ValueError("nonempty paired prompts and answers needed")
        pairs=[self.continuation_ids(p,a) for p,a in zip(prompts,answers)]
        if any(pair is None for pair in pairs):
            raise ValueError("answer tokenization crosses prompt boundary")
        ids,mask,rows,_=self.inputs([p+" "+a for p,a in zip(prompts,answers)])
        anchor=torch.tensor([len(p)-1 for p,q in pairs],device=self.device)
        rr=[];cc=[];targets=[];lengths=[]
        for i,(p,q) in enumerate(pairs):
            k=len(q)-len(p)
            lengths.append(k);rr.extend([i]*k)
            cc.extend(range(len(p)-1,len(q)-1));targets.extend(q[len(p):])
        rr=torch.tensor(rr,device=self.device)
        cc=torch.tensor(cc,device=self.device)
        targets=torch.tensor(targets,device=self.device)
        h=None
        try:
            if inject is not None:
                b,d=inject
                v=torch.as_tensor(d,dtype=torch.float32,device=self.device)
                h=self.point(b).register_forward_pre_hook(self.injection(v,rows,anchor),with_kwargs=True)
            out=self.base(input_ids=ids,attention_mask=mask,use_cache=False)
            logits=self.model.lm_head(out.last_hidden_state[rr,cc]).float()
            logp=logits.log_softmax(-1).gather(1,targets[:,None]).squeeze(1).cpu().numpy()
            pred=logits.argmax(-1).cpu().numpy()
            vals=[];offset=0
            for k in lengths:
                vals.append({"lp":float(logp[offset:offset+k].sum()),
                             "token_count":k,"token_lps":logp[offset:offset+k].tolist(),
                             "token_ids":targets[offset:offset+k].tolist(),"first_top":self.decode(pred[offset]),
                             "first_top_id":int(pred[offset]),"first_id":int(targets[offset].item())})
                offset+=k
            return vals
        finally:
            if h is not None:h.remove()

    def validate_continuations(self):
        # The first token of an autoregressive answer cannot depend on the
        # teacher-forced suffix. Check both bare and pinned edit paths against
        # the ordinary next-token forward, on unrelated text.
        p="A short phrase:"
        answer=" blue whale".strip()
        pair=self.continuation_ids(p,answer)
        if pair is None:
            raise RuntimeError("continuation sanity check could not tokenize")
        index=pair[1][len(pair[0])]
        edit=(max(0,self.n//2),np.linspace(-.1,.1,self.h,dtype=np.float32))
        for arm in (None,edit):
            _,logits=self.run([p],inject=arm)
            l=logits[0];z=l-l.max()
            direct=float(z[index]-np.log(np.exp(z).sum()))
            seq=self.continuations([p],[answer],arm)[0]
            if abs(direct-seq["token_lps"][0])>.5:
                raise RuntimeError("Teacher-forced first-token score disagrees with prefix-only inference")

    def inputs(self, texts):
        rows = [self.enc(s) for s in texts]
        pad = self.tokenizer.pad_token_id
        if pad is None: pad = self.tokenizer.eos_token_id or 0
        ids = torch.full((len(rows),max(map(len,rows))),pad,dtype=torch.long,device=self.device)
        mask = torch.zeros_like(ids)
        for i,r in enumerate(rows):
            ids[i,:len(r)] = torch.tensor(r,device=self.device)
            mask[i,:len(r)] = 1
        return ids,mask,torch.arange(len(rows),device=self.device),torch.tensor([len(r)-1 for r in rows],device=self.device)

    def point(self,b):
        return self.layers[b+1] if b+1 < self.n else self.base.norm

    def injection(self,delta,rows,last):
        def hook(module,args,kwargs):
            positional = bool(args)
            x = args[0] if positional else kwargs["hidden_states"]
            z = x.clone()
            z[rows,last] = (x[rows,last].float()+delta.float()).to(x.dtype)
            if positional: return (z,)+args[1:],kwargs
            return args,dict(kwargs,hidden_states=z)
        return hook

    @torch.inference_mode()
    def run(self,texts,blocks=(),inject=None):
        ids,mask,rows,last=self.inputs(texts)
        states,handles={},[]
        def capture(b):
            def hook(module,args,out):
                x=out[0] if isinstance(out,tuple) else out
                states[b]=x[rows,last].float().cpu().numpy()
            return hook
        try:
            for b in sorted(set(blocks)):
                handles.append(self.layers[b].register_forward_hook(capture(b)))
            if inject is not None:
                b,d=inject
                v=torch.as_tensor(d,dtype=torch.float32,device=self.device)
                handles.append(self.point(b).register_forward_pre_hook(self.injection(v,rows,last),with_kwargs=True))
            # Only the last real positions need vocabulary logits. Base model does
            # the full causal computation; head applied to selected normalized states.
            out=self.base(input_ids=ids,attention_mask=mask,use_cache=False)
            logits=self.model.lm_head(out.last_hidden_state[rows,last]).float().cpu().numpy()
            return states,logits
        finally:
            for h in handles: h.remove()

    @torch.inference_mode()
    def anchors(self,lines,blocks,batch):
        # Same whitespace-word positions, tokenizer-specific final subtokens.
        n=sum(len(s.split()) for s in lines)
        result={b:np.empty((n,self.h),np.float32) for b in sorted(set(blocks))}
        cursor=0
        for start in range(0,len(lines),batch):
            texts=lines[start:start+batch]
            ids,mask,_,_=self.inputs(texts)
            rr,cc=[],[]
            for i,s in enumerate(texts):
                # Fast tokenizer offsets identify the token covering a word's end.
                offsets=self.tokenizer(s,add_special_tokens=False,return_offsets_mapping=True)["offset_mapping"]
                import re
                for m in re.finditer(r"\S+",s):
                    hits=[j for j,(a,b) in enumerate(offsets) if a<m.end() and b>=m.end()]
                    if not hits: raise ValueError(f"No token covering anchor {m.group()!r}")
                    rr.append(i);cc.append(hits[-1])
            rows=torch.tensor(rr,device=self.device); cols=torch.tensor(cc,device=self.device)
            end=cursor+len(rr)
            handles=[]
            def cap(b):
                def hook(module,args,out):
                    x=out[0] if isinstance(out,tuple) else out
                    result[b][cursor:end]=x[rows,cols].float().cpu().numpy()
                return hook
            try:
                for b in result: handles.append(self.layers[b].register_forward_hook(cap(b)))
                self.base(input_ids=ids,attention_mask=mask,use_cache=False)
            finally:
                for h in handles: h.remove()
            cursor=end
        if cursor!=n: raise RuntimeError("word-anchor count mismatch")
        return result

    def gradient(self,text,block,token):
        # True context-specific log-prob gradient at the same injection socket.
        ids,mask,rows,last=self.inputs([text])
        with torch.enable_grad():
            delta=torch.zeros(self.h,device=self.device,dtype=torch.float32,requires_grad=True)
            h=self.point(block).register_forward_pre_hook(self.injection(delta,rows,last),with_kwargs=True)
            try:
                out=self.base(input_ids=ids,attention_mask=mask,use_cache=False)
                logits=self.model.lm_head(out.last_hidden_state[rows,last]).float()
                lp=logits.log_softmax(-1)[0,int(token)]
                g,=torch.autograd.grad(lp,delta)
                return g.detach().cpu().numpy()
            finally:
                h.remove()

    def close(self):
        del self.model,self.base,self.layers
        if torch.cuda.is_available(): torch.cuda.empty_cache()
