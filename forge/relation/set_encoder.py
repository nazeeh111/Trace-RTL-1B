"""A pretrained circuit encoder with one token per free input to a cut.

Reuse the exact attention and feed-forward matrices of a pretrained
decoder. Remove positional rotations and the causal mask so that an
unordered set of inputs transforms equivariantly. No text is generated.
"""
from deep import Backbone,REV,SHA,norm,IDS,ROOT
from specification import axes
from package import sha
import hashlib
from pathlib import Path
import torch
from torch.nn import functional as F

def signature():
    return hashlib.sha256(b''.join(p.read_bytes() for p in [Path(__file__),
             ROOT/'backbone/llama.py',ROOT/'backbone/circuit.py'])+SHA.encode()).hexdigest()

def histogram(p):
    """At each input polarity, count the 15 nonempty legal output subsets."""
    m=p.mask
    parts=[]
    for code in range(1,16):
        rows=m
        for j,a in enumerate(p.allowed):rows&=a if code&(1<<j) else ~a
        parts.append(rows)
    if sum(x.bit_count() for x in parts)!=m.bit_count():raise ValueError('truth table')
    result=[]
    for x in p.inputs:
        counts=[(z&x).bit_count() for z in parts]
        other=[z.bit_count()-n for z,n in zip(parts,counts,strict=True)]
        total=m.bit_count()
        hist=[(float(q)/total)**.5 for q in counts+other]
        # A polarity-independent concentration signal and a signed bias.
        c=sum(abs(a-b) for a,b in zip(counts,other,strict=True))
        hist+=[c/total,2.*x.bit_count()/total-1.,.125]
        result.append(hist)
    return result

def embedding(backbone):
    raw=backbone.embedding[IDS].float()
    # The two polarities use disjoint coordinate codes. The same codes
    # are used for the pre-block control and the 22-layer encoder.
    rows=torch.cat((raw[1:16],raw[1:16].roll(1024,1),raw[16:19]))
    return F.normalize(rows,dim=1)*raw.norm(dim=1).mean()

def attend(x,w):
    b,n,h=x.shape
    def proj(name,z):
        weight=w[name]
        return F.linear(z,weight) if isinstance(weight,torch.Tensor) else weight(z)
    z=norm(x,w['input_layernorm'])
    def head(kind):
        return proj('self_attn.'+kind+'_proj',z).reshape(b,n,-1,64).transpose(1,2)
    q,k,v=[head(s) for s in ('q','k','v')]
    repeat=q.size(1)//k.size(1)
    a=F.scaled_dot_product_attention(q,k.repeat_interleave(repeat,1),v.repeat_interleave(repeat,1))
    x=x+proj('self_attn.o_proj',a.transpose(1,2).reshape(b,n,h))
    z=norm(x,w['post_attention_layernorm'])
    return x+proj('mlp.down_proj',F.silu(proj('mlp.gate_proj',z))*proj('mlp.up_proj',z))

@torch.inference_mode()
def contextualize(problems,backbone):
    if len(backbone.layers)!=22 or not problems:raise ValueError('expected the pinned 22-layer transformer')
    coeff=torch.tensor([histogram(p) for p in problems],dtype=torch.float32)
    x=F.normalize(coeff,dim=-1)@embedding(backbone)
    control=F.layer_norm(x,(2048,))
    for layer in backbone.layers:x=attend(x,layer)
    final=F.layer_norm(norm(x,backbone.end),(2048,))
    if not torch.isfinite(final).all():raise ArithmeticError('invalid set representation')
    return torch.stack((control,final),2)

def tag(p):
    return hashlib.sha256(str((p.mask,p.inputs,p.allowed)).encode()).hexdigest()
