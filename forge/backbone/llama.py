"""Minimal grouped-query decoder for the exact pinned public TinyLlama checkpoint."""
from pathlib import Path
import hashlib,math,torch,time,argparse,resource
import torch.nn.functional as F
from safetensors import safe_open

MODEL='TinyLlama/TinyLlama-1.1B-Chat-v1.0'
REV='fe8a4ea1ffedaf415f4da2f062534de366a451e6'
SHA='6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933'

def check(path):
    with (path/'model.safetensors').open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:raise ValueError('unpinned model')
def norm(x,w):
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)*w

def rot(x,angle):
    a,b=x.chunk(2,-1)
    cos,sin=angle.cos(),angle.sin()
    return torch.cat([a*cos-b*sin,b*cos+a*sin],-1)

def block(x,w,angle,adapt=None):
    def proj(name,z):
        val=F.linear(z,w[name]) if isinstance(w[name],torch.Tensor) else w[name](z)
        if adapt is not None:val=val+adapt(name,z)
        return val
    b,l,h=x.shape
    u=norm(x,w['input_layernorm'])
    def head(name):
        return proj('self_attn.'+name+'_proj',u).view(b,l,-1,64).transpose(1,2)
    q,k,v=rot(head('q'),angle),rot(head('k'),angle),head('v')
    o=F.scaled_dot_product_attention(q,k.repeat_interleave(8,1),v.repeat_interleave(8,1),is_causal=True)
    x=x+proj('self_attn.o_proj',o.transpose(1,2).reshape(b,l,h))
    z=norm(x,w['post_attention_layernorm'])
    return x+proj('mlp.down_proj',F.silu(proj('mlp.gate_proj',z))*proj('mlp.up_proj',z))

def angles(length,device='cpu'):
    return torch.outer(torch.arange(length,dtype=torch.float32,device=device),10000.**(-torch.arange(32,device=device)/32))

def convert(m,q):
    if m.ndim==1 or not q:return m.float()
    op=torch.ao.nn.quantized.dynamic.Linear(m.size(1),m.size(0),bias_=False)
    scale=m.float().abs().amax(1).clamp_min(1e-9)/127
    w=torch.quantize_per_channel(m.float(),scale,torch.zeros_like(scale,dtype=torch.int64),0,torch.qint8)
    op.set_weight_bias(w,None)
    return op

def layer(f,index,q=False):
    key=f'model.layers.{index}.'
    return {k[len(key):-7]:convert(f.get_tensor(k),q) for k in f.keys() if k.startswith(key)}

class Backbone:
    def __init__(self,folder,q=False,layers=22):
        check(folder)
        with safe_open(folder/'model.safetensors',framework='pt',device='cpu') as f:
            self.embedding=f.get_tensor('model.embed_tokens.weight')
            self.head=f.get_tensor('lm_head.weight')
            self.end=f.get_tensor('model.norm.weight').float()
            self.layers=[layer(f,i,q) for i in range(layers)]
    def __call__(self,ids,stop=None):
        a=angles(ids.size(1),ids.device)
        x=F.embedding(ids,self.embedding).float()
        for m in self.layers[:stop]:x=block(x,m,a)
        return x
    def last(self,x,ids=None):
        w=self.head if ids is None else self.head[ids]
        return F.linear(norm(x,self.end),w.float())
if __name__=='__main__':
    from tokenizers import Tokenizer
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--q8',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    t=time.monotonic();cpu=time.process_time()
    tok=Tokenizer.from_file(str(args.folder/'tokenizer.json'))
    ids=tok.encode('module a(input wire a,b, output wire y); assign y = a &').ids
    model=Backbone(args.folder,args.q8)
    print('load_s',round(time.monotonic()-t,3),'rss_kib',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    for n in (2,16,32):
        x=torch.tensor([ids]*n)
        start=time.monotonic();proc=time.process_time()
        with torch.no_grad():
            h=model(x);z=model.last(h[0,-1])
        print('batch',n,'shape',h.shape,'wall_s',round(time.monotonic()-start,3),'cpu_s',round(time.process_time()-proc,3),'tok/s',round(x.numel()/(time.monotonic()-start),2),
              'top tokens',[tok.decode([i]) for i in z.topk(4).indices.tolist()],flush=True)
