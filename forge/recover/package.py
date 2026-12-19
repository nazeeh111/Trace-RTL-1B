"""Portable named-tensor policy release and actual CPU int8 linear inference."""
from pathlib import Path
import json,os,hashlib,argparse,copy
import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file
from network import Builder

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def store(path,tensors,info):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.partial')
    # A single metadata record avoids dependence on hash-map key iteration.
    save_file({k:v.detach().cpu().contiguous() for k,v in tensors.items()},tmp,
              metadata={'trace':json.dumps(info,sort_keys=True,separators=(',',':'))})
    tmp.replace(path)
    return sha(path)
def read(path):
    with safe_open(str(path),framework='pt',device='cpu') as f:
        head=json.loads(f.metadata()['trace'])
        tensors={k:f.get_tensor(k) for k in f.keys()}
    return head,tensors

def quantized(weight):
    scale=weight.abs().amax(1).clamp_min(1e-9)/127
    value=torch.round(weight/scale[:,None]).clamp(-127,127).to(torch.int8)
    return value.contiguous(),scale
def dynamic(q,scale,bias):
    if q.dtype!=torch.int8 or torch.any(scale<=0) or not torch.isfinite(scale).all():raise ValueError('int8 parameters')
    # Storing signed bytes explicitly avoids serializing version-specific packed modules.
    w=torch.quantize_per_channel(q.float()*scale[:,None],scale,torch.zeros_like(scale,dtype=torch.long),0,torch.qint8)
    if not torch.equal(q,w.int_repr()):raise ValueError('int8 conversion')
    m=torch.ao.nn.quantized.dynamic.Linear(q.shape[1],q.shape[0],bias_=bias is not None)
    m.set_weight_bias(w,bias)
    return m
def replace(net,name,layer):
    prefix,_,field=name.rpartition('.')
    parent=net.get_submodule(prefix) if prefix else net
    setattr(parent,field,layer)
def quantize_model(model):
    result=copy.deepcopy(model)
    for name,op in list(result.named_modules()):
        if isinstance(op,nn.Linear):
            q,s=quantized(op.weight.detach())
            replace(result,name,dynamic(q,s,op.bias.detach() if op.bias is not None else None))
    return result.eval()

def export(initial,path,q8=False):
    raw=torch.load(initial,weights_only=True,map_location='cpu')
    cfg=raw['config']
    net=Builder(**cfg);net.load_state_dict(raw['weights'])
    out={k:v for k,v in net.state_dict().items()}
    if q8:
        for name,op in net.named_modules():
            if not isinstance(op,nn.Linear):continue
            w=out.pop(name+'.weight')
            out[name+'.int8'],out[name+'.qscale']=quantized(w)
    info=dict(kind='inverse-v1',config=cfg,precision='int8' if q8 else 'float32',step=raw['step'],
              train=raw.get('control'),params=sum(p.numel() for p in net.parameters()))
    return store(path,out,info)

def restore(path):
    info,weights=read(path)
    if info['kind']!='inverse-v1':raise ValueError('unexpected architecture')
    cfg=info['config']
    if not 4<=cfg['h']<=512 or not 0<=cfg['depth']<=12 or cfg['features'] not in (8,16,40):raise ValueError('unsupported policy')
    net=Builder(**cfg)
    if info['precision']=='int8':
        dense={}
        for name,op in list(net.named_modules()):
            if not isinstance(op,nn.Linear):continue
            q=weights.pop(name+'.int8');scale=weights.pop(name+'.qscale')
            weights[name+'.weight']=q.float()*scale[:,None]
            dense[name]=dynamic(q,scale,weights.get(name+'.bias'))
        net.load_state_dict(weights)
        for name,op in dense.items():replace(net,name,op)
    elif info['precision']=='float32':net.load_state_dict(weights)
    else:raise ValueError('precision')
    return net.eval()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('target',type=Path)
    p.add_argument('--int8',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(1)
    print(a.target.name,export(a.source,a.target,a.int8))
    model=restore(a.target)
    test=torch.rand(8,9,9,model.input.in_features)
    if not torch.isfinite(model(test)).all():raise ValueError('nonfinite policy')
