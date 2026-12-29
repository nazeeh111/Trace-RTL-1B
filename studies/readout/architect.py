"""Emit a readout DAG and its next backwards instruction together.

Max and average pooling cover rare and frequent instructions separately.
Each arithmetic obligation is represented in full and through three
unary projections. Scrubbing the joint constraints preserves the latter.
A command decoder scores a new arithmetic expression in the context
of the proposed readout. Its vocabulary includes the stop operation.
"""
from tensors import (Path,sha,raw,Counter,np,require,PATHS,Design,blank,cpu,
                   code as descriptors)
from reverse import GATES
from package import store,read,quantized,replace
import torch
from torch import nn
import torch.nn.functional as F


def code():return sha(Path(__file__).read_bytes()+descriptors().encode())


def mlp(a,b,c):return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))


def vocabulary():
    tokens=torch.zeros(len(PATHS),37)
    tokens[0,0]=1
    for i,g in enumerate(GATES,1):
        tokens[i,1+g.out]=1
        tokens[i,4+('xor','land','lor','mux').index(g.op)]=1
        for j,u in enumerate(g.args):
            tokens[i,8+j*6+u]=1
            tokens[i,26+j]=g.neg>>j&1
            tokens[i,29+u]=1
        tokens[i,35]=g.cost/7.
        tokens[i,36]=g.alternatives-1
    return tokens


class MachinePolicy(nn.Module):
    def __init__(self,width=64,mode='joint',hidden=32):
        super().__init__()
        require(16<=width<=256 and 12<=hidden<=96 and mode in ('joint','separate','shape','constant'),
                  'network dimensions')
        self.cfg=dict(width=width,mode=mode,hidden=hidden)
        self.mode=mode
        self.surface=nn.Sequential(nn.Linear(258,width),nn.LayerNorm(width),nn.SiLU())
        self.inst=nn.Sequential(nn.Linear(267,hidden),nn.SiLU())
        self.query=nn.Linear(width,hidden)
        self.update=mlp(hidden*3,hidden,hidden)
        self.combine=nn.Sequential(nn.Linear(width+2*hidden,width),nn.LayerNorm(width),
                 nn.SiLU(),nn.Linear(width,width))
        self.refine=nn.Sequential(nn.LayerNorm(width),mlp(width,2*width,width))
        self.read=mlp(width,width,3)
        # Low-rank conditional action features. A command can be
        # interpreted on a new logic, without a per-readout embedding.
        self.cmd=mlp(37,width,5*hidden)
        self.project=nn.Linear(width,5*hidden)
        self.both=nn.Linear(width,5)
        self.register_buffer('ops',vocabulary())

    def forward(self,node,rel,valid,programs=None):
        mode=self.mode
        if mode=='separate':
            rel=torch.cat((rel[...,:69],torch.zeros_like(rel[...,69:])),dim=-1)
        elif mode in ('shape','constant'):
            rel=torch.zeros_like(rel)
            if mode=='constant':node=torch.zeros_like(node)
            else:node=torch.cat((node[:,:142],torch.zeros_like(node[:,142:])),1)
        x=self.surface(node)
        y=self.inst(rel)
        q=self.query(x)[:,None].expand_as(y)
        y=y+self.update(torch.cat([q,y,y*q],dim=2))
        mid=(y*valid[...,None]).sum(1)/valid.sum(1,keepdim=True)
        peak=y.masked_fill(~valid[...,None],-1.e4).amax(1)
        x=x+self.combine(torch.cat([x,mid,peak],1))
        x=x+self.refine(x)
        root=self.read(x)
        z=x if programs is None else x[programs]
        h=self.cfg['hidden']
        a=self.cmd(self.ops).reshape(len(self.ops),5,h).transpose(0,1)
        b=self.project(z).reshape(len(z),5,h).transpose(0,1)
        pred=torch.bmm(b,a.transpose(1,2)).transpose(0,1)/(h**.5)
        pred=pred+self.both(z)[...,None]
        return root,pred


def batch(designs,indices):
    width=max(len(q.role[0]) for q in designs)
    size=sum(map(len,indices))
    rel=np.zeros((size,width,267),np.float32)
    node=np.empty((size,258),np.float32)
    valid=np.zeros((size,width),bool)
    offset=0
    for d,ids in zip(designs,indices,strict=True):
        x,y=d.describe(ids)
        m=y.shape[1]
        section=slice(offset,offset+len(ids))
        node[section]=x
        rel[section,:m,:]=y
        valid[section,:m]=True
        offset+=len(ids)
    return tuple(torch.from_numpy(v) for v in (node,rel,valid))


def predict(root,y,settings):
    # All scores below are minimized. Relative units are six cell-cost
    # ticks. The empty instruction is always legal, with zero delta.
    fee,discount,prior=root.unbind(1)
    ok,delta,logit,area,slack=y.unbind(1)
    failure=settings.failure*F.softplus(-ok)
    change=delta+failure-.13*logit
    change=change-change[:,:1]
    effect=area+.8*F.relu(.06-slack)
    value=fee[:,None]-.20*prior[:,None]
    return value+settings.future*(.27*discount[:,None]+.73*change)+settings.hardware*effect


class Quantized(nn.Module):
    def __init__(self,q,scale,bias):
        super().__init__()
        self.register_buffer('q',q.contiguous())
        self.register_buffer('scale',scale)
        self.register_buffer('bias',bias)

    def forward(self,x):
        # Signed weights, signed activations, int32 dot products. Per-row
        # scales prevent predictions depending on unrelated query sizes.
        step=x.abs().amax(-1,keepdim=True).clamp_min(1.e-9)/127.
        z=(x/step).round().clamp_(-127,127).to(torch.int8).reshape(-1,x.shape[-1]).contiguous()
        ans=torch._int_mm(z,self.q.T) if hasattr(torch,'_int_mm') else z.int()@self.q.int().T
        return ans.view(*x.shape[:-1],len(self.scale)).float()*(step*self.scale)+self.bias


def save(path,net,metadata,signed=False):
    weights=net.state_dict()
    if signed:
        for k,m in net.named_modules():
            if not isinstance(m,nn.Linear):continue
            q,s=quantized(weights.pop(k+'.weight'))
            weights[k+'.q']=q
            weights[k+'.scale']=s
    return store(path,weights,dict(engine=code(),kind='joint-readout',cfg=net.cfg,
               precision='int8' if signed else 'float32',training=metadata))


def load(path,precision='auto'):
    metadata,params=read(path)
    require(metadata['engine']==code() and metadata['kind']=='joint-readout','wrong network version')
    net=MachinePolicy(**metadata['cfg'])
    require(torch.equal(net.ops,params['ops']),'instruction embedding changed')
    change={}
    if metadata['precision']=='int8':
        require(precision in ('auto','int8','dequant'),'runtime')
        for k,m in net.named_modules():
            if not isinstance(m,nn.Linear):continue
            q=params.pop(k+'.q')
            s=params.pop(k+'.scale')
            require(q.dtype==torch.int8 and torch.isfinite(s).all() and (s>0).all(),'weights')
            params[k+'.weight']=q.float()*s[:,None]
            if precision!='dequant':change[k]=Quantized(q,s,params[k+'.bias'])
    else:require(metadata['precision']=='float32' and precision in ('auto','float'),'precision')
    require(all(torch.isfinite(v).all() for v in params.values()),'nonfinite tensor')
    net.load_state_dict(params,strict=True)
    for k,v in change.items():replace(net,k,v)
    return net.eval(),metadata
