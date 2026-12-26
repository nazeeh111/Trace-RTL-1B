"""Predict relative physical cost from the observable pre-map graphs.

Message passing is equivariant to relabeling of internal nodes. For
each directed decision use the sign of the incoming AIG literal. Sum
cell contributions within each graph, then subtract equivalent graphs
before comparing or fitting. No identifier or measured result is an
input to prediction.
"""
from impact import (encode,Path,Counter,Graph,np,check,time,sha,json,code as features)
from package import store,read,quantized,dynamic,replace
import torch
from torch import nn
from torch.nn import functional as F
from dataclasses import dataclass


KIND='observed-cone-differences-v1'
DIM=37


def code():
    return sha(Path(__file__).read_bytes()+features().encode())


def batch(items):
    features=[]
    forward=[]
    where=[]
    offset=0
    for j,(x,e,_) in enumerate(items):
        check(x.shape[1]==DIM and e.shape[0]==3 and x.shape[0]>0,'graph dimensions')
        features.append(x)
        forward.append(e+np.array([offset,offset,0])[:,None])
        where.extend([j]*len(x))
        offset+=len(x)
    return (torch.from_numpy(np.concatenate(features)),torch.from_numpy(np.concatenate(forward,1)),
            torch.tensor(where,dtype=torch.long),len(items))


def sum_at(x,idx,n):
    return x.new_zeros((n,x.shape[1])).index_add_(0,idx,x)


class Messages(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.norm=nn.LayerNorm(h)
        self.act=nn.Linear(h*5,h)
        self.next=nn.Linear(h,h)

    def forward(self,x,edge):
        child,root,phase=edge
        h=self.norm(x)
        # Send separate signed and unsigned channels in both directions.
        sign=(1-2*phase).to(h.dtype)[:,None]
        def gather(src,dst):
            v=h.index_select(0,src)
            return sum_at(torch.cat((v,sign*v),1),dst,len(h))
        forward=gather(child,root)
        reverse=gather(root,child)
        z=torch.cat((h,.5*forward,.5*reverse),1)
        return x+self.next(F.silu(self.act(z)))


class Model(nn.Module):
    def __init__(self,width=32,rounds=2,mode='full'):
        super().__init__()
        check(8<=width<=128 and 0<=rounds<=5 and mode in ('full','local','structure','none'),'architecture')
        self.width,self.rounds,self.mode=width,rounds,mode
        keep=torch.ones(DIM)
        if mode in ('structure','none'):keep[12:21]=0
        if mode in ('local','none'):keep[21:]=0
        self.register_buffer('keep',keep)
        self.start=nn.Linear(DIM,width)
        self.blocks=nn.ModuleList([Messages(width) for i in range(rounds)])
        self.head=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2))

    def forward(self,feats,edges,owners,num):
        x=self.start(feats*self.keep)
        for layer in self.blocks:x=layer(x,edges)
        # Contributions are in library units and hundredths of a ns.
        return sum_at(self.head(x),owners,num)


def save(net,path,meta,q8=False):
    state={k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()}
    if q8:
        for k,m in net.named_modules():
            if isinstance(m,nn.Linear):
                q,s=quantized(state.pop(k+'.weight'))
                state[k+'.int8']=q
                state[k+'.scale']=s
    return store(path,state,dict(kind=KIND,version=code(),width=net.width,rounds=net.rounds,
            mode=net.mode,meta=meta,precision='int8' if q8 else 'float32'))


def restore(path):
    info,state=read(path)
    check(info['kind']==KIND and info['version']==code(),'network binding')
    net=Model(info['width'],info['rounds'],info['mode'])
    check(torch.equal(state['keep'],net.keep) and all(torch.isfinite(v).all() for v in state.values()),'parameters')
    changes={}
    if info['precision']=='int8':
        for k,m in net.named_modules():
            if isinstance(m,nn.Linear):
                q=state.pop(k+'.int8')
                s=state.pop(k+'.scale')
                state[k+'.weight']=q.float()*s[:,None]
                changes[k]=dynamic(q,s,state[k+'.bias'])
    else:check(info['precision']=='float32','unknown format')
    net.load_state_dict(state,strict=True)
    for k,layer in changes.items():replace(net,k,layer)
    return net.eval(),info


@torch.inference_mode()
def predict(net,graphs):
    check(len(graphs)>0,'empty pool')
    q=net(*batch([encode(g) for g in graphs]))
    check(torch.isfinite(q).all(),'nonfinite')
    return q.numpy()


def test(database):
    from impact import query,records,materialize
    import tempfile
    torch.set_num_threads(1)
    torch.manual_seed(2147)
    db,_=query(database)
    scores=Counter()
    sample=[]
    for key,(seed,_,offers) in records(db,'dev'):
        sample.extend(g for _,g in materialize(db,{s[0] for s in offers}))
        if len(sample)>=96:break
    items=[encode(g) for g in sample]
    data=batch(items)
    flip=[]
    for x,e,c in items:
        # Relabel every non-constant node and reverse all edge lists.
        rew=e[:,::-1].copy()
        rew[:2]=len(x)-1-rew[:2]
        flip.append((x[::-1].copy(),rew,c))
    r=Model().eval()
    p=r(*data)
    q=r(*batch(flip))
    check(torch.allclose(p,q,atol=2e-5,rtol=2e-5),'relabeling')
    p.square().mean().backward()
    check(all(m.grad is not None and torch.isfinite(m.grad).all() for m in r.parameters()),'backward')
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'test.safetensors'
        save(r,path,{})
        check(torch.equal(restore(path)[0](*data),p),'round trip')
        save(r,path,{},True)
        z=restore(path)[0](*data)
        check(torch.isfinite(z).all() and (p-z).abs().max()<1.,'quantization')
    print(json.dumps(dict(graphs=len(sample),vertices=len(data[0]),edges=data[1].shape[1],
              max_reorder=float((p-q).abs().max().detach()),int8=float((p-z).abs().max().detach()))))


if __name__=='__main__':
    import sys
    test(Path(sys.argv[1]))
