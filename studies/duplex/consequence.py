"""Predict area, delay and signed effects of coordinated interventions.

An eight-vertex cube is one example. Orthogonal contrasts of the
measured log area and delay resolve the main effects, the three
pairwise interactions and the three-way interaction. No electronics
measurements for a test word enter the predictor.
"""
from pathlib import Path
import argparse
from collections import Counter,defaultdict
from dataclasses import dataclass
import hashlib
import math
import time
import io
import resource
import os
import json
import sqlite3
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from safetensors import safe_open


def require(ok,text):
    if not ok:raise ValueError(text)


def sha(b):return hashlib.sha256(b).hexdigest()
def raw(v):return json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def code():return sha(Path(__file__).read_bytes())


def spectrum():
    t=torch.tensor([[(-1.)**((i&j).bit_count()) for j in range(8)] for i in range(8)])
    require(torch.equal(t@t.T,8.*torch.eye(8)),'Walsh basis')
    return t/math.sqrt(8.)


@dataclass
class Examples:
    x:torch.Tensor
    m:torch.Tensor
    base:torch.Tensor
    score:torch.Tensor
    y:torch.Tensor
    index:torch.Tensor
    config:dict
    rows:list

    def get(self,idx):return tuple(s[idx] for s in (self.x,self.m,self.base,self.score,self.y))


def examples(db,n):
    con=sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
    cfg=json.loads(con.execute('select settings from meta').fetchone()[0])
    rows=[]
    blocks=[]
    for i,origin,family,labels,payload in con.execute(
           'select idx,parent,family,labels,body from examples where idx<? order by idx',(n,)):
        require(i==len(rows),'missing data')
        rows.append((origin,family,labels,sha(payload)))
        with np.load(io.BytesIO(payload),allow_pickle=False) as f:
            x,b,s,y=[torch.from_numpy(f[k]) for k in ('x','base','score','labels')]
        require(x.shape[0]%8==0 and len(x)==len(y) and x.size(1)<=65,'invalid cube')
        for j in range(0,len(x),8):
            sl=slice(j,j+8)
            if (y[sl]<=0).any():continue
            blocks.append((i,x[sl],b[sl],s[sl],y[sl]))
    require(len(rows)==n and blocks,'missing parents or labels')
    con.close()
    w=max(v.shape[1] for i,v,*_ in blocks)
    x=torch.zeros(len(blocks),8,w,blocks[0][1].size(-1))
    m=torch.zeros(len(blocks),8,w)
    for j,(i,v,*_) in enumerate(blocks):
        x[j,:,:v.size(1)]=v
        m[j,:,:v.size(1)]=1.
    idx,_,b,s,y=zip(*blocks,strict=True)
    return Examples(x,m,torch.stack(b),torch.stack(s),torch.stack(y),torch.tensor(idx),cfg,rows)


class Estimator(nn.Module):
    def __init__(self,n,width=32):
        super().__init__()
        self.spec=dict(n=n,width=width)
        self.register_buffer('center',torch.zeros(n))
        self.register_buffer('scale',torch.ones(n))
        self.local=nn.Sequential(nn.Linear(n,width),nn.SiLU(),nn.Linear(width,width))
        self.combine=nn.Linear(width*3,width)
        self.attend=nn.Linear(width,2)
        self.global_=nn.Sequential(nn.Linear(4*width+8,width),nn.SiLU(),nn.Linear(width,2))
        nn.init.zeros_(self.global_[-1].bias)
        nn.init.normal_(self.global_[-1].weight,std=.016)

    def norm(self,x,m):
        nodes=x[m.bool()]
        self.center.copy_(nodes.mean(0))
        self.scale.copy_(nodes.std(0).clamp_min(.02))

    def forward(self,x,m,b):
        """Arbitrary candidate set. The last two axes are lanes and channels."""
        r=x.shape[:-2]
        x=x.flatten(0,-3)
        m=m.flatten(0,-2)
        b=b.flatten(0,-3)
        z=self.local(((x-self.center)/self.scale).clamp(-6.,6.))*m.unsqueeze(-1)
        prev=F.pad(z[:,:-1],(0,0,1,0))
        after=F.pad(z[:,1:],(0,0,0,1))
        z=z+F.silu(self.combine(torch.cat([prev,z,after],-1)))
        focus=self.attend(z).masked_fill(m.unsqueeze(-1)==0,-1.e6)
        attended=torch.bmm(focus.softmax(1).transpose(1,2),z).flatten(1)
        average=(z*m.unsqueeze(-1)).sum(1)/m.sum(1,keepdim=True)
        prior=b.log()-b.new_tensor([5.7,.38])[None,None,:]
        features=torch.cat([average,z[:,0],attended,prior.flatten(1)],1)
        step=self.global_(features)
        return (b[:,0].log()+step*step.new_tensor([.07,.16])).view(*r,2)


def loss(pred,y,walsh,mode):
    residual=(pred-y.log())/y.new_tensor([.05,.12])
    price=F.smooth_l1_loss(residual,torch.zeros_like(residual))
    coeff=walsh@residual
    penalty=F.smooth_l1_loss(coeff,torch.zeros_like(coeff),reduction='none')
    if mode=='plain':return price
    if mode=='single':
        return penalty[:,[0,1,2,4]].mean()
    if mode=='pair':
        return .35*price+.65*penalty[:,1:].mean()
    if mode=='shuffled' or mode=='all':
        return .15*price+.35*penalty[:,[1,2,4]].mean()+.5*penalty[:,[3,5,6,7]].mean()
    raise ValueError('unknown loss')


def priority(pred):
    # Compare predicted area subject to a soft setup constraint.
    return pred[:,:,0]+.09*F.softplus((pred[:,:,1]-math.log(1.94))/.038)


def labels(y):
    late=y[:,:,1]>2.
    s=y[:,:,0]
    live=s.masked_fill(late,float('inf'))
    baseline=s[:,:1]
    goals=100.*(1.-live/baseline).clamp(min=0.)
    goals[late[:,0]]=0.
    return goals


def report(y,order,gold=None):
    g=labels(y) if gold is None else gold
    v=g.gather(1,order)
    single=v[:,0]
    trio=v[:,:3].amax(1)
    chosen=order[:,0]
    late=y[:,:,1].gather(1,chosen[:,None]).view(-1)>2.
    return dict(n=len(g),first=float(single.mean()),best=float(trio.mean()),
                wins=int((single>0).sum()),improved=int((trio>0).sum()),late=int(late.sum()),
                actions=chosen.tolist())


def order(pred):return torch.argsort(priority(pred),dim=1,stable=True)


@torch.no_grad()
def evaluation(net,batch,walsh):
    x,m,b,s,y=batch
    pred=net(x,m,b)
    result=report(y,order(pred))
    result['objective']=float(loss(pred,y,walsh,'all'))
    err=pred-y.log()
    result['absolute']=err.abs().mean((0,1)).tolist()
    result['interactions']=(walsh@err)[:,[3,5,6,7]].abs().mean((0,1)).tolist()
    return result



def baseline(train,test):
    x,m,b,s,y=test
    outcomes=labels(train[-1])
    # Highest mean deployable gain from one fixed address. Greedy
    # subsequent slots maximize the still-uncovered improvement.
    picked=[]
    active=torch.zeros(len(outcomes))
    while len(picked)<8:
        j=max((j for j in range(8) if j not in picked),
              key=lambda j:(float((outcomes[:,j]-active).clamp_min(0.).mean()),-j))
        picked.append(j)
        active=torch.maximum(active,outcomes[:,j])
    hard=s[:,:,0]
    score=hard*(1.+.025*(s[:,:,1]-34.).clamp_min(0.))
    d=dict(fixed=report(y,torch.tensor(picked).expand(len(y),-1)),
        direct=report(y,order(b[:,:,0].log())),rtl=report(y,order(b[:,:,1].log())),
        cost=report(y,hard.argsort(1)),depth=report(y,score.argsort(1)),
        oracle=report(y,torch.argsort(-labels(y),dim=1,stable=True)))
    for j in range(8):d['arm'+str(j)]=report(y,torch.full((len(y),1),j))
    return d


def export(net,info,path):
    f=path.with_suffix('.tmp')
    save_file(net.state_dict(),str(f),metadata={'meta':raw(dict(cfg=net.spec,code=code(),run=info)).decode()})
    os.replace(f,path)
    return sha(path.read_bytes())


def load(path):
    with safe_open(str(path),framework='pt',device='cpu') as f:
        meta=json.loads(f.metadata()['meta'])
        require(meta['code']==code(),'version')
        z=Estimator(**meta['cfg'])
        z.load_state_dict({k:f.get_tensor(k) for k in f.keys()})
        require(all(torch.isfinite(t).all() for t in z.state_dict().values()) and
                        torch.all(z.scale>0),'bad weights')
    return z.eval(),meta


def fit(data,a,seed,mode,train,stop,test,seal):
    start=time.process_time()
    torch.manual_seed(seed)
    g=spectrum()
    net=Estimator(data.x.size(-1),a.width)
    net.norm(data.x[train],data.m[train])
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.018,foreach=False)
    valid=data.get(stop)
    folder=a.out/(mode+'-'+str(seed))
    folder.mkdir(parents=True,exist_ok=True)
    prov=dict(version=code(),seed=seed,mode=mode,data=seal,epochs=a.epochs,width=a.width,
              batch=a.batch,lr=a.lr)
    path=folder/'checkpoint.pt'
    settings=dict(record=prov,history=[],params=sum(p.numel() for p in net.parameters()))
    if path.is_file():
        book=torch.load(path,map_location='cpu',weights_only=True)
        require(book['settings']['record']==prov,'old experiment')
        net.load_state_dict(book['net'])
        opt.load_state_dict(book['opt'])
        settings=book['settings']
    else:
        settings['initial']=export(net,dict(prov,epoch=0),folder/'initial.safetensors')
    hist=settings['history']
    for epoch in range(len(hist)+1,a.epochs+1):
        gen=torch.Generator().manual_seed(6421*epoch+seed)
        indices=train[torch.randperm(len(train),generator=gen)]
        net.train()
        for r in opt.param_groups:r['lr']=a.lr*(.15+.85*math.cos(.5*math.pi*(epoch-1)/a.epochs)**2)
        for j in range(0,len(indices),a.batch):
            x,m,b,s,y=data.get(indices[j:j+a.batch])
            if mode=='shuffled':
                # Permute interventions within each parent cube.
                order_=torch.rand(y.shape[:2],generator=gen).argsort(dim=1)
                y=y.gather(1,order_.unsqueeze(-1).expand_as(y))
            opt.zero_grad(set_to_none=True)
            pred=net(x,m,b)
            objective=loss(pred,y,g,mode)
            objective.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
        val=evaluation(net.eval(),valid,g)
        val.pop('actions')
        if not hist or val['objective']<min(q['objective'] for q in hist):
            settings['epoch']=epoch
            settings['selected']=export(net,dict(prov,epoch=epoch),folder/'selected.safetensors')
        hist.append(val)
        tmp=folder/'checkpoint.tmp'
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),settings=settings),tmp)
        os.replace(tmp,path)
    out=folder/'selected.safetensors'
    require(sha(out.read_bytes())==settings['selected'],'checkpoint integrity')
    best,meta=load(out)
    require(meta['run']==dict(prov,epoch=settings['epoch']),'wrong model')
    settings['test']=evaluation(best,data.get(test),g)
    settings['cpu']=time.process_time()-start
    (folder/'learn.json').write_bytes(raw(settings)+b'\n')
    return settings


def main(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data=examples(a.database,a.n)
    split=data.index%8
    train=torch.where(split<6)[0]
    stop=torch.where(split==6)[0]
    test=torch.where(split==7)[0]
    require(len(test)>0 and len(stop)>0,'need all folds')
    seal=sha(raw([data.config,data.rows]))
    stat=baseline(data.get(train),data.get(test))
    summary=dict(data=seal,n=a.n,train=len(train),validation=len(stop),test=len(test),
                indices=data.index[test].tolist(),base=stat,results={})
    print('rows',len(train),len(stop),len(test),seal,
         {k:round(r['first'],3) for k,r in stat.items()},flush=True)
    for seed in a.seeds:
        for mode in a.modes:
            t=fit(data,a,seed,mode,train,stop,test,seal)
            result=t['test']
            summary['results'][f'{mode}-{seed}']=dict(epoch=t['epoch'],metrics=result,
                                                   selected=t['selected'],cpu=t['cpu'])
            print(mode,seed,t['epoch'],round(result['first'],3),round(result['best'],3),
                  result['late'],round(t['cpu'],4),resource.getrusage(0).ru_maxrss,flush=True)
    (a.out/'results.json').write_bytes(raw(summary)+b'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('database','out'):p.add_argument(k,type=Path)
    for k,v in dict(width=32,n=24,epochs=16,batch=16,lr=.002).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--modes',nargs='+',default=['plain','single','pair','all','shuffled'])
    p.add_argument('--seeds',nargs='+',type=int,default=[618,815,221])
    main(p.parse_args())

