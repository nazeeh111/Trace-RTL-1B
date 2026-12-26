"""Learn a sum of context-dependent prices for observable AIG cell patterns.

The grammar that generated the graph is deliberately absent. At inference
one network can evaluate an ordinary Shannon expansion, a learned mode
matching, arbitrary code assignments, or a hand-written implementation.
"""
from inventory import (Path,np,code as inventory,describe,observe,sha,raw,check,
                       BANDS,FIELDS,Counter,fetch,open_db)
from sequence_data import load_cfg,revision as sequence
from chooser import torch,nn,F,store,read,dynamic,quantized,replace,file_sha,FORGE
from simulator import risk
import random
import hashlib

KIND='trace-graph-cost-v1'


def code():
    return sha(Path(__file__).read_bytes()+inventory().encode()+(FORGE/'recover/package.py').read_bytes())


class Costs(nn.Module):
    def __init__(self,width=32,rounds=1,structure=False,analytic=True):
        super().__init__()
        check(8<=width<=128 and 0<=rounds<=3,'architecture')
        self.cfg=dict(width=width,rounds=rounds,structure=structure,analytic=analytic)
        h=width
        self.kind=nn.Parameter(torch.randn(BANDS,h)*.12)
        self.record=nn.Linear(FIELDS,h)
        self.overview=nn.Sequential(nn.Linear(FIELDS,h),nn.SiLU(),nn.Linear(h,h))
        self.fuse=nn.ModuleList(nn.Sequential(nn.Linear(3*h,h),nn.SiLU(),nn.Linear(h,h)) for _ in range(rounds))
        self.local=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,2))
        self.price=nn.Sequential(nn.Linear(h*4,h),nn.SiLU(),nn.Linear(h,2))

    def forward(self,x,z):
        fields=z[:,0,:]
        mass=z[:,1:,0:1]
        density=mass/mass.sum(1,keepdim=True).clamp_min(1)
        values=z[:,1:]
        mean=values[:,:,1:15]/mass.clamp_min(1)
        normalized=torch.cat([mass,mean,values[:,:,15:]],-1)
        ctx=self.overview(torch.log1p(fields)/6)
        y=self.record(torch.log1p(normalized)/4)+ctx[:,None]+self.kind[None]
        if self.cfg['structure']:y=self.record(torch.zeros_like(normalized))+ctx[:,None]+self.kind[None]
        y=F.silu(y)
        def pool(v):
            return (v*density).sum(1),v.masked_fill(mass==0,-1e4).amax(1).clamp_min(-1.)
        for layer in self.fuse:
            a,b=pool(y)
            y=y+layer(torch.cat([y,a[:,None].expand_as(y),b[:,None].expand_as(y)],-1))
        local=self.local(y)
        p=local[:,:,0:1].clamp(-3,3).exp()
        w=local[:,:,1:2].masked_fill(mass==0,-1e5).softmax(1)
        global_state=torch.cat([ctx,*pool(y),(w*y).sum(1)],-1)
        correction,delay=self.price(global_state).unbind(-1)
        scaled=(p*mass).sum((1,2))*.798
        log_area=torch.log1p(scaled)+correction*.5 if self.cfg['analytic'] else correction+4
        return log_area,2.-F.softplus(delay)


def save(net,dest,training,int8=False):
    state=dict(net.state_dict())
    if int8:
        for k,m in net.named_modules():
            if isinstance(m,nn.Linear):
                q,s=quantized(state.pop(k+'.weight'))
                state[k+'.int8']=q
                state[k+'.scale']=s
    return store(dest,state,dict(kind=KIND,structure=code(),training=training,config=net.cfg,
                                 precision='int8' if int8 else 'float32'))


def restore(file):
    info,state=read(file)
    check(info['kind']==KIND and info['structure']==code(),'cell cost version')
    net=Costs(**info['config'])
    check(all(torch.isfinite(a).all() for a in state.values()),'invalid weights')
    edits={}
    if info['precision']=='int8':
        for k,m in net.named_modules():
            if not isinstance(m,nn.Linear):continue
            q=state.pop(k+'.int8')
            s=state.pop(k+'.scale')
            state[k+'.weight']=q.float()*s[:,None]
            edits[k]=dynamic(q,s,state[k+'.bias'])
    else:check(info['precision']=='float32','precision')
    net.load_state_dict(state,strict=True)
    for k,v in edits.items():replace(net,k,v)
    return net.eval(),info


@torch.no_grad()
def predict(net,graphs,inputs):
    z=torch.from_numpy(np.stack([describe(g,inputs) for g in graphs]))
    if net is None:
        return torch.log1p(.266*z[:,0,15]),torch.ones(len(graphs))
    area,slack=net(None,z)
    check(torch.isfinite(area).all() and torch.isfinite(slack).all(),'bad outputs')
    return area,slack


def database(path,book):
    db=open_db(path)
    conf=load_cfg(db)
    check(conf['source']['partitions']==sha(raw(book)) and conf['source']['generation']==sequence() and
          conf['inventory']==inventory(),'inventory binding')
    return db,conf


def records(book,db,part,limit,shuffle=False):
    rows=[]
    digest=hashlib.sha256()
    counts=Counter()
    for r in book['parts'][part][:limit]:
        item=fetch(db,r)
        check(item,'missing parent')
        digest.update(raw(item))
        entries=list(item['graphs'].values())
        truth=np.array([v['mapped'][:2] for v in entries],np.float32)
        z=np.stack([observe(v) for v in entries])
        if shuffle:
            rng=random.Random('shuffle-cell-values/'+r['hash'])
            idx=list(range(len(z)))
            rng.shuffle(idx)
            truth=truth[idx]
        counts.update(parents=1,graphs=len(z),nodes=int(z[:,0,0].sum()),timing_miss=int((truth[:,1]<0).sum()))
        # The shared trainer reads this one scalar for its analytical control.
        x=z[:,0:1,15:16]
        rows.append((x,z,truth,np.ones(len(z),np.float32)))
    check(len(rows)==limit,'missing parents')
    return rows,dict(identity=digest.hexdigest(),counts=dict(counts))
