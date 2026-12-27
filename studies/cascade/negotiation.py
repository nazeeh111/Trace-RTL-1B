"""Learn coupled signal encodings by passing demands between unbuilt gates.

One disjoint union packs a batch. Graph messages never read a circuit or
parent identifier, behavior label, or technology result. Each production
requests a set of latent predicates. Sibling alternatives compete, while
users of the same predicate exchange expected use and recourse prices.
"""
from encode import (Flow,inflate,ints,np,Counter,raw,sha,Path,require,code as features,WIDTH)
from partition import ROOT,sys
sys.path.append(str(ROOT/'recover'))
from package import torch,nn,read,store,quantized,dynamic,replace
import torch.nn.functional as F


def code():
    return sha(Path(__file__).read_bytes()+features().encode()+(ROOT/'recover/package.py').read_bytes())


def join(samples):
    arrays={key:[] for key in Flow.__annotations__}
    cols=[0];rows=[0];dep=[]
    plans=[];x=[];weights=[]
    for rec in samples:
        f=inflate(rec)
        pre=len(cols)-1
        before=len(rows)-1
        cols.extend((f.cols[1:]+before).tolist())
        rows.extend((f.rows[1:]+len(dep)).tolist())
        dep.extend((f.dep+pre).tolist())
        for k in ('out','local','delay'):arrays[k].append(rec[k])
        plans.append(rec['dp']+before)
        x.append(rec['x'])
        weights.append((f.n,f.m))
    base={k:np.concatenate(v) for k,v in arrays.items() if v}
    f=Flow(ints(cols),ints(rows),ints(dep),**base).validate()
    return f,np.concatenate(x),np.concatenate(plans),weights


def add(x,index,n):return x.new_zeros((n,*x.shape[1:])).index_add_(0,index,x)


def long(x):return torch.from_numpy(np.ascontiguousarray(x,dtype=np.int64))


def softmax(score,group,n):
    high=score.new_full((n,),-torch.inf).scatter_reduce_(0,group,score.detach(),'amax')
    values=torch.exp(score-high[group])
    return values/add(values,group,n)[group]


def hard(score,group,n):
    index=torch.arange(len(group))
    high=score.new_full((n,),-torch.inf).scatter_reduce_(0,group,score.detach(),'amax')
    where=torch.where(score==high[group],index,len(group))
    return index.new_full((n,),len(group)).scatter_reduce_(0,group,where,'amin')


def straight(value,grad,prob):
    """Install analytic Jacobian of the CPU surrogate without retaining its tape."""
    z=torch.from_numpy(grad).to(prob)
    return prob.new_tensor(value)+((prob-prob.detach())*z).sum()


class Batch:
    def __init__(self,items):
        self.f,x,baseline,self.spans=join(items)
        f=self.f
        self.x=torch.from_numpy(x)
        self.dp=long(baseline)
        self.parent=long(f.level())
        self.input=long(f.dep)
        self.option=long(np.repeat(np.arange(f.m),np.diff(f.rows)))
        self.n=f.n
        self.m=f.m
        self.roots=torch.from_numpy(f.out).float()
        self.ninputs=torch.bincount(self.option,minlength=f.m).float().clamp_min(1.)
        self.baseline=baseline
        sum_cost=[]
        for item in items:
            v=inflate(item)
            p=np.zeros(v.m)
            p[item['dp']]=1.
            sum_cost.append(v.demand(p)[0])
        weights=[1./c for c in sum_cost]
        self.ref=sum_cost
        self.norm=np.repeat(weights,[v[1] for v in self.spans])
        self.batch=len(items)

    def feedback(self,p):
        # Use unscaled cost units inside the model. Normalize the loss by
        # the cost of the separate additive DP on each chart.
        value,reached,slope=self.f.demand(p.detach().numpy())
        grad=torch.from_numpy(slope).to(p).clamp(0.,4096.)
        usage=torch.from_numpy(reached).to(p).clamp(0.,1.)
        low=p.new_full((self.n,),torch.inf).scatter_reduce_(0,self.parent,grad,'amin')
        diff=grad-low[self.parent]
        cost=self.f.local*reached[self.parent.numpy()]*p.detach().numpy()
        normal=float(cost@self.norm)/self.batch
        fee=straight(normal,slope*self.norm/self.batch,p)
        return usage,grad,diff,fee

    def decision(self,z):
        return hard(z,self.parent,self.n).numpy().astype(np.int32)


class Layer(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.readout=nn.Linear(h,1)
        self.compress=nn.Sequential(nn.Linear(h,h//2),nn.SiLU())
        self.mix=nn.Sequential(nn.Linear(h+3*(h//2)+10,h),nn.SiLU(),nn.Linear(h,h))
        self.norm=nn.LayerNorm(h)

    def forward(self,h,b,prior,temp,mode):
        z=self.readout(h).flatten()+prior
        p=softmax(z/temp,b.parent,b.n)
        usage,grad,diff,fee=b.feedback(p)
        small=self.compress(h)
        # Siblings, downstream requesters and common subproblems.
        self_act=usage[b.parent]*p
        peers=add(small*p[:,None],b.parent,b.n)[b.parent]
        mass=self_act[b.option]
        load=add(mass,b.input,b.n)
        demand=add(small[b.option]*mass[:,None],b.input,b.n)/(1.+load[:,None])
        requests=add(demand[b.input],b.option,b.m)/b.ninputs[:,None]
        useful=add(usage[b.input],b.option,b.m)
        available=add(load[b.input],b.option,b.m)
        # Additional interventions at inference distinguish information
        # about present choices from topology alone.
        context=torch.stack([p,self_act,usage[b.parent],torch.log1p(grad)/5.,torch.log1p(diff)/4.,
                          load[b.parent].log1p(),useful,available.log1p(),prior.clamp(-5.,5.),
                          b.roots[b.parent]],1)
        consumers=demand[b.parent]
        if mode=='local':
            consumers=consumers*0.
            requests=requests*0.
            context=context*0.
        if mode=='scramble':
            consumers=consumers.roll(1,0)
            requests=requests.roll(1,0)
            context=context.roll(1,0)
        message=torch.cat([h,peers,consumers,requests,context],1)
        return self.norm(h+self.mix(message)),(z,p,fee)


class Policy(nn.Module):
    def __init__(self,width=40,depth=3,mode='joint',prior=True):
        super().__init__()
        require(8<=width<=192 and depth in range(1,7) and mode in ('joint','local'),'architecture')
        self.config=dict(width=width,depth=depth,mode=mode,prior=prior)
        self.mode=mode
        self.start=nn.Sequential(nn.Linear(WIDTH,width),nn.SiLU(),nn.Linear(width,width),nn.LayerNorm(width))
        self.layers=nn.ModuleList(Layer(width) for _ in range(depth))
        self.end=nn.Linear(width,1)

    def forward(self,b,temp=1.):
        h=self.start(b.x)
        # A smooth weak prior, not the argmin of the DP. Extrapolate
        # beyond an initial cut with a very large additive score.
        prior=-2.*b.x[:,-4].clamp(max=2.) if self.config['prior'] else h.new_zeros(b.m)
        trace=[]
        for layer in self.layers:
            h,entry=layer(h,b,prior,temp,self.mode)
            trace.append(entry)
        z=self.end(h).flatten()+prior
        p=softmax(z/temp,b.parent,b.n)
        trace.append((z,p,b.feedback(p)[-1]))
        return trace


def save(net,path,extra,q8=False):
    state={k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()}
    for name,layer in net.named_modules():
        if q8 and isinstance(layer,nn.Linear):
            q,s=quantized(state.pop(name+'.weight'))
            state[name+'.int8']=q
            state[name+'.scale']=s
    return store(path,state,dict(kind='residual-code',version=code(),config=net.config,
                    precision='int8' if q8 else 'float32',meta=extra))


def restore(path):
    record,state=read(path)
    require(record['kind']=='residual-code' and record['version']==code(),'model format')
    net=Policy(**record['config'])
    modules={}
    if record['precision']=='int8':
        for name,layer in net.named_modules():
            if isinstance(layer,nn.Linear):
                q=state.pop(name+'.int8')
                s=state.pop(name+'.scale')
                modules[name]=dynamic(q,s,state.get(name+'.bias'))
                state[name+'.weight']=q.float()*s[:,None]
    else:require(record['precision']=='float32','precision')
    net.load_state_dict(state)
    for name,layer in modules.items():replace(net,name,layer)
    return net.eval(),record

