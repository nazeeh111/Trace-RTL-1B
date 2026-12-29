"""Learn where every permutation layer belongs in a synthesized datapath.

The policy emits factors for a variable-size ordered assignment, including
the special decision of running arithmetic and movement side by side.
The dynamic program finds distinct low-energy schedules before generating
a single interleaved circuit. A structural check, full equivalence and an
independent implementation check still govern deployment.
"""
from geometry import (sha,raw,Path,np,require,read_examples,Design,json,dataclass,math,
              library,cpu,time,argparse,random,Counter,resource,code as geometry)
from architect import (torch,nn,F,store,read,replace,quantized,Quantized,code as math_code)
from itertools import combinations_with_replacement
from collections import defaultdict

CHANNELS=6


def code():return sha(Path(__file__).read_bytes()+(geometry()+math_code()).encode())


def plane_edges(q,name):
    # The first state carries no preceding transport. Use its own site
    # as predecessor. A parallel path has no readout reassignment.
    sites=len(q.vectors)
    for i in range(len(q.levels[name])):
        yield i,-1,-1
        for k in range(sites):
            for j in (range(k+1) if i else (k,)):yield i,j,k


def rows(q,network,edges):
    site=np.vstack((q.vectors,np.zeros_like(q.vectors[:1])))
    length=len(q.levels[network])
    index=np.asarray(edges,dtype=np.int64)
    i,j,k=index.T
    prev=site[j]
    now=site[k]
    layer=q.levels[network][i]
    base=np.broadcast_to(q.context,(len(edges),len(q.context)))
    z=i/max(1,length-1)
    t=np.maximum(0,k)/max(1,len(site)-2)
    gap=(k-j)/max(1,len(site)-2)
    # No observed cost, combined graph or proposed program is visible.
    flags=np.column_stack((j<0,j!=k,t,z,gap,t-z,np.abs(t-z),t*z,gap*z,t*(1-z)))
    return np.ascontiguousarray(np.hstack((prev,now,layer,base,flags)),dtype=np.float32)


def name_edges(order,n):
    require(len(order)==n or not order,'length')
    for i in range(n):
        if not order:yield i,-1,-1
        else:yield i,order[max(0,i-1)],order[i]


def path_rows(q,name,order):
    return rows(q,name,list(name_edges(order,len(q.levels[name]))))


@dataclass
class Prices:
    cost:float
    net:str
    order:tuple
    metrics:tuple

    def key(self):return self.cost,self.net,self.order


def kbest(graph,L,S,limit):
    """Keep the first k paths per ending state. Break ties lexically."""
    require(limit>0 and L>0 and S>0,'trellis')
    ranked={-1:[(float(graph[0,-1,-1]),())]}
    for j in range(S):ranked[j]=[(float(graph[0,j,j]),(j,))]
    for i in range(1,L):
        tmp={-1:[(ranked[-1][0][0]+float(graph[i,-1,-1]),())]}
        for stop in range(S):
            candidates=[]
            for start in range(stop+1):
                fee=float(graph[i,start,stop])
                candidates.extend((p+fee,order+(stop,)) for p,order in ranked[start])
            tmp[stop]=sorted(candidates)[:limit]
        ranked=tmp
    return sorted(x for batch in ranked.values() for x in batch)


def search(q,nets,values,limit,require_flow=False):
    paths=[]
    seen=len(q.vectors)
    for name in nets:
        costs=values[name]
        n=len(q.levels[name])
        require(set(costs)==set(plane_edges(q,name)),'invalid policy')
        ranking=kbest({k:v[0] for k,v in costs.items()},n,seen,limit)
        for price,order in ranking:
            if not order and require_flow:continue
            metrics=sum(costs[e][1:] for e in name_edges(order,n))
            paths.append(Prices(price,name,order,tuple(map(float,metrics))))
    return sorted(paths,key=Prices.key)[:limit]


def witness():
    """Compare the decoder to exhaustive ranked enumeration, including ties."""
    rng=np.random.default_rng(177)
    counts=0
    for s in (1,2,4,6):
        for n in (1,3,6):
            q=Design('test',0,[0]*s,{'k':[0]*n},None,[],())
            for _ in range(9):
                v={t:int(rng.integers(6)) for t in plane_edges(q,'k')}
                def path(x):return (sum(v[t] for t in name_edges(x,n)),x)
                z=sorted([path(())]+list(map(path,combinations_with_replacement(range(s),n))))
                m=kbest(v,n,s,7)
                require(m[:7]==z[:7],'path decoder')
                counts+=len(z)
    return counts


class StepCost(nn.Module):
    """The first channel is a learned path energy.

    Predict relative area, slack and timing failure as three auxiliary
    outputs. The remaining two channels predict AND count and depth.
    Interaction terms can change sign when a switch crosses a wire.
    """
    def __init__(self,dim,width=96,mode='joint'):
        super().__init__()
        require(len(dim)==3 and mode in ('joint','local','prior'),'model')
        self.cfg=dict(dim=list(dim),width=width,mode=mode)
        c,s,h=dim
        self.dim=c*2+s+h+10
        self.register_buffer('center',torch.zeros(self.dim))
        self.register_buffer('scale',torch.ones(self.dim))
        visible=torch.ones(self.dim)
        if mode=='local':
            visible[:c]=0
            visible[-10+1]=0
            visible[-10+4]=0
            visible[-10+8]=0
        if mode=='prior':
            visible[:c*2+s+h]=0
        self.register_buffer('visible',visible)
        self.left=nn.Linear(self.dim,width)
        self.coupling=nn.Sequential(nn.Linear(self.dim,width),nn.SiLU(),nn.Linear(width,width))
        self.mix=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width))
        self.price=nn.Sequential(nn.SiLU(),nn.Linear(width,CHANNELS))

    @torch.no_grad()
    def calibrate(self,x):
        self.center.copy_(x.mean(0))
        self.scale.copy_(x.std(0,unbiased=False).clamp_min(.05))

    def forward(self,x):
        x=((x-self.center)/self.scale).clamp(-6,6)*self.visible
        h=self.left(x)*(1+torch.tanh(self.coupling(x)))
        return self.price(h+self.mix(h))


def export(path,net,report,precision='float32'):
    tensors=net.state_dict()
    if precision=='int8':
        for k,m in net.named_modules():
            if not isinstance(m,nn.Linear):continue
            q,s=quantized(tensors.pop(k+'.weight'))
            tensors[k+'.q']=q
            tensors[k+'.scale']=s
    else:require(precision=='float32','invalid precision')
    return store(path,tensors,dict(engine=code(),kind='transport',cfg=net.cfg,
                     training=report,precision=precision))


def load(path,precision='auto'):
    header,w=read(path)
    require(header['kind']=='transport' and header['engine']==code(),'different architecture')
    net=StepCost(**header['cfg'])
    require(torch.equal(w['visible'],net.visible) and (w['scale']>0).all(),'inconsistent features')
    patch={}
    if header['precision']=='int8':
        require(precision in ('auto','int8','dequant'),'unavailable precision')
        for k,m in net.named_modules():
            if not isinstance(m,nn.Linear):continue
            q=w.pop(k+'.q')
            s=w.pop(k+'.scale')
            require(q.dtype==torch.int8 and torch.isfinite(s).all() and (s>0).all(),'invalid quantization')
            w[k+'.weight']=q.float()*s[:,None]
            if precision!='dequant':patch[k]=Quantized(q,s,w[k+'.bias'])
    else:require(header['precision']=='float32' and precision in ('auto','float'),'wrong precision')
    require(all(torch.isfinite(v).all() for v in w.values()),'nonfinite weights')
    net.load_state_dict(w,strict=True)
    for k,m in patch.items():replace(net,k,m)
    return net.eval(),header


@torch.inference_mode()
def predict(net,q,nets,limit,force=False):
    nets=list(nets)
    partial={k:list(plane_edges(q,k)) for k in nets}
    stacked=np.concatenate([rows(q,k,v) for k,v in partial.items()])
    data=net(torch.from_numpy(stacked)).numpy()
    require(data.shape==(len(stacked),CHANNELS) and np.isfinite(data).all(),'bad scores')
    offset=0
    values={}
    extent=0
    for name,entries in partial.items():
        n=len(q.levels[name])
        extent+=math.comb(n+len(q.vectors)-1,n)+1
        x=data[offset:offset+len(entries)].astype(np.float64)/n
        values[name]=dict(zip(entries,x,strict=True))
        offset+=len(entries)
    return search(q,nets,values,limit,force),dict(factors=len(data),schedules=extent)


if __name__=='__main__':print(witness(),'exhaustive assignments checked')

