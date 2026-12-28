"""Learn conditional joint energies for synthesizing connecting logic.

A tensor indexed by the code at an interval and the codes of both
children is emitted for every join. Contract those tensors with a
single assignment shared across all reconvergences. The model does
not know which final programs the empirical study happened to try.
"""
from minsum import (Path,sha,raw,require,cpu,synthesize,np,lru_cache,triple,tables,total,
                 solve,split,OUTPUT,static,code as decoder)
from lattice import (Control,Graph,organize,base,ports,CODES)
from gauge import (torch,nn,F,store,read,replace,quantized,dynamic)
from collections import Counter
from math import log2


def code():return sha(Path(__file__).read_bytes()+decoder().encode())


@lru_cache(4096)
def local(block):
    # Evaluate two real copies of the shared expressions. Derive scalar
    # and per-bit contributions by differencing exact cone sizes. Inputs
    # are available before any scan or mapping choice.
    m=(len(block.initial)-1).bit_length()
    features=[m*.2]
    for n in (1,2):
        a,b,c=ports(m,n)
        g=Graph(m+2*n)
        ctrl=Control(g,[2*i for i in c])
        x=ctrl.column(block.cols,tuple([2*j for j in v] for v in (a,b)))
        depth=[]
        cost=[]
        for v in (x[0],x[1],x[2],x[0]+x[1]+x[2]):
            g.out=list(v)
            size,levels=g.prune().score()
            cost.append(size)
            depth.append(levels)
        if n==1:
            features.extend(t*.1 for t in depth)
            features.extend(log2(1+t)/6 for t in cost)
            first=cost
        else:features.extend((x-y)/8. for x,y in zip(cost,first,strict=True))
    for bits in (block.initial,block.enable,block.gate):
        p=sum(bits)/len(bits)
        features.extend((float(p in (0.,1.)),4.*p*(1.-p)))
    features.append(sum(x is not None for x in block.terminal)/len(block.terminal))
    require(len(features)==20,'local feature count')
    return tuple(features)


def positions(w,block):
    n=w.length
    paths=[0]*(n+1)
    for i,j in w.edges:paths.append(max(paths[i],paths[j])+1)
    end=[0]*len(paths)
    sinks=[0]*len(paths)
    for j,k in enumerate(w.outputs):sinks[k]=1<<j
    for pos in reversed(range(w.k)):
        idx=n+1+pos
        for a in w.edges[pos]:
            end[a]=max(end[a],end[idx]+1)
            sinks[a]|=sinks[idx]
    height=max(paths)
    features=[]
    function=local(block)
    for pos,((x,y),(a,b)) in enumerate(zip(w.cells,w.edges,strict=True)):
        k=n+1+pos
        q=[float(x==0),float(k in w.outputs),x/n,y/n,(y-x)/n,
           log2(y-x+1)/6,log2(n+1)/6,w.k/(3.*n),height/n,
           float(paths[k]+end[k]==height)]
        for t in (a,b,k):
            q.extend((float(t<=n),paths[t]/height,end[t]/height,
                      (paths[t]+end[t])/height,
                      log2(1+w.fanout[t])*.25,log2(1+sinks[t].bit_count())/6))
        require(len(q)==28,'node features')
        features.append(q+list(function))
    return np.asarray(features,np.float32)


def program(cell):
    # Summary of the emitted AND graph including both output cones.
    paths=[(-1,)*4]+[tuple(0 if j==k else -1 for k in range(4)) for j in range(4)]
    use=[0]*(len(cell.program)+5)
    toggles=0
    masks=[0]*5
    for j,(x,y) in enumerate(cell.program):
        a=x//2
        b=y//2
        use[a]+=1
        use[b]+=1
        hi=[max(s,t) for s,t in zip(paths[a],paths[b],strict=True)]
        paths.append(tuple(v+1 if v>=0 else v for v in hi))
        toggles+=(x&1)+(y&1)
        masks.append(masks[a]|masks[b]|(1<<j))
    u,v=[q//2 for q in cell.roots]
    terms=[cell.size*.16,cell.depth*.25,(masks[u]&masks[v]).bit_count()*.3,
            sum(k>=2 for k in use[5:])*.3,toggles*.15,float(not u or not v)]
    terms.extend((z+1)*.2 for x in (u,v) for z in paths[x])
    terms.extend(k*.5 for k in use[1:5])
    terms.extend((cell.roots[0]&1,cell.roots[1]&1))
    require(len(terms)==20,'cell features')
    return terms


@lru_cache(None)
def bank(style=0):
    feats=np.zeros((1000,50),np.float32)
    costs=np.zeros((1000,2),np.float32)
    for v in range(1000):
        x,y,z=triple(v)
        if y==9 or (x==9)!=(z==9):continue
        p=synthesize(x,y,z,style)
        feats[v,[x,10+y,20+z]]=1.
        feats[v,30:]=program(p)
        costs[v]=[.65*p.size,.15*p.depth]
    return torch.from_numpy(feats),torch.from_numpy(costs)


class Intervals(nn.Module):
    def __init__(self,hidden=64,rank=16,kind='full'):
        super().__init__()
        self.config=dict(hidden=hidden,rank=rank,kind=kind)
        self.kind=kind
        self.rank=rank
        self.junction=nn.Sequential(nn.Linear(50,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),
                                  nn.Linear(hidden,2*(rank+1)))
        self.place=nn.Sequential(nn.Linear(48,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),
                                  nn.Linear(hidden,rank))
        self.register_buffer('bias',torch.tensor([[1.,0.]]))
        self.gain=nn.Parameter(torch.tensor([[1.,1.]]))

    def context(self,x):
        if self.kind=='fixed':x=torch.zeros_like(x)
        if self.kind=='topology':x=F.pad(x[:,:28],(0,20))
        return F.pad(torch.tanh(self.place(x)),(1,0),value=1.)

    def templates(self,features):
        if self.kind=='blind':features=F.pad(features[:,:30],(0,20))
        return self.junction(features).view(len(features),2,self.rank+1)

    def forward(self,x,place,ops,features,prior):
        z=self.context(x)
        m=self.templates(features)
        v=(m[ops]*z[place,None,:]).sum(2)
        return v+prior[ops]*self.gain


def energies(net,w,block,style=0,delay=0.):
    ids,offsets,index=tables(w)
    where=np.repeat(np.arange(w.k),np.diff(offsets))
    with torch.no_grad():
        x=torch.from_numpy(positions(w,block))
        a,b=bank(style)
        pred=net(x,torch.from_numpy(where),torch.from_numpy(index.astype(np.int64)),a,b).numpy()
    return split(w,pred[:,0]+delay*pred[:,1])


def decode(net,w,block,style=0,delay=0.,cap=4,passes=2):
    values=energies(net,w,block,style,delay)
    y,trace=solve(values,w.latent,cap,passes)
    return y,dict(trace,estimate=total(values,y),predictions=sum(q.values.size for q in values))


def save(net,path,cfg,q8=False):
    state={k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()}
    for key,m in net.named_modules():
        if q8 and isinstance(m,nn.Linear):
            q,s=quantized(state.pop(key+'.weight'))
            state[key+'.int8']=q
            state[key+'.scale']=s
    return store(path,state,dict(config=net.config,model='interval-tensor',version=code(),
                              meta=cfg,precision='int8' if q8 else 'float32'))


def restore(path):
    rec,state=read(path)
    require(rec['model']=='interval-tensor' and rec['version']==code(),'version mismatch')
    net=Intervals(**rec['config'])
    ops={}
    if rec['precision']=='int8':
        for key,m in net.named_modules():
            if isinstance(m,nn.Linear):
                q=state.pop(key+'.int8')
                s=state.pop(key+'.scale')
                state[key+'.weight']=q.float()*s[:,None]
                ops[key]=dynamic(q,s,state.get(key+'.bias'))
    else:require(rec['precision']=='float32','precision')
    net.load_state_dict(state)
    for key,m in ops.items():replace(net,key,m)
    return net.eval(),rec
