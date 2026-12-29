"""Residual prediction with a set of potential high-load drivers.

A frozen graph model estimates absolute area and path delay. A second
head attends over possible drivers and estimates a multiplicative error,
conditional spread, and the sum of loaded gate delays on the critical path.
The same unmapped inputs are available to all heads. All measurements,
including partial path supervision, are optional only at inference.
"""
from drivers import (Path,sha,raw,cpu,resource,torch,nn,F,read,store,replace,Quantized,
      quantized,monotonic,np,json,zlib,Counter,math,defaultdict,load,summarize,
      signature,unpack,readonly,require,HEADS,fold,source,argparse,code as features)
from dataclasses import dataclass

HEAD=('proxy','rtl','placed')


def code():return sha(Path(__file__).read_bytes()+features().encode())


@dataclass(frozen=True)
class Item:
    graph:str
    data:tuple
    target:np.ndarray
    extra:np.ndarray


def dataset(cache,inputs,limit):
    """Merge equal graph labels and keep entire parent functions together."""
    d=readonly(cache)
    cfg=json.loads(d.execute("select config from meta where id='set'").fetchone()[0])
    require(cfg['code']==features(),'stale inputs')
    points=defaultdict(dict)
    physical={}
    for path in inputs:
        q=readonly(path)
        require(all(json.loads(b)[0]==source() for b, in q.execute('select settings from list')),
                'version')
        for h,k,blob in q.execute('select h,signal,data from labels'):
            if k not in HEAD:continue
            m=json.loads(blob)
            require(k not in points[h] or m==points[h][k],'conflicting prices')
            points[h][k]=m
        names={r for r, in q.execute('select name from sqlite_master')}
        if 'delays' in names:
            for h,detail in q.execute('select h,info from delays'):
                v=json.loads(detail)
                require(h not in physical and h in points and 'rtl' in points[h] and
                      abs(v['delay']+.2-points[h]['rtl'][1])<.0002,'path calibration')
                physical[h]=[v['heavy'],v['peak'],v['pins']/32.]
        q.close()
    z=Counter()
    seen=[]
    groups=defaultdict(list)
    allowed=set()
    for h,p,tag,sig,b in d.execute('select * from data order by p,tag,h'):
        if p not in allowed and len(allowed)>=limit:continue
        allowed.add(p)
        if h not in points:continue
        vals=points[h]
        x=unpack(b)
        require(signature(x)==sig and len(x[0])==cfg['count'],'corrupt features')
        channel='motion' if tag=='move' else 'word'
        y=np.array([vals.get(k,[-1.,-1.]) for k in HEAD],np.float32)
        path=physical.get(h,[-1.]*3)
        groups[p,channel].append(Item(h,tuple(x),y,np.array(path,np.float32)))
        seen.append((p,channel,h,sig,vals,path))
        prefix=fold(p)+'-'+channel+'-'
        z.update([prefix+k for k in vals])
        if h in physical:z.update([prefix+'path'])
    cfg.update(identity=sha(raw(seen)),points=len(seen),parents=len(allowed),counts=dict(z))
    d.close()
    require(all(len(g)>0 for g in groups.values()) and seen,'empty set')
    return cfg,dict(groups)


def tensors(rows):
    x,z,b=map(np.stack,zip(*rows,strict=True))
    return tuple(torch.from_numpy(t) for t in (x,z,b))


def batch(parts):
    flat=[v for group in parts for v in group]
    y=torch.from_numpy(np.stack([v.target for v in flat]))
    q=torch.from_numpy(np.stack([v.extra for v in flat]))
    return tensors([v.data for v in flat]),y,q,[len(g) for g in parts]


class Exposure(nn.Module):
    def __init__(self,local,global_,width=48,mode='driver'):
        super().__init__()
        require(mode in ('driver','count','global','average'),'mode')
        self.cfg=dict(local=local,global_=global_,width=width,mode=mode)
        self.mode=mode
        for k,n in [('driver',local),('context',global_)]:
            self.register_buffer(k+'_mean',torch.zeros(n))
            self.register_buffer(k+'_scale',torch.ones(n))
        self.token=nn.Sequential(nn.Linear(local,width),nn.SiLU(),nn.Linear(width,width))
        self.context=nn.Linear(global_,width)
        self.gates=nn.Linear(width,2)
        self.output=nn.Sequential(nn.Linear(3*width,width),nn.SiLU(),nn.Linear(width,12))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def normalize(self,x,z):
        for k,w in [('driver',x.flatten(0,1)),('context',z)]:
            getattr(self,k+'_mean').copy_(w.mean(0))
            getattr(self,k+'_scale').copy_(w.std(0,unbiased=False).clamp_min(.04))

    def forward(self,x,z,b):
        x=((x-self.driver_mean)/self.driver_scale).clamp(-6,6)
        z=((z-self.context_mean)/self.context_scale).clamp(-6,6)
        if self.mode=='global':x=x*0
        elif self.mode=='count':
            x=x*0
            z=z.clone()
            z[:,5:-6]=0.
        h=self.context(z)
        t=F.silu(self.token(x)+h[:,None,:])
        g=self.gates(t)
        if self.mode=='average':g=g*0
        att=torch.softmax(g,1)
        pooled=torch.bmm(att.transpose(1,2),t).flatten(1)
        logits=self.output(torch.cat([h,pooled],1))
        correction=logits[:,:6].reshape(-1,3,2).clamp(-6.,6.)
        estimate=b*torch.exp(correction*b.new_tensor([.05,.12]))
        # Delay noise is a positive scale, in nanoseconds.
        spread=.015+.16*F.softplus(logits[:,6:9])
        extra=F.softplus(logits[:,9:12])
        return estimate,spread,extra,att


def export(path,net,report,compressed=False):
    state=net.state_dict()
    if compressed:
        for k,m in net.named_modules():
            if not isinstance(m,nn.Linear):continue
            q,s=quantized(state.pop(k+'.weight'))
            state[k+'.q']=q
            state[k+'.scale']=s
    return store(path,state,dict(engine=code(),kind='driver-exposure',cfg=net.cfg,training=report,
                     precision='int8' if compressed else 'float32'))


def restore(path):
    m,state=read(path)
    require(m['engine']==code() and m['kind']=='driver-exposure','incompatible estimator')
    net=Exposure(**m['cfg'])
    if m['precision']=='int8':
        for k,layer in list(net.named_modules()):
            if not isinstance(layer,nn.Linear):continue
            q,s=state.pop(k+'.q'),state.pop(k+'.scale')
            require(q.dtype==torch.int8 and torch.isfinite(s).all() and (s>0).all(),'weight')
            replace(net,k,Quantized(q,s,state.pop(k+'.bias')))
            state.update({k+'.'+n:t for n,t in net.get_submodule(k).state_dict().items()})
    else:require(m['precision']=='float32','weight format')
    require(all(torch.isfinite(t).all() for t in state.values()),'weight value')
    net.load_state_dict(state,strict=True)
    return net.eval(),m
