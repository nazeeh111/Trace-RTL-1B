"""Learn per-gate cost and path sensitivities with circuit-level supervision.

No precomputed timing or selected library cut is needed to make a
prediction. The smooth longest path is differentiated exactly. The
unnormalized area sum gives circuits of any size a common unit.
"""
from join_costs import (Path,sha,raw,require,cpu,time,json,resource,sqlite3,Graph,np,
                        zlib,Counter,argparse,fold,code as source)
from pathgrad import Critical,DIM,torch,pack,fields,features,dataclass,code as kernel
from architect import nn,F,read,store,quantized,Quantized,replace
from collections import defaultdict
import random,math
HEADS=('proxy','rtl','padded','placed')


def code():return sha(Path(__file__).read_bytes()+(source()+kernel()).encode())


def aggregate(h,index,n):
    return h.new_zeros(n,h.shape[1]).index_add_(0,index,h)


class Circuit(nn.Module):
    def __init__(self,width=32,mode='path',tau=.012):
        super().__init__()
        require(mode in ('local','path','pool','message','count'),'unknown estimator')
        self.cfg=dict(width=width,mode=mode,tau=tau)
        self.emb=nn.Sequential(nn.Linear(DIM,width),nn.SiLU())
        self.combine=nn.Linear(width,width)
        if mode=='message':
            self.message=nn.Linear(width,width)
            self.project=nn.Linear(width,width)
        self.out=nn.Linear(width,2*len(HEADS))

    def forward(self,v,return_cost=False):
        x=v.x
        mode=self.cfg['mode']
        if mode in ('local','count'):
            x=x.clone()
            if mode=='count':
                x[:,1:8]=0
                x[:,10:]=0
            else:x[:,20:]=0
        h=self.emb(x)
        if mode=='message':
            parent=v.edges[:,:2].long()
            # Two-way connections, preserving reconvergent fanout. A
            # shared child gets one vote per pin even with multiple uses.
            links=parent.clamp_min(0)
            n=len(links)
            prev=h.index_select(0,links.reshape(-1)).view(n,2,-1)
            mask=parent[:,0:1]>=0
            left=prev.sum(1)*mask
            right=aggregate(h*mask,links[:,0],n)+aggregate(h*mask,links[:,1],n)
            h=h+F.silu(self.message(.5*left)+self.project(right/(1.+x[:,1:2])))
        h=h+F.silu(self.combine(h))
        b=len(v.ends)
        is_gate=1-x[:,:1]
        p,q=self.out(h).chunk(2,dim=-1)
        # The area of a primary input is zero pre-placement. Post padding
        # and repair may include a buffer attached to the same port.
        a=F.softplus(p)
        area=torch.cat((a[:,:2]*is_gate,a[:,2:]),dim=-1)
        total=aggregate(area,v.ids,b)
        if mode=='pool':
            sizes=aggregate(torch.ones_like(is_gate),v.ids,b)
            per_graph=aggregate(q,v.ids,b)/sizes
            delay=F.softplus(per_graph)*2.1
        else:
            d=F.softplus(q)*(.052*is_gate+.017)
            delay=Critical.apply(d,v,self.cfg['tau'])
        both=torch.stack((total,delay),dim=2)
        if return_cost:
            require(mode!='pool','unavailable')
            return both,area,d
        return both


def save(path,model,meta,compressed=False):
    state=model.state_dict()
    if compressed:
        for k,m in model.named_modules():
            if isinstance(m,nn.Linear):
                q,s=quantized(state.pop(k+'.weight'))
                state[k+'.q']=q
                state[k+'.scale']=s
    return store(path,state,dict(engine=code(),kind='path-delay',cfg=model.cfg,
                  training=meta,precision='int8' if compressed else 'float32'))


def load(path,precision='auto'):
    data,params=read(path)
    require(data['engine']==code() and data['kind']=='path-delay','incompatible network')
    model=Circuit(**data['cfg'])
    sub={}
    if data['precision']=='int8':
        require(precision in ('auto','int8','dequant'),'precision')
        for k,m in model.named_modules():
            if not isinstance(m,nn.Linear):continue
            q=params.pop(k+'.q')
            scale=params.pop(k+'.scale')
            require(q.dtype==torch.int8 and (scale>0).all() and torch.isfinite(scale).all(),'parameters')
            params[k+'.weight']=q.float()*scale[:,None]
            if precision!='dequant':sub[k]=Quantized(q,scale,params[k+'.bias'])
    else:require(data['precision']=='float32' and precision in ('auto','float'),'precision')
    require(all(torch.isfinite(t).all() for t in params.values()),'invalid parameters')
    model.load_state_dict(params,strict=True)
    for k,m in sub.items():replace(model,k,m)
    return model.eval(),data


@dataclass
class Point:
    h:str
    vectors:tuple
    observed:np.ndarray
    size:tuple


def decode(packed,h):
    payload=zlib.decompress(packed)
    require(sha(payload)==h,'logic mismatch')
    _,m,p,_,q,_=payload.split(b'\n',1)[0].split()
    require(0<int(m)<200000 and 0<int(q)<4096 and int(p)<=int(m),'dimensions')
    return Graph.load(payload,int(p),int(q))


def build(path,limit=4096,tags=('lab','place','arith','readout')):
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    db.execute('begin')
    allowed={t for t,config in db.execute('select tag,settings from list') if json.loads(config)[0]==source()}
    require(set(tags)<=allowed,'requested instruments absent or stale')
    # The joint table contains one record per graph. Restrict it to
    # deterministic source prefixes, independent of completion order.
    seen=sorted((i,tag,json.loads(rec)) for tag,i,rec in db.execute('select tag,idx,receipt from seen')
                if i<limit)
    require(set(tag for _,tag,_ in seen)<=set(tags),'unrequested measurement')
    observations=defaultdict(dict)
    for h,k,blob in db.execute('select h,signal,data from labels'):
        require(k in HEADS,'unexpected instrument')
        observations[h][k]=json.loads(blob)
    sig=[]
    series=defaultdict(list)
    stats=Counter()
    for idx,p,t,h,g in db.execute('select * from circuits where idx<? order by idx,h',(limit,)):
        require(t==fold(p),'partition mismatch')
        data=observations[h]
        if not data:continue
        sig.append((p,h,data))
        a=np.array([data.get(k,(-1.,-1.)) for k in HEADS],np.float32)
        graph=decode(g,h)
        x,e=features(graph)
        series[p].append(Point(h,(x.astype(np.float16),e),a,graph.score()))
        stats[t+'-graphs']+=1
        stats.update([t+'-'+k for k in data])
        stats['nodes']+=len(x)
    token=sha(raw([seen,sig]))
    db.close()
    return dict(series),token,dict(stats)


def batch(groups):
    flat=[pt for group in groups for pt in group]
    v=pack([t.vectors for t in flat])
    v.x=v.x.float()
    truth=torch.tensor(np.stack([pt.observed for pt in flat]))
    return v,truth


def score(model,graphs,head='rtl',cost=False):
    require(head in HEADS and graphs,'input')
    v=pack([features(g) for g in graphs])
    j=HEADS.index(head)
    if cost:
        with torch.enable_grad():
            v.x.requires_grad_(True)
            y,a,d=model(v,True)
            adj=torch.autograd.grad(y[:,j,1].sum(),d)[0]
            return y[:,j].detach().tolist(),a[:,j].detach(),d[:,j].detach(),adj[:,j].detach(),v
    with torch.no_grad():
        y=model(v)
        require(torch.isfinite(y).all(),'invalid delay')
        return y[:,j].tolist()

