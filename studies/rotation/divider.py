"""Learn to construct the two sides of a masked switching network.

At level j choose whether the distance 2^j belongs to the input side
or output side. The representation is a translated spectrum of care
sets. Value targets at a node are obtained by minimizing over the
unassigned distances. The policy sees only the two children whenever
it chooses a side. Exact minimization is an explicit classical rival.
"""
from spectrum import (Path,settings,header,base64,config,load,fetch,raw,sha,
        Counter,np,resource,time,cpu,require,json,db_open,phase,argparse,
        code as signal)
from observe import setup
from gauge import torch,nn,F,store,read,quantized,dynamic,replace
from audit import write
from dataclasses import dataclass
import math,random


def code():return sha(Path(__file__).read_bytes()+signal().encode())


class Layer(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.block=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h*2),nn.SiLU(),nn.Linear(h*2,h))

    def forward(self,x):return x+self.block(x)


class Writer(nn.Module):
    def __init__(self,h=64,layers=2,view='full'):
        super().__init__()
        self.cfg=dict(h=h,layers=layers,view=view)
        self.view=view
        # Each frequency has the same role at a different scale.
        self.band=nn.Sequential(nn.Linear(10,24),nn.SiLU(),nn.Linear(24,12))
        self.join=nn.Linear(34+96,h)
        self.layers=nn.Sequential(*[Layer(h) for _ in range(layers)])
        self.stop=nn.Linear(h,1)
        self.layout=nn.Linear(h,2)
        self.horizon=nn.Sequential(nn.Linear(h+3,h),nn.SiLU(),nn.Linear(h,1))

    def encode(self,x):
        token=x[:,:34]
        bands=x[:,34:].reshape(len(x),8,10)
        if self.view=='position':
            token=torch.cat((token[:,:1],torch.zeros_like(token[:,1:8]),
                 token[:,8:11],torch.zeros_like(token[:,11:13]),
                 token[:,13:].reshape(len(x),7,3)[:,:,:2].flatten(1),
                 torch.zeros_like(token[:,:7])),1)
            bands=torch.zeros_like(bands)
        elif self.view=='no-phase':
            # Only total spectral energy is left. Alignment disappears.
            bands=torch.cat((bands[:,:,:1],torch.zeros_like(bands[:,:,1:])),2)
        elif self.view=='local':
            bands=torch.zeros_like(bands)
        elif self.view=='no-location':
            token=torch.cat((token[:,:8],torch.zeros_like(token[:,8:])),1)
        y=self.band(bands).flatten(1)
        return self.layers(self.join(torch.cat([token,y],1)))

    def forward(self,x):
        hidden=self.encode(x)
        now=self.stop(hidden)
        mapped=self.layout(hidden)
        return torch.cat((now,now+mapped[:,0:1],mapped[:,1:2]),1),hidden

    def future(self,h,x,k,j):
        require(0<j<=k,'decision')
        if j==k:return x
        budget=h.new_tensor([j/k,1.-j/k,(k-j)/6.]).expand(len(h),3)
        option=self.horizon(torch.cat((h,budget),1))
        return x-F.softplus(option)


@dataclass
class Group:
    x:object
    scores:object
    measured:object
    labels:object
    identities:list


def dataset(a):
    b=load(a.book)
    cfg=config(b)
    table=db_open(a.prices)
    src=db_open(a.signals)
    require(header(src)==settings(cfg) and header(table)==cfg,'data pipeline')
    db=None
    if a.measured:
        db=db_open(a.feedback)
        require(header(db)==setup(cfg),'technology')
    batches=[]
    ids=[]
    stats={}
    for part,num in [('train',a.train),('selection',a.valid)]:
        rows={}
        counts=Counter()
        used=[]
        for i,r in enumerate(b['parts'][part][:num]):
            key=r['digest'],part,i
            q=fetch(table,key)
            v=fetch(src,key)
            require(q and v and q['parent']==v['parent']==key[0] and
                sha(raw(q['data']))==q['seal']==v['teacher'],'price provenance')
            bits=base64.b64decode(v['features'],validate=True)
            require(sha(bits)==v['content'],'feature identity')
            m=r['width']
            x=np.frombuffer(bits,'<f2').reshape(m,114).astype(np.float32)
            z=np.array(q['data']['forward'],np.float32)[:,0]
            target=np.zeros((m,2),np.float32)
            mask=np.zeros(m,bool)
            if db and part=='train' and i<a.measured:
                u=fetch(db,key)
                require(u and u['parent']==key[0] and u['teacher']==q['seal'] and
                         sha(raw(u['plans']))==u['seal'],'measurement '+str(i))
                for k,vv in u['plans'].items():
                    observation=u['prices'][vv['graph']]
                    if 'area' in observation:
                        target[int(k),:]=observation['area'],2.-observation['slack']
                        mask[int(k)]=True
            used.append([*key,q['seal'],v['content'],sha(target.tobytes())])
            if a.method=='shuffled' and part=='train':
                perm=list(range(m))
                random.Random(str(a.seed)+key[0]).shuffle(perm)
                z,mask,target=z[perm],mask[perm],target[perm]
            counts.update(parents=1,states=m,hardware=int(mask.sum()))
            rows.setdefault(m,[]).append((x,z,mask,target,key[0]))
        require(len(used)==num,'population')
        ids.append(used)
        stats[part]=dict(counts)
        batches.append({m:Group(*(torch.from_numpy(np.stack(j)) for j in list(zip(*l))[:4]),
                         [row[-1] for row in l]) for m,l in rows.items()})
    return *batches,stats,sha(raw(ids))


def save(model,file,info,q8):
    state={k:v.detach().contiguous() for k,v in model.state_dict().items()}
    if q8:
        for k,v in model.named_modules():
            if isinstance(v,nn.Linear):
                state[k+'.int8'],state[k+'.scale']=quantized(state.pop(k+'.weight'))
    return store(file,state,dict(engine=code(),kind='shift-allocator',config=model.cfg,meta=info,
                                 precision='int8' if q8 else 'float32'))


def restore(file):
    meta,state=read(file)
    require(meta['engine']==code() and meta['kind']=='shift-allocator','model')
    cfg=meta['config']
    require(4<=cfg['h']<=512 and 0<=cfg['layers']<=10 and cfg['view'] in
           ('full','local','no-location','no-phase','position'),'model size')
    model=Writer(**cfg)
    adapters={}
    if meta['precision']=='int8':
        for k,v in model.named_modules():
            if not isinstance(v,nn.Linear):continue
            q=state.pop(k+'.int8')
            scale=state.pop(k+'.scale')
            adapters[k]=dynamic(q,scale,state.get(k+'.bias'))
            state[k+'.weight']=q.float()*scale[:,None]
    else:require(meta['precision']=='float32','precision')
    model.load_state_dict(state)
    for k,v in adapters.items():replace(model,k,v)
    return model.eval(),meta

