"""Write two gates and a carry representation by speculative execution.

The embedding of an ordered pair is computed in the semantics of the
*particular* given program. The network sees the relaxed images, working
set of opcodes and hypothetical incompatible supports. It does not see
a circuit implementation, a joint witness, or a cell mapping. A second
distribution learns from interventions made by the training solver.
"""
from branchset import (Task,Relation,Counter,sha,raw,style,library,cpu,np,require,Path,
             db_open,zlib,time,resource,json,argparse,random,composition,position,path,
             N,base64,cases,recover,lru_cache,GATES,grammar,fetch,predict,controls,
             dataset,tokens,Example,discretize,arguments,math,code as dataset_code)
from coupled import (images,dense,nn,F,torch,store,read,quantized,dynamic,replace,code as vocab)
from audit import write


def code():return sha(Path(__file__).read_bytes()+(dataset_code()+vocab()).encode())


@lru_cache(None)
def commands():
    return torch.cat((images(),torch.zeros(1,96)),0)


def bits(a):
    return ((a[:,:,None]>>np.arange(16,dtype=np.uint16))&1).reshape(len(a),48)


def pack(rows):
    lens=[len(t.indices) for t in rows]
    modes=np.concatenate([t.x for t in rows])
    owners=np.repeat(np.arange(len(rows)),lens)
    ids=np.concatenate([t.indices for t in rows])
    seq=grammar()[ids].astype(np.int64)
    support=np.concatenate([bits(t.costs[:,4:7].astype(np.uint16)) for t in rows])
    summary=np.concatenate([t.costs for t in rows]).astype(np.float32)
    fee=summary[:,0]/3.
    table=np.concatenate((support,summary[:,:4]/21,summary[:,7:8]/14),1)
    losses=[]
    moments=[]
    left=[]
    right=[]
    offset=0
    f=0
    for r,n in zip(rows,lens,strict=True):
        k=len(r.x)
        losses.append(bits(r.masks.transpose(0,2,1).reshape(n*k,3)))
        moments.append(r.moments.reshape(n*k,5))
        left.append(np.tile(np.arange(k)+offset,n))
        right.append(np.repeat(np.arange(n)+f,k))
        f+=n
        offset+=k
    state=np.column_stack((np.concatenate(losses),np.concatenate(moments)/255.)).astype(np.float32)
    return tuple(map(torch.from_numpy,(modes,np.stack([t.global_ for t in rows]),table,state,fee,seq,
                 np.concatenate(left),np.concatenate(right),owners)))


class Conditional(nn.Module):
    def __init__(self,d=48,method='full'):
        super().__init__()
        require(12<=d<=160 and method in ('full','actions','local','oblivious','marginal'),'network')
        self.cfg=dict(d=d,method=method)
        self.method=method
        self.register_buffer('vocab',commands().clone())
        self.symbol=dense(69,d,d)
        self.global_=nn.Linear(13,d)
        self.command=dense(192,d,d)
        self.masks=nn.Linear(53,d)
        self.prices=nn.Linear(53,d)
        self.interact=nn.Linear(d,d)
        self.join=nn.Sequential(nn.Linear(d*5,d*2),nn.LayerNorm(d*2),nn.SiLU(),nn.Linear(d*2,d),nn.SiLU())
        self.cost=nn.Linear(d,1)
        self.map=nn.Linear(d,2)
        self.beta=nn.Parameter(torch.tensor(.45))

    def forward(self,modes,info,prices,state,floor,seq,l,r,ids):
        if self.method=='actions':
            state=state*0
            prices=prices*0
            floor=floor*0
        if self.method=='oblivious':
            modes=modes*0
            state=state*0
            info=info*0
            prices=prices*0
            floor=floor*0
        if self.method=='marginal':modes=F.pad(modes[:,64:],(64,0))
        g=self.global_(info)[ids]
        a=self.command(self.vocab[seq].flatten(1))
        u=self.prices(prices)
        s=self.symbol(modes)[l]+self.masks(state)
        h=self.interact(F.silu(s+u[r]))
        # Pool jointly across every mode demanding a common support.
        count=torch.bincount(r,minlength=len(ids))
        mean=torch.segment_reduce(h,'mean',lengths=count)
        peak=torch.segment_reduce(h,'max',lengths=count)
        hidden=self.join(torch.cat((g,a,u,mean,peak),1))
        adjust=self.cost(hidden).flatten()
        bill=floor+adjust
        correction,late=self.map(hidden).unbind(1)
        predicted=self.beta*bill+correction
        if self.method=='local':predicted=bill
        return bill,predicted,late


def save(net,file,config,q=False):
    w={k:v.detach().contiguous() for k,v in net.state_dict().items()}
    if q:
        for k,v in net.named_modules():
            if isinstance(v,nn.Linear):
                w[k+'.int8'],w[k+'.scale']=quantized(w.pop(k+'.weight'))
    return store(file,w,dict(kind='obligation-pair',cfg=net.cfg,code=code(),meta=config,
                 precision='int8' if q else 'float32'))


def load(file):
    meta,w=read(file)
    require(meta['kind']=='obligation-pair' and meta['code']==code(),'unsupported generator')
    net=Conditional(**meta['cfg'])
    require(torch.equal(w['vocab'],commands()) and all(torch.isfinite(v).all() for v in w.values()),'values')
    mods={}
    if meta['precision']=='int8':
        for k,v in net.named_modules():
            if isinstance(v,nn.Linear):
                u=w.pop(k+'.int8')
                scale=w.pop(k+'.scale')
                w[k+'.weight']=u.float()*scale[:,None]
                mods[k]=dynamic(u,scale,w.get(k+'.bias'))
    else:require(meta['precision']=='float32','format')
    net.load_state_dict(w)
    for k,v in mods.items():replace(net,k,v)
    return net.eval(),meta
