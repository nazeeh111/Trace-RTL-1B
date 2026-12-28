"""Neural synthesis of ternary wires by contrasting pairs of executions.

No fixed vocabulary of codes or mode labels. The network propagates
messages on the relation between two histories, with the same or two
different next symbols. A bit is predicted from the pairs it separates,
the pairs it keeps together and a local truth descriptor. A deterministic
cover step discharges any pair not distinguished by confident bits.
"""
from projection import (NODE,EDGE,PRED,Path,sha,raw,require,ints,np,new_queries,
                        code as representation,Counter,time,lru_cache)
from relational import (legal,remaining,separates_pairs,full,construct,tuples,math)
from negotiation import (nn,torch,F,long,add,softmax,store,read,dynamic,replace,quantized)


def code():
    return sha(Path(__file__).read_bytes()+representation().encode()+
               (Path(__file__).parents[1]/'cascade/negotiation.py').read_bytes()+
               (Path(__file__).parents[2]/'forge/recover/package.py').read_bytes())


def sizes(rows,k):return np.array([len(r[k]) for r in rows])
def cat(rows,k):return torch.from_numpy(np.concatenate([r[k] for r in rows]))


def shifted(rows,k,base):
    lengths=sizes(rows,base)
    return long(np.concatenate([r[k]+start for r,start in zip(rows,lengths.cumsum()-lengths,strict=True)]))


class Inputs:
    def __init__(self,rows):
        self.x=cat(rows,'x')
        self.ed=cat(rows,'edge')
        self.b=cat(rows,'tests')
        self.source=shifted(rows,'src','x')
        self.dest=shifted(rows,'dst','x')
        self.cuts=shifted(rows,'at','state')
        self.n=len(self.x)
        self.w=len(self.b)
        self.p=int(sizes(rows,'state').sum())
        self.left=torch.bincount(self.source,minlength=self.n).float().clamp_min(1.)[:,None]
        self.right=torch.bincount(self.dest,minlength=self.n).float().clamp_min(1.)[:,None]
        self.from_node=shifted(rows,'nodes','x')
        self.into_bit=2*shifted(rows,'wire','tests')+cat(rows,'sign').long()
        self.amount=torch.bincount(self.into_bit,minlength=2*self.w).float()
        self.major=self.amount.clamp_min(1.)[:,None]
        self.meta=self.amount.view(-1,2).log1p()/3.
        # A prior on the minimum number of bits. Only intrinsic state
        # counts enter. The number of queries is intentionally ignored.
        m=self.b[:,0]*8.
        self.prior=(.35-.78*(m-2.)-.7*(1.-self.b[:,6])).clamp_min(-6.)


class Propagate(nn.Module):
    def __init__(self,width):
        super().__init__()
        d=width//2
        self.child=nn.Linear(width,d)
        self.parent=nn.Linear(width,d)
        self.controls=nn.Sequential(nn.Linear(EDGE,d),nn.SiLU(),nn.Linear(d,2*d))
        self.mlp=nn.Sequential(nn.Linear(width+d*2,width),nn.SiLU(),nn.Linear(width,width))
        self.norm=nn.LayerNorm(width)

    def forward(self,x,data,direction):
        s,t=data.source,data.dest
        a,b=self.controls(data.ed).sigmoid().chunk(2,dim=1)
        forward=add(self.parent(x)[s]*a,t,data.n)/data.right
        backward=add(self.child(x)[t]*b,s,data.n)/data.left
        if direction=='incoming':backward=backward*0.
        if direction=='outgoing':forward=forward*0.
        return self.norm(x+self.mlp(torch.cat([x,forward,backward],1)))


class Policy(nn.Module):
    def __init__(self,width=40,layers=2,view='both'):
        super().__init__()
        require(12<=width<=160 and 1<=layers<=8 and
            view in ('both','local','incoming','outgoing','pairs'),'policy architecture')
        self.config=dict(width=width,layers=layers,view=view)
        self.view=view
        self.initial=nn.Sequential(nn.Linear(NODE,width),nn.SiLU(),nn.Linear(width,width),nn.LayerNorm(width))
        self.blocks=nn.ModuleList(Propagate(width) for _ in range(layers))
        self.readout=nn.Linear(width,width//2)
        self.score=nn.Sequential(nn.Linear(PRED+2+2*(width//2),width),nn.SiLU(),nn.Linear(width,width),
                                 nn.SiLU(),nn.Linear(width,1))

    def forward(self,data):
        x=self.initial(data.x)
        for block in self.blocks:x=block(x,data,self.view)
        summary=add(self.readout(x)[data.from_node],data.into_bit,2*data.w)/data.major
        summary=summary.view(data.w,-1)
        if self.view=='local':summary=summary*0.
        info=data.b if self.view!='pairs' else data.b*0.
        return self.score(torch.cat([info,data.meta,summary],1)).flatten()+data.prior


def generate(m,terms,logits,offset=0.,power=.0,extra=1):
    if m<=2:return full(m)
    require(len(terms)==len(logits) and np.isfinite(logits).all(),'missing predictions')
    scores=np.asarray(logits,dtype=np.float64)
    need=(1<<(m*(m-1)//2))-1
    best=np.argsort(-scores,kind='stable')
    selected=[]
    covered=0
    for j in best:
        if scores[j]<=offset or len(selected)>=m:break
        hit=separates_pairs(m,terms[j])
        if not hit&need:
            if covered>=extra:continue
            covered+=1
        selected.append(terms[j])
        need&=~hit
    while need:
        prefer=None
        for j in best:
            hit=need&separates_pairs(m,terms[j])
            if not hit:continue
            choice=(-scores[j]-power*math.log(hit.bit_count()),int(j),hit)
            if prefer is None or choice<prefer:prefer=choice
            if not power:break
        require(prefer is not None,'unfulfilled obligation')
        _,idx,hit=prefer
        need^=hit
        selected.append(terms[idx])
    out=tuple(sorted(selected))
    require(legal(m,out),'non-disjoint codes')
    return out


def infer(net,c,partial=True):
    graph=new_queries(c,partial)
    with torch.inference_mode():z=net(Inputs([graph])).numpy().astype(np.float64)
    return graph,z


def layers(graph,z):
    require(len(z)==len(graph['words']),'wrong output length')
    words=tuple(map(tuple,graph['words'].tolist()))
    off=graph['offset']
    for i,m in enumerate(graph['state']):
        start=off[i-1] if i else 0
        end=off[i]
        require(start<=end and (m==1 or end>start),'malformed signal window')
        yield int(m),words[start:end],z[start:end]


def direct(c,net,effort=1,partial=True,power=0.,offset=0.):
    start=time.process_time()
    record,z=infer(net,c,partial)
    program=tuple(generate(m,w,v,offset,power) for m,w,v in layers(record,z))
    g,r=construct(c,program,effort)
    return g,dict(program=program,result=r,cpu=time.process_time()-start,queries=len(z))


def export(model,path,meta,quantize=False):
    weights={k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()}
    if quantize:
        for k,module in model.named_modules():
            if isinstance(module,nn.Linear):
                weights[k+'.int8'],weights[k+'.scale']=quantized(weights.pop(k+'.weight'))
    return store(path,weights,dict(kind='partial-state-codes',version=code(),config=model.config,
                        precision='int8' if quantize else 'float32',meta=meta))


def restore(path):
    doc,tensors=read(path)
    require(doc['kind']=='partial-state-codes' and doc['version']==code(),'incompatible checkpoint')
    model=Policy(**doc['config'])
    quant={}
    if doc['precision']=='int8':
        for name,layer in model.named_modules():
            if not isinstance(layer,nn.Linear):continue
            q=tensors.pop(name+'.int8')
            scale=tensors.pop(name+'.scale')
            quant[name]=dynamic(q,scale,tensors.get(name+'.bias'))
            tensors[name+'.weight']=q.float()*scale[:,None]
    else:require(doc['precision']=='float32','unrecognized precision')
    model.load_state_dict(tensors)
    for k,v in quant.items():replace(model,k,v)
    return model.eval(),doc
