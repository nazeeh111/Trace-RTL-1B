"""Predict a joint program distribution from the unmodified obligations.

The first and second commands share a vocabulary but occupy different
positions. Map each possible single command to a vector using its *actual*
truth images under both control settings. Cross-attend to the observed
modes of the input. A bilinear readout can encode nonadditive choices and
can prefer the more expensive first edit. No completion engine is invoked
when computing these scores.
"""
from atlas_pairs import (Task,Relation,GATES,N,sha,raw,np,require,Path,Counter,time,
           cpu,json,argparse,resource,lru_cache,code as generator)
from author import (dense,Layer,nn,F,torch,store,read,quantized,dynamic,replace,
                   command_table,batch,Analyzer,code as policy)
import math


def code():return sha(Path(__file__).read_bytes()+(generator()+policy()).encode())


def images():
    spec=np.empty((N,64),np.float32)
    for i,g in enumerate(GATES):
        for x in range(64):
            bits=tuple(x>>j&1 for j in range(6))
            spec[i,x]=2*g.evaluate(bits)-1
    return torch.cat((command_table()[:N],torch.from_numpy(spec)),1)


class Policy(nn.Module):
    def __init__(self,width=64,layers=2,rank=32,mode='coupled'):
        super().__init__()
        require(width%4==0 and 16<=width<=256 and 8<=rank<=192 and 0<=layers<=6,'width')
        require(mode in ('coupled','additive','blind','marginal','symmetric'),'model')
        self.cfg=dict(width=width,layers=layers,rank=rank,mode=mode)
        self.mode=mode
        self.rank=rank
        self.register_buffer('table',images())
        self.query=dense(96,width,width)
        self.stem=dense(117,width,width)
        self.layers=nn.ModuleList(Layer(width) for _ in range(layers))
        self.normalize=nn.LayerNorm(width)
        self.key=nn.Linear(width,width)
        self.value=nn.Linear(width,width)
        self.input=nn.Linear(7,width)
        self.fuse=nn.Sequential(nn.Linear(4*width,width),nn.LayerNorm(width),nn.SiLU())
        self.embedding=nn.Embedding(N,width)
        self.cross=dense(width,width*2,4*rank+5)
        self.offset=nn.Parameter(torch.zeros(N,5))
        self.mask_bias=nn.Parameter(torch.tensor(1.))
        self.price_bias=nn.Parameter(torch.tensor(.45))

    def forward(self,modes,valid,history,info,legal):
        if self.mode=='blind':
            modes=torch.zeros_like(modes)
            valid=torch.ones_like(valid)
            info=torch.zeros_like(info)
        if self.mode=='marginal':modes=F.pad(modes[:,:,64:],(64,0))
        query=self.query(self.table)+self.embedding.weight*.3
        q=self.stem(modes)+self.input(info).unsqueeze(1)
        for layer in self.layers:q=layer(q,valid)
        q=self.normalize(q)
        attend=query@self.key(q).transpose(1,2)/math.sqrt(q.shape[2])
        w=attend.masked_fill(~valid[:,None,:],-10000.).softmax(-1)
        context=w@self.value(q)
        mean=(q*valid[:,:,None]).sum(1,keepdim=True)/valid.sum(1)[:,None,None]
        h=self.fuse(torch.cat((query.expand_as(context),context,query*context,
                                mean.expand_as(context)),2))
        x=self.cross(h)
        a,b,c,d=x[:,:,5:].chunk(4,dim=-1)
        u,v,m,k,s=(x[:,:,:5]+self.offset).unbind(-1)
        if self.mode=='additive':
            a=a*0
            c=c*0
        # Negative energy denotes a low charge, measured relative
        # to the immediately completed relation, in units of 3.
        g=(a@b.transpose(1,2))/math.sqrt(self.rank)
        cost=g+u[:,:,None]+v[:,None,:]+self.price_bias
        feasible=(c@d.transpose(1,2))/math.sqrt(self.rank)+m[:,:,None]+k[:,None,:]+self.mask_bias
        if self.mode=='symmetric':
            cost=.5*(cost+cost.transpose(1,2))
            feasible=.5*(feasible+feasible.transpose(1,2))
        return cost,feasible,s


    def scores(self,x):
        cost,keep,singles=self(*x)
        pair=cost-.65*F.logsigmoid(keep)
        # The first-step mask is analytic. It sees neither second-step
        # feasibility nor costs. Identical mask in every learned arm.
        pair=pair.masked_fill(~x[-1][:,:N,None],1.e4)
        return pair,singles.masked_fill(~x[-1][:,:N],1.e4)


def save(model,path,meta,int8=False):
    state={k:v.detach().contiguous() for k,v in model.state_dict().items()}
    if int8:
        for k,m in model.named_modules():
            if isinstance(m,nn.Linear):state[k+'.int8'],state[k+'.scale']=quantized(state.pop(k+'.weight'))
    return store(path,state,dict(engine=code(),kind='paired-gates',cfg=model.cfg,
                        meta=meta,precision='int8' if int8 else 'float32'))


def restore(path):
    info,state=read(path)
    require(info['kind']=='paired-gates' and info['engine']==code(),'weight format')
    model=Policy(**info['cfg'])
    require(all(torch.isfinite(t).all() for t in state.values()) and torch.equal(state['table'],images()),
               'corrupted weights')
    updates={}
    if info['precision']=='int8':
        for k,m in model.named_modules():
            if isinstance(m,nn.Linear):
                q,s=state.pop(k+'.int8'),state.pop(k+'.scale')
                state[k+'.weight']=q.float()*s[:,None]
                updates[k]=dynamic(q,s,state.get(k+'.bias'))
    else:require(info['precision']=='float32','precision')
    model.load_state_dict(state,strict=True)
    for k,m in updates.items():replace(model,k,m)
    return model.eval(),info

