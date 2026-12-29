"""Generate a fanout-wide substitution from the unmodified circuit.

One scorer for all sizes and instruction sets. Instruction and wire
indices are exchangeable. A wire first observes its old function and
its influence on all outputs at every opcode, then receives typed
messages in both directions. The decoder writes an operator and two
signed operands at an arbitrary gate. A separate head predicts which
instructions would become impossible even with new broadcast controls.
"""
from cone_data import (np,Path,sha,raw,Network,Instance,require,features,FEES,
         commands,WIRE,Counter,code as examples,bits)
from package import store,read,quantized,replace,dynamic
import torch
from torch import nn
import torch.nn.functional as F


def code():return sha(Path(__file__).read_bytes()+examples().encode())


def pack(rows,selected):
    structure=[]
    instructions=[]
    signals=[]
    edges=[]
    addresses=[]
    counts=[]
    modes=[]
    ids=[]
    ncontrol=0
    nodes=0
    for j,(row,indices) in enumerate(zip(rows,selected,strict=True)):
        v,m,x,e=row.input
        structure.append(v)
        instructions.append(m)
        signals.append(x.reshape(-1,x.shape[2]))
        modes.append(len(m))
        ids.append(np.tile(np.arange(ncontrol,ncontrol+len(m)),len(v)))
        ncontrol+=len(m)
        edges.append(e+np.array([nodes,nodes,0]))
        counts.extend([len(m)]*len(v))
        net=row.graph
        q=commands(net.q,len(net.rows))[indices]
        require(len(q) and not (q[:,4]!=0).any() and (q[:,1]!=2).all(),'decoder vocabulary')
        i,k,a,b=q[:,:4].T
        addresses.append(np.column_stack((nodes+3+net.q+i,k,nodes+(a>>1),a&1,
                         nodes+(b>>1),b&1,np.full(len(i),j))))
        nodes+=len(v)
    arrays=(np.concatenate(structure),np.concatenate(instructions),np.concatenate(signals),
         np.concatenate(ids),np.array(counts),np.array(modes),np.concatenate(edges),np.concatenate(addresses))
    return tuple(torch.from_numpy(a) for a in arrays)


def mlp(a,b,c):
    return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))


def reduce(v,idx,n):return v.new_zeros(n,v.shape[1]).index_add(0,idx,v)


class Pass(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.up=nn.Linear(w,w)
        self.down=nn.Linear(w,w)
        self.port=nn.Embedding(10,2*w)
        self.update=nn.Sequential(nn.Linear(3*w,w),nn.SiLU(),nn.Linear(w,w))
        self.scale=nn.LayerNorm(w)

    def forward(self,x,edge):
        lo,hi,k=edge.T
        a,b=self.port(k).chunk(2,-1)
        up=reduce(self.up(x)[lo]*a,hi,len(x))
        down=reduce(self.down(x)[hi]*b,lo,len(x))
        return self.scale(x+self.update(torch.cat([x,up,down],1)))


class Rewrite(nn.Module):
    def __init__(self,width=48,layers=3,inputs='full'):
        super().__init__()
        require(16<=width<=160 and 0<=layers<=8 and inputs in ('full','shape','blind','plain'),'architecture')
        self.cfg=dict(width=width,layers=layers,inputs=inputs)
        self.kind=inputs
        w=width
        self.pin=nn.Linear(21,w)
        self.opcode=mlp(77,w,w)
        self.observed=nn.Linear(28,w)
        self.mix=mlp(w,w,w)
        self.encode=nn.Sequential(nn.Linear(3*w,w),nn.LayerNorm(w))
        self.stack=nn.ModuleList(Pass(w) for _ in range(layers))
        self.literal=nn.Linear(w,2*w)
        self.action=nn.Embedding(4,w)
        self.merge=nn.Sequential(nn.Linear(5*w,2*w),nn.LayerNorm(2*w),nn.SiLU(),
                        nn.Linear(2*w,w),nn.SiLU())
        self.gain=nn.Linear(w,5)
        self.predict=nn.Linear(w,24)
        self.identity=nn.Linear(w,24)
        self.confidence=nn.Parameter(torch.tensor(.15))

    def forward(self,feat,context,signal,mode_id,counts,modes,edges,cmd):
        x=self.pin(feat)
        if self.kind in ('shape','blind'):context=context*0
        m=self.opcode(context)
        if self.kind=='plain':signal=F.pad(signal[:,:4],(0,24))
        if self.kind in ('shape','blind'):signal=signal*0
        local=self.mix(torch.tanh(self.observed(signal)+m[mode_id]))
        u=torch.segment_reduce(local,'mean',lengths=counts)
        v=torch.segment_reduce(local,'max',lengths=counts)
        z=self.encode(torch.cat([x,u,v],1))
        if self.kind!='blind':
            for h in self.stack:z=h(z,edges)
        hole,op,a,sa,b,sb,batch=cmd.T
        vectors=self.literal(z).view(len(z),2,-1)
        l=vectors[a,sa]
        r=vectors[b,sb]*(op!=WIRE).float()[:,None]
        pair=torch.cat([z[hole],self.action(op),l+r,l*r,(l-r).abs()],1)
        t=self.merge(pair)
        # Pull the task-specific instruction matrix once per graph,
        # then perform a dot product per (edit, instruction).
        maximum=int(modes.max())
        offset=modes.cumsum(0)-modes
        slot=torch.arange(maximum)
        take=offset[:,None]+slot
        usable=slot[None,:]<modes[:,None]
        table=self.identity(m)[take.clamp_max(len(m)-1)]
        miss=(self.predict(t)[:,None]*table[batch]).sum(2)/5.
        mask=usable[batch]
        risk=miss.sigmoid().masked_fill(~mask,0.).sum(1)
        logits,correct,local,future,impl=self.gain(t).unbind(1)
        return logits-self.confidence*risk,correct,local,future,impl,miss,mask


def save(path,net,metadata,int8=False):
    params=net.state_dict()
    if int8:
        for k,v in net.named_modules():
            if isinstance(v,nn.Linear):
                q,s=quantized(params.pop(k+'.weight'))
                params[k+'.q']=q
                params[k+'.scale']=s
    return store(path,params,dict(version=code(),kind='fanout-replacement',cfg=net.cfg,
                 precision='int8' if int8 else 'float32',training=metadata))


def load(path,precision='auto'):
    info,params=read(path)
    require(info['version']==code() and info['kind']=='fanout-replacement','decoder identity')
    net=Rewrite(**info['cfg'])
    updates={}
    if info['precision']=='int8':
        if precision=='auto':precision='row'
        require(precision in ('bytes','row','dynamic'),'int8 variant')
        for k,m in net.named_modules():
            if not isinstance(m,nn.Linear):continue
            q,s=params.pop(k+'.q'),params.pop(k+'.scale')
            require(q.dtype==torch.int8 and torch.isfinite(s).all() and (s>0).all(),'quantized')
            weight=q.float()*s[:,None]
            params[k+'.weight']=weight
            bias=params.get(k+'.bias')
            if precision=='dynamic':updates[k]=dynamic(q,s,bias)
            if precision=='row':updates[k]=Row(q,s,bias)
    else:require(info['precision']=='float32' and precision in ('auto','float'),'float variant')
    require(all(torch.isfinite(v).all() for v in params.values()),'invalid tensors')
    net.load_state_dict(params,strict=True)
    for k,m in updates.items():replace(net,k,m)
    return net.eval(),info


class Row(nn.Module):
    def __init__(self,q,s,b):
        super().__init__()
        self.register_buffer('q',q.contiguous())
        self.register_buffer('s',s)
        self.register_buffer('b',b)

    def forward(self,x):
        scale=x.abs().amax(-1,keepdim=True).clamp_min(1.e-9)/127
        y=(x/scale).round().clamp_(-127,127).to(torch.int8).reshape(-1,x.shape[-1]).contiguous()
        v=torch._int_mm(y,self.q.T) if hasattr(torch,'_int_mm') else y.int()@self.q.int().T
        return v.view(*x.shape[:-1],len(self.s)).float()*(scale*self.s)+self.b
