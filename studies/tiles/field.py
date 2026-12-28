"""A neural solver on a factor graph of admissible circuit expressions.

The state and hidden function are shared variables within each row.
Each instruction has one categorical variable for its response. The
factors exclude incorrect local circuits before normalization. The
assembled distribution can be evaluated exactly without any samples.
"""
from multilinear import (torch,np,nn,F,itertools,cpu,marginal,expectation,weights,
                     Path,sha,raw,require,library,lru_cache,code as algebra)
from basis import (Relation,STYLES,SHAPES,WIRES,low,instructions,semantic,variable,
              assign,random,math)
from gauge import inputs,store,read,quantized,dynamic,replace


def code():return sha(Path(__file__).read_bytes()+algebra().encode())


def domains(r,shape):
    a=np.zeros((r.n,64,3),np.uint16)
    for i,alternatives in enumerate(r.spec):
        for j,rows in enumerate(alternatives):
            if not all(rows):continue
            for k,wire in enumerate(shape):
                a[i,j*16:(j+1)*16,k]=[instructions(rows[k],wire,h) for h in range(16)]
    return a


def design(values,width,rel,shape):
    x=inputs(values,width)[[values.index(t) for t in rel.rules],0]
    spec=np.zeros(12,np.float32)
    spec[STYLES.index(rel.style)]=1.
    for i,q in enumerate(shape):spec[3+3*i+q]=1.
    return np.concatenate((x,np.broadcast_to(spec,(len(x),12))),axis=1)


def factor(mask):
    support=((mask[...,None]>>torch.arange(16))&1).float()
    active=support.sum(-1).gt(0).all(-1)
    require(active.any(-1).all().item(),'unsatisfiable wiring')
    return support,active


def free(logits,allowed,temperature=1.):
    # Mode logits for state alternatives, H, and three local instructions.
    # Every marginal is obtained by exact variable elimination in the
    # small star centered on (state, H). No independence is assumed
    # between the three response columns inside a mode.
    b,n,_=logits.shape
    masks,active=allowed
    t=(logits/temperature).clamp(-16.,16.)
    choice=t[:,:,:4]
    values=t[:,:,4:].view(b,n,4,16)
    p=values[:,:,1:].softmax(-1)
    z=(masks*p.unsqueeze(2)).sum(-1).clamp_min(1.e-20)
    joint=(choice[:,:,:,None]+values[:,:,0,None]).reshape(b,n,64)
    joint=(joint+z.log().sum(-1)).masked_fill(~active,-1.e6)
    prob=joint.softmax(-1)
    h=prob.view(b,n,4,16).sum(2)
    cols=p*((prob[...,None]/z)[...,None]*masks).sum(2)
    return torch.cat((h[:,:,None],cols),2).transpose(1,2),prob


def differences(p):
    # Exact expected cost conditional on every possible response, in
    # units of the catalogue. Treat it as an observation for the next
    # iteration. No differentiation through previous pricing calls.
    with torch.no_grad():
        v=marginal(p)
        return v-(v*p).sum(-1,keepdim=True)


def flatten(p):return p.transpose(1,2).flatten(-2)


def local(p,active):
    z=flatten(p)
    n=z.size(1)
    return torch.cat([z,z.mean(1,keepdim=True).expand_as(z),
                      active.float().view(len(z),n,4,16).mean(-1)],-1)


class Message(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm=nn.LayerNorm(d)
        self.write=nn.Sequential(nn.Linear(d*3,d*2),nn.SiLU(),nn.Linear(d*2,d))

    def forward(self,x):
        y=self.norm(x)
        return x+.5*self.write(torch.cat((y,y.mean(1,keepdim=True).expand_as(y),
                                            y.amax(1,keepdim=True).expand_as(y)),-1))


class Solver(nn.Module):
    def __init__(self,width=96,depth=3,rounds=2):
        super().__init__()
        self.config=dict(width=width,depth=depth,rounds=rounds)
        self.rounds=rounds
        self.start=nn.Sequential(nn.Linear(68+132,width),nn.SiLU(),
             *(Message(width) for _ in range(depth)),nn.LayerNorm(width))
        self.initial=nn.Linear(width,68)
        self.update=nn.Sequential(nn.Linear(132+64+width,width),nn.SiLU(),
                                  Message(width),nn.LayerNorm(width))
        self.score=nn.Linear(width,68)
        self.steps=nn.Linear(width,4)

    def forward(self,x,allowed,temperature=1.,history=False):
        origin,_=free(torch.zeros_like(x),allowed)
        z=self.start(torch.cat((x,local(origin,allowed[1])),2))
        logits=self.initial(z)
        path=[]
        for _ in range(self.rounds):
            p,_=free(logits,allowed,temperature)
            if history:path.append(p)
            diff=differences(p)
            state=self.update(torch.cat((z,local(p,allowed[1]),flatten(diff)*.25),-1))
            gain=F.softplus(self.steps(state))*.55
            logits=logits+.55*self.score(state)-F.pad(flatten(gain.transpose(1,2)[...,None]*diff),(4,0))
        p,pr=free(logits,allowed,temperature)
        return logits,p,pr,path


def fixed(x,allowed,rounds=2,rate=.4):
    t=torch.zeros_like(x)
    for _ in range(rounds):
        p,_=free(t,allowed)
        t=t-rate*F.pad(flatten(differences(p)),(4,0))
    p,q=free(t,allowed)
    return t,p,q,[]


def write_model(net,path,meta,quant=False):
    state={k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()}
    if quant:
        for k,layer in net.named_modules():
            if isinstance(layer,nn.Linear):
                q,s=quantized(state.pop(k+'.weight'))
                state[k+'.int8']=q
                state[k+'.scale']=s
    return store(path,state,dict(kind='mode-factor',version=code(),config=net.config,
                               precision='int8' if quant else 'float32',meta=meta))


def read_model(path):
    data,w=read(path)
    require(data['kind']=='mode-factor' and data['version']==code(),'wrong checkpoint')
    model=Solver(**data['config'])
    ops={}
    if data['precision']=='int8':
        for k,layer in model.named_modules():
            if isinstance(layer,nn.Linear):
                q=w.pop(k+'.int8')
                s=w.pop(k+'.scale')
                ops[k]=dynamic(q,s,w.get(k+'.bias'))
                w[k+'.weight']=q.float()*s[:,None]
    else:require(data['precision']=='float32','format')
    model.load_state_dict(w)
    for k,layer in ops.items():replace(model,k,layer)
    return model.eval(),data
