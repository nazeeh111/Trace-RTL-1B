"""Transfer a conditional circuit Transformer's hidden movement to a new gate.

The action table is indexed by unordered pairs of signals. Signed literals
are the vertices. An AND touches two signed literals and an XOR touches
both polarities of both signals. The head is equivariant to operand names.
"""
from latent_cache import (CHANNELS,version,Path,digest,sha,columns,STEMS,observe,compress,torch,np,Counter)
from repair import observed,WIDTH,distance,encode,address,PURE,nn,read,quantize_model
from operand import indices,Empty

KIND='literal-displacement-v1'
def signature():
    return digest(Path(__file__).read_bytes()+version().encode()+Path(__file__).with_name('repair.py').read_bytes())

class Relay(nn.Module):
    def __init__(self,width=20,method='delta'):
        super().__init__()
        if method not in ('delta','shared','pure','hide','blind','output') or not 8<=width<=80:
            raise ValueError('configuration')
        self.method=method
        self.register_buffer('center',torch.zeros(WIDTH))
        self.register_buffer('scale',torch.ones(WIDTH))
        self.state=nn.Sequential(nn.Linear(CHANNELS*2+1,width),nn.LayerNorm(width),nn.SiLU())
        self.edge=nn.Sequential(nn.Linear(WIDTH+6,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.reduce=nn.Sequential(nn.Linear(4*width,width),nn.LayerNorm(width),nn.SiLU())
        self.transform=nn.Sequential(nn.Linear(3*width,width),nn.SiLU())
        self.length=nn.Linear(3*width,3)
        self.gate=nn.Linear(3*width,3)
        self.readout=nn.Sequential(nn.Linear(2*width,width),nn.SiLU(),nn.Linear(width,2))
    @torch.no_grad()
    def fit(self,sample):
        x=sample[:,:WIDTH].float()
        self.center.copy_(x.mean(0));self.scale.copy_(x.std(0).clamp_min(.035))
    def forward(self,n,obs,hidden,mode=''):
        if mode not in ('','off','erase','hide','uniform'):raise ValueError('intervention')
        z=obs.float()
        a=((z[...,:WIDTH]-self.center)/self.scale).clamp(-7,7)
        log=z[...,WIDTH:]
        original,delta=hidden.unbind(2)
        if self.method=='shared' or mode=='off':
            delta=torch.zeros_like(delta)
            log=torch.cat((log[:,:,:2],log[:,:,:1]),-1)
        if self.method=='pure':
            log=torch.stack((log[...,0],log[...,0],log[...,2]),-1)
        if self.method=='hide' or mode=='hide':
            a=torch.cat((a[...,:len(PURE)],torch.zeros_like(a[...,len(PURE):])),-1)
        if self.method=='blind':
            log=log[...,:1].expand(-1,-1,3)
            delta=torch.zeros_like(delta)
        if self.method=='output' or mode=='erase':delta=torch.zeros_like(delta)
        # Retain the size of a step as a separate feature so its direction
        # can be used even when its magnitude varies strongly by route.
        norm=delta.square().mean(-1,keepdim=True).sqrt()
        vertex=self.state(torch.cat((original,delta/norm.clamp_min(.003),torch.log1p(8.*norm)),2))
        lp=log.log_softmax(1)
        edge=self.edge(torch.cat((a,lp.clamp_min(-24.)*.2,lp.exp()),2))
        left,right,xor,where=indices(n,z.device)
        # Cached incidence tensors may originate from a prior inference-only
        # validation pass for an arity not visited by the first training epoch.
        if torch.is_grad_enabled() and where.is_inference():
            left,right,xor,where=(u.clone() for u in (left,right,xor,where))
        incoming=edge[:,where]
        opposite=vertex.view(len(z),n,2,-1).flip(2).reshape_as(vertex)
        literal=self.reduce(torch.cat((vertex,opposite,incoming.mean(2),incoming.amax(2)),2))
        def endpoint(ids):
            x=literal[:,ids]
            return torch.where(xor[None,:,None],.5*(x+literal[:,ids^1]),x)
        u,v=endpoint(left),endpoint(right)
        h=self.transform(torch.cat((edge,(u+v)*.5,(u-v).abs()),-1))+edge
        summary=torch.cat((h.amax(1),h.mean(1),(lp.mean(2,keepdim=True).softmax(1)*h).sum(1)),1)
        prob=self.length(summary).log_softmax(1)
        expert=self.gate(summary).log_softmax(1)
        prior=(lp+expert[:,None,:]).logsumexp(2)
        broadcast=h.amax(1,keepdim=True).expand_as(h)
        adjustment=self.readout(torch.cat((h,broadcast),2))
        short=(prior.unsqueeze(-1)+14.*torch.tanh(adjustment/14.)).log_softmax(1)
        if mode=='uniform':prior=torch.zeros_like(prior).log_softmax(1)
        # A state censored at horizon two may still finish in three.
        paths=torch.cat((short,prior.unsqueeze(-1)),2)
        return (paths+prob[:,None,:]).logsumexp(2),prob,short,expert

class Policy:
    def __init__(self,path,model,compact,*,int8=False,ablation=''):
        from operand import Policy as Base
        info,params=read(path)
        if (info['kind']!=KIND or info['features']!=signature() or info['sources'][STEMS[1]]!=sha(compact)
           or not hasattr(model,'shell')):raise ValueError('literal transfer binding')
        head=Relay(**info['config'])
        head.load_state_dict(params)
        self.net=quantize_model(head) if int8 else head.eval()
        self.small=Base(compact,q8=int8)
        self.model=model
        self.ablation=ablation
        self.statistics=Counter()

    @torch.inference_mode()
    def predict(self,batch):
        n=len(batch[0][0])
        raw=columns(torch.from_numpy(encode(batch,Empty()))[...,PURE])
        base,sparse,act=observe(self.model,raw,n)
        q,s=compress(act)
        compact=self.small.net(raw,n)
        values=torch.cat((raw[...,PURE],torch.from_numpy(distance(batch)),torch.stack((base,compact,sparse),2)),2)
        lp,prob,_,gate=self.net(n,values.half(),q.float()*s,self.ablation)
        if not torch.isfinite(lp).all():raise ArithmeticError('invalid relay')
        self.statistics.update(calls=len(batch),short=float(prob[:,:2].exp().sum()),
            sparse_mass=float(gate[:,2].exp().sum()),changed=int((lp.argmax(1)!=sparse.argmax(1)).sum()),
            different=int((lp.argmax(1)!=compact.argmax(1)).sum()))
        out=torch.full((len(batch),5*n*n),-1.e4)
        out[:,address(n)]=lp
        return out.numpy()
