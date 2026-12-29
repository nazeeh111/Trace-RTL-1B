"""Learn distributions over the outcomes of untried implementations.

An unimplemented graph gives a prior around its path-network prediction.
The graph encoder also predicts how much two implementations should share
their errors. A posterior can use at most two actual reports, each from the
same function and toolchain. No training update happens during evaluation.
"""
from neighborhood import (Path,sha,raw,torch,nn,F,store,read,replace,Quantized,
        quantized,np,assemble,require,code as neighborhood,Example,compare,
        dataclass,HEAD,Counter,json,cpu,resource,monotonic,math,fold,argparse,
        load,tensors,summarize,random)


def code():return sha(Path(__file__).read_bytes()+neighborhood().encode())


# A unit residual is a fixed log-area or log-delay deviation. Keep
# instruments in separate blocks. In particular, never use a measured
# mapping delay as though it were an extracted delay.
SCALES=(.045,.11)
D=len(HEAD)*len(SCALES)


def pack(points):
    sizes=[len(r.hashes) for r in points]
    groups=len(sizes)
    w=max(sizes)
    labels=torch.full((groups,w,D),-1.)
    matrices=torch.zeros((groups,3,w,w))
    x,z,b=(torch.cat([r.vectors[i] for r in points]) for i in range(3))
    positions=[]
    for i,(n,r) in enumerate(zip(sizes,points,strict=True)):
        positions.extend(range(w*i,w*i+n))
        matrices[i,:,:n,:n]=r.affinity
        labels[i,:n,:]=r.costs.flatten(1)
    return (x,z,b,matrices,torch.tensor(positions)),labels


class Process(nn.Module):
    """Deep feature map and a learned sum of semidefinite kernels."""
    def __init__(self,local,context,width=48,mode='complete'):
        super().__init__()
        require(mode in ('complete','no_overlap','independent','shared_only','fixed'),'kernel mode')
        self.cfg=dict(local=local,context=context,width=width,mode=mode)
        self.mode=mode
        for k,n in [('driver',local),('context',context)]:
            self.register_buffer(k+'_mean',torch.zeros(n))
            self.register_buffer(k+'_scale',torch.ones(n))
        self.keys=nn.Sequential(nn.Linear(local,width),nn.SiLU(),nn.Linear(width,width))
        self.sites=nn.Linear(width,2)
        self.encode=nn.Linear(context,width)
        self.combine=nn.Sequential(nn.Linear(3*width,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.head=nn.Linear(width,D*10)
        nn.init.normal_(self.head.weight,std=.035)
        nn.init.zeros_(self.head.bias)

    def calibrate(self,points):
        for i,k in enumerate(['driver','context']):
            x=torch.cat([r.vectors[i].reshape(-1,r.vectors[i].shape[-1]) for r in points])
            getattr(self,k+'_mean').copy_(x.mean(0))
            getattr(self,k+'_scale').copy_(x.std(0,unbiased=False).clamp_min(.04))

    def encode_graphs(self,x,z):
        x=((x-self.driver_mean)/self.driver_scale).clamp(-6.,6.)
        z=((z-self.context_mean)/self.context_scale).clamp(-6.,6.)
        h=self.encode(z)
        v=F.silu(self.keys(x)+h[:,None,:])
        a=torch.softmax(self.sites(v),1)
        p=torch.bmm(a.transpose(1,2),v).flatten(1)
        return self.head(self.combine(torch.cat([h,p],1))).reshape(-1,D,10)

    def forward(self,x,z,b,k,pos):
        groups,_,n,_=k.shape
        weights=self.encode_graphs(x,z)
        require(pos.shape==(len(x),) and b.shape==(len(x),3,2),'rows')
        padding=weights.new_zeros(groups*n,D,10).index_copy(0,pos,weights)
        out=padding.view(groups,n,D,10).transpose(1,2)
        center=weights.new_ones(groups*n,D).index_copy(0,pos,b.flatten(1))
        center=center.view(groups,n,D).transpose(1,2)
        base=center.clamp_min(1.e-7).log()/weights.new_tensor(SCALES*len(HEAD))[None,:,None]
        loc=base+out[:,:,:,0].clamp(-8.,8.)
        # Diagonal noise, per-graph latent factors, overlap-modulated factors.
        if self.mode=='fixed':out=out*0.
        noise=(.1+.85*F.softplus(out[:,:,:,1])).square()
        covariance=torch.diag_embed(noise)
        if self.mode!='independent':
            universal=F.softplus(out[:,:,:,2]).unsqueeze(-1)*.72
            embedding=out[:,:,:,3:7].tanh()*.48
            if self.mode=='shared_only':embedding=embedding*0
            shared=torch.cat((universal,embedding),-1)
            covariance=covariance+shared@shared.transpose(-1,-2)
            if self.mode not in ('no_overlap','shared_only'):
                amplitudes=F.softplus(out[:,:,:,7:10])*.5
                for j in range(3):
                    v=amplitudes[:,:,:,j].unsqueeze(-1)
                    covariance=covariance+(v*v.transpose(-1,-2))*k[:,None,j,:,:]
        return loc,covariance


def export(file,net,settings,q=False):
    state=net.state_dict()
    if q:
        for k,m in net.named_modules():
            if not isinstance(m,nn.Linear):continue
            weight,scale=quantized(state.pop(k+'.weight'))
            state[k+'.q']=weight
            state[k+'.scale']=scale
    return store(file,state,dict(kind='graph-process',engine=code(),architecture=net.cfg,
             revision=settings,precision='int8' if q else 'float32'))


def restore(file):
    m,state=read(file)
    require(m['kind']=='graph-process' and m['engine']==code(),'wrong graph model')
    net=Process(**m['architecture'])
    subs={}
    if m['precision']=='int8':
        for k,layer in net.named_modules():
            if not isinstance(layer,nn.Linear):continue
            q=state.pop(k+'.q')
            s=state.pop(k+'.scale')
            require(q.dtype==torch.int8 and torch.isfinite(s).all() and (s>0).all(),'quantization')
            state[k+'.weight']=q.float()*s[:,None]
            subs[k]=Quantized(q,s,state[k+'.bias'])
    else:require(m['precision']=='float32','wrong format')
    require(all(torch.isfinite(v).all() for v in state.values()),'bad parameters')
    net.load_state_dict(state,strict=True)
    for k,w in subs.items():replace(net,k,w)
    return net.eval(),m


def nll(y,noise):
    return .5*(y.square()/noise+noise.log())


def criterion(loc,cov,labels,loss):
    ok=labels.transpose(1,2)>0
    target=labels.transpose(1,2).clamp_min(.0001).log()/loc.new_tensor(SCALES*len(HEAD))[None,:,None]
    residual=target-loc
    diag=cov.diagonal(dim1=-2,dim2=-1)
    point=nll(residual,diag)[ok].mean()
    joint=ok.unsqueeze(-1)&ok.unsqueeze(-2)
    if loss=='marginal':return point
    # Integrate missing instruments out, with an identity block adding
    # exactly zero to the log determinant and the quadratic form.
    block=torch.where(joint,cov,0.)+torch.diag_embed((~ok).to(cov.dtype))
    u=torch.linalg.cholesky(block)
    v=torch.linalg.solve_triangular(u,(residual*ok).unsqueeze(-1),upper=False)
    objective=(v.square().sum()*.5+u.diagonal(dim1=-2,dim2=-1).log().sum())/ok.sum()
    if loss=='joint':return objective
    # Average conditional loss after every legal first observation.
    # Direction i -> j is never its own training target.
    keep=joint&~torch.eye(cov.size(-1),dtype=torch.bool)
    if not keep.any():return objective
    weight=cov/diag.unsqueeze(-1)
    gap=residual.unsqueeze(-2)-weight*residual.unsqueeze(-1)
    uncertainty=(diag.unsqueeze(-2)-weight*cov).clamp_min(.0001)
    pair=nll(gap,uncertainty)[keep].mean()
    return .4*pair+.45*objective+.15*point

