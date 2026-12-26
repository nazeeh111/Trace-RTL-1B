"""Discover a shared control predicate and two private operations.

The predictor sees only pairs of observed data movements. A triangle
update asks whether two rows are consistently related to the same third
rows. Decoding may choose an arbitrary truth table on the control inputs,
including nonlinear predicates. The program pays for that logic.
"""
from analog import (Path,np,Graph,Table,raw,check,sha,verify,emit,render,selector,truth,
    infer,torch,nn,F,store,read,quantized,dynamic,replace,file_sha,document,source,write,
    DP,summary,risk,time,random,code as fill_code)
from link_policy import observe,Pass,code as link_code
from oracle import trace

KIND='predicate-partition-v1'
DIM=40


def code():return sha(Path(__file__).read_bytes()+(link_code()+fill_code()).encode())


def features(data):
    n,w=data.shape
    edges=observe(data)
    # Compare symbols anywhere in each row, preserving signs. Features
    # are invariant to data wire renaming and simultaneous lane order.
    keep,ids=np.unique(data,return_inverse=True)
    counts=np.zeros((n,len(keep)),np.float32)
    np.add.at(counts,(np.arange(n)[:,None],ids.reshape(n,w)),1)
    hist=counts[:,keep>=2]
    seen=(hist>0).astype(np.float32)
    cnt=seen.sum(1)
    overlap=seen@seen.T
    denom=cnt[:,None]+cnt[None,:]-overlap
    agreement=overlap/np.maximum(denom,1.)
    common=hist@hist.T
    z=np.sqrt(np.diag(common)).clip(min=1.)
    corr=common/(z[:,None]*z[None,:])
    i,j=np.indices((n,n))
    dist=np.abs(i-j)
    bits=np.array([b.bit_count() for b in range(n)])[i^j]
    # Group equal transitions by XOR or cyclic difference of the controls.
    # Observe which transitions also occur for other pairs with that offset.
    f=edges[:,:,10]
    def context(ix):
        score=(np.bincount(ix.ravel(),weights=f.ravel(),minlength=n)/n)[ix]
        return score,np.abs(f-score)
    axis,dx=context(i^j)
    cyc,dc=context((i-j)%n)
    out=[agreement,corr,overlap/w,np.abs(cnt[:,None]-cnt[None,:])/w,
         dist/n,bits/np.log2(n),axis,dx,cyc,dc,
         np.minimum(4.,f/(.01+axis)),np.minimum(4.,f/(.01+cyc))]
    a=np.concatenate([edges,np.stack(out,-1).astype(np.float32)],-1)
    check(a.shape==(n,n,DIM) and np.isfinite(a).all(),'observations')
    return a


class Triangle(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.pair=Pass(width)
        self.line=nn.Linear(width,width)
        self.merge=nn.Linear(2*width,width)
        self.norm=nn.LayerNorm(width)

    def forward(self,x):
        y=self.pair(x)
        rel=torch.tanh(self.line(y)).permute(0,3,1,2)
        closure=(rel@rel.transpose(-1,-2))/rel.size(-1)
        return self.norm(y+F.silu(self.merge(torch.cat([y,closure.permute(0,2,3,1)],-1))))


class Separate(nn.Module):
    def __init__(self,width=24,depth=2,ablation='all'):
        super().__init__()
        check(8<=width<=96 and 0<=depth<=4 and ablation in ('all','address','context','triangle'),'model')
        self.cfg=dict(width=width,depth=depth,ablation=ablation)
        self.start=nn.Sequential(nn.Linear(DIM,width),nn.SiLU(),nn.Linear(width,width))
        step=Pass if ablation=='triangle' else Triangle
        self.layers=nn.ModuleList([step(width) for _ in range(depth)])
        self.end=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))

    def forward(self,obs):
        mode=self.cfg['ablation']
        if mode in ('address','context'):
            obs=obs.clone()
            if mode=='address':obs[:,:,:,32:]=0
            else:
                obs[:,:,:,6:24]=0
                obs[:,:,:,27:]=0
        x=self.start(obs)
        for layer in self.layers:x=layer(x)
        y=self.end(x).squeeze(-1)
        return .5*(y+y.transpose(1,2))


def save(net,path,training,int8=False):
    state=dict(net.state_dict())
    if int8:
        for k,m in net.named_modules():
            if isinstance(m,nn.Linear):
                q,s=quantized(state.pop(k+'.weight'))
                state[k+'.int8']=q
                state[k+'.scale']=s
    return store(path,state,dict(kind=KIND,structure=code(),training=training,config=net.cfg,
                                 precision='int8' if int8 else 'float32'))


def restore(file):
    info,state=read(file)
    check(info['kind']==KIND and info['structure']==code(),'wrong partition policy')
    net=Separate(**info['config'])
    check(all(torch.isfinite(a).all() for a in state.values()),'invalid weights')
    edits={}
    if info['precision']=='int8':
        for k,m in net.named_modules():
            if not isinstance(m,nn.Linear):continue
            q=state.pop(k+'.int8')
            s=state.pop(k+'.scale')
            state[k+'.weight']=q.float()*s[:,None]
            edits[k]=dynamic(q,s,state[k+'.bias'])
    else:check(info['precision']=='float32','precision')
    net.load_state_dict(state,strict=True)
    for k,v in edits.items():replace(net,k,v)
    return net.eval(),info


CLASSICAL=('match','symbols','reuse','combo','controls','period','random')


@torch.no_grad()
def scores(net,obs):
    if isinstance(net,str):
        if net=='random':
            v=np.random.default_rng(54872).standard_normal(obs.shape[:2])
        elif net=='match':v=obs[:,:,4]
        elif net=='symbols':v=obs[:,:,28]+obs[:,:,29]
        elif net=='reuse':v=obs[:,:,10]
        elif net=='combo':v=obs[:,:,10]+obs[:,:,4]+.5*obs[:,:,28]+.5*obs[:,:,29]
        elif net=='controls':v=-obs[:,:,33]
        elif net=='period':v=-obs[:,:,35]-obs[:,:,37]+.25*(obs[:,:,38]+obs[:,:,39])
        else:raise ValueError('unknown rule')
        v=.5*(v+v.T)
        m=v[~np.eye(len(v),dtype=bool)]
        out=v-(float(np.mean(m))+float(np.median(m)))*.5
    else:
        out=net(torch.from_numpy(obs)[None])[0].numpy().copy()
    np.fill_diagonal(out,0)
    check(np.isfinite(out).all(),'partition affinity')
    return out.astype(float)


def decode(mat):
    """Round signed affinities with deterministic spectral and local moves."""
    n=len(mat)
    check(mat.shape==(n,n) and np.allclose(mat,mat.T) and n>=2,'symmetry')
    eig,vec=np.linalg.eigh(mat)
    axis=np.arange(n)
    # Both the leading signed direction and the centered spectral cut.
    cen=mat-mat.mean(1,keepdims=True)
    _,basis=np.linalg.eigh(cen-cen.mean(0,keepdims=True))
    best=None
    for x in [vec[:,-1],vec[:,-2],basis[:,-1],mat[np.argmax(np.abs(mat).sum(1))]]:
        order=np.argsort(x,kind='stable')
        v=-np.ones(n,float)
        p=mat@v
        records=[]
        for i in order[:-1]:
            v[i]=1
            p+=2*mat[:,i]
            records.append(float(v@p))
        v[:]=-1.
        v[order[:int(np.argmax(records))+1]]=1
        for _ in range(2*n):
            gain=-v*(mat@v)
            gain[np.abs(v.sum()-2*v)==n]=-np.inf
            j=int(np.argmax(gain))
            if gain[j]<=1e-10:break
            v[j]*=-1
        key=(round(float(v@mat@v),9),-truth(v!=v[0]))
        if best is None or key>best[0]:best=key,v!=v[0]
    return best[1]


def propose(t,net,shuffled=False):
    s=scores(net,features(t.data))
    if shuffled:
        p=np.random.default_rng(365).permutation(len(s))
        s=s[p][:,p]
    return decode(s)


def compile_pair(t,mask,fill='strong'):
    """Both branch functions are total, with unobserved cells unconstrained."""
    n,w=t.data.shape
    check(mask.dtype==bool and mask.shape==(n,) and 0<int(mask.sum())<n,'partition required')
    g=Graph(t.inputs+t.selectors)
    signals=tuple(2*(t.inputs+i+1) for i in range(t.selectors))
    pred=selector(g,signals,truth(mask),{})
    arms=[]
    info=dict(predicate=truth(mask),size=int(mask.sum()),decoder=len(g.gates)-g.n-1,parts=[])
    for private in (mask,~mask):
        m=np.broadcast_to(private[:,None],(n,w))
        data=t.data.copy()
        if fill=='nearest':
            idx=np.flatnonzero(~private)
            dist=np.array([i.bit_count() for i in range(n)])[np.flatnonzero(private)[:,None]^idx]
            data[private]=data[idx[np.argmin(dist,axis=1)]]
        else:data[m]=infer(t,m,fill)
        check((data[~private]==t.data[~private]).all(),'wrong branch')
        cost,seq=min(trace(data)[0])
        arms.append(render(g,signals,data,seq))
        info['parts'].append(dict(estimate=cost,plan=seq,table=sha(data.astype('<i4').tobytes())))
    g.out=[g.MUX(pred,a,b) for a,b in zip(*arms,strict=True)]
    return verify(t,g.prune()),info


def self_check():
    torch.set_num_threads(1)
    torch.manual_seed(127)
    from tablegen import create
    net=Separate().eval()
    tests=negative=0
    for j in range(16):
        t=create('gather',j)
        if not t or t.selectors>5:continue
        before=t.digest()
        for i,actor in enumerate([net,'combo','period']):
            m=propose(t,actor)
            g,report=compile_pair(t,m,'nearest' if i%2 else 'strong')
            check(report['predicate']==truth(m) and t.digest()==before,'lost predicate')
            tests+=1
            g.out[-1]^=1
            try:verify(t,g)
            except ValueError:negative+=1
            else:raise ValueError('undetected corruption')
    check(tests==negative and tests>0,'no test')
    print('equivalent',tests,'tampered',negative)


if __name__=='__main__':self_check()
