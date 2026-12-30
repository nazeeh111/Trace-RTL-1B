"""Learn consequences of edits at three different levels of implementation.

First learn a shared nonlinear representation of paths and the *differences*
between mapped candidates. Then estimate which directions in that space
survive a full RTL remap and which survive route. The sparse second stage
is solved in double precision by penalized regression. Train and measure
the same estimator without centered contrasts, with permuted route labels,
and without any native labels. Never call a mapper during inference.

All examples here are synthetic training rows. The diagnostic stratum has
been used by earlier studies, so this is a mechanistic test, not a claim
of generalization to independent designs.
"""
from priced import (Path,np,raw,sha,cpu,torch,boot,json,Counter,require,digest,argparse,
          resource,sqlite3,lanes,io,os,code as pricing)
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from duplex.consequence import Estimator,code as ancestor
import native_grid
from routes import approved
from dataclasses import dataclass
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F
import zlib,math,time

MODES=('mapped','remap','routed','absolute','shuffle')
ROLES=('fitting','development','diagnostic')


def code():
    return sha(Path(__file__).read_bytes()+(pricing()+ancestor()+native_grid.version()).encode())


def role(i):return ROLES[max(0,(i%8)-5)]


def read(path):
    return sqlite3.connect(path.resolve().as_uri()+'?mode=ro',timeout=120,uri=True)


def metadata(con,attr='settings',table='meta'):
    return json.loads(con.execute(f'select {attr} from {table} where idx=0').fetchone()[0])


@dataclass
class Set:
    x:torch.Tensor
    m:torch.Tensor
    b:torch.Tensor
    s:torch.Tensor
    y:torch.Tensor
    take:torch.Tensor
    group:torch.Tensor
    rows:list

    def items(self,subset=None):
        subset=slice(None) if subset is None else subset
        return [x[subset] for x in (self.x,self.m,self.b,self.s)]

    def choose(self,name):
        return torch.tensor([j for j,r in enumerate(self.rows) if r['role']==name],dtype=torch.long)


def stack(rows,blocks):
    n=len(rows)
    size=max(len(q[0]) for q in blocks)
    w=max(q[0].shape[1] for q in blocks)
    d=blocks[0][0].shape[-1]
    x=torch.zeros(n,size,w,d)
    m=torch.zeros(n,size,w)
    b=torch.ones(n,size,4,2)
    s=torch.ones(n,size,2)
    y=torch.ones(n,size,blocks[0][-1].shape[-2],2)
    take=torch.zeros(n,size,dtype=torch.bool)
    group=torch.full((n,size),-1,dtype=torch.long)
    for j,(t,head,stats,labels) in enumerate(blocks):
        count=len(t)
        x[j,:count,:t.shape[1]]=torch.as_tensor(t)
        m[j,:count,:t.shape[1]]=1.
        m[j,count:,0]=1.  # padding never contributes to losses
        b[j,:count]=torch.as_tensor(head)
        s[j,:count]=torch.as_tensor(stats)
        y[j,:count]=torch.as_tensor(labels)
        take[j,:count]=True
        group[j,:count]=j
    require(take.any(1).all() and min(b.min(),s.min(),y.min())>0 and
           all(torch.isfinite(t).all() for t in (x,b,s,y)),'invalid observations')
    return Set(x,m,b,s,y,take,group,rows)


def routed(db,parent,ids):
    out=[]
    receipts=[]
    valid=[]
    for key in ids:
        z=db.execute('select payload from vertices where parent=? and graph=? and trial=0',
                   (parent,key)).fetchone()
        require(z,'unmeasured physical candidate')
        v=json.loads(zlib.decompress(z[0]))
        require(v['source']==ids[0] and v['graph']==key,'wrong physical graph')
        u=v.get('result_impl',{})
        p=v.get('physical',{})
        require(v.get('verified') and u.get('cec') and p.get('verified') and p.get('cec')
               and p.get('targeted') is False and p.get('repair') and p.get('density')==.4
               and p.get('extraction'),'unusable label')
        valid.append(approved(v))
        out.append([[e['area'],2.-e['slack']] for e in (u,p)])
        receipts.append(sha(raw([key,out[-1],valid[-1],v['side'],v['spec'],v['candidate']])))
    return np.asarray(out,np.float32),valid,receipts


def extract(a):
    stores=[read(a.lanes),read(a.words)]
    labels=read(a.routes)
    c,d=map(metadata,stores)
    l=metadata(labels,'config','header')
    require(c['code']==lanes.code() and d['code']==pricing() and
        c['dequant'] and d['dequant'] and c['model']==d['model']==digest(lanes.WEIGHT)
        and c['root']['data']==d['root']['book'] and d['root']['scope']=='train'
        and l['study']==c['root'] and l['version']==native_grid.version() and l['draw']==0,
        'incompatible feature populations')
    order=native_grid.schedule()[:4*a.rounds]
    require(len(order)==4*a.rounds and max(order)<a.end,'incomplete schedule')
    groups=[[],[]]
    records=[[],[]]
    skips=Counter()
    for i in range(a.end):
        batch={}
        who=None
        for source,db in enumerate(stores):
            parent,family,tags,buf=db.execute(
                 'select parent,family,labels,body from examples where idx=?',(i,)).fetchone()
            require(not who or who==(parent,family),'population mismatch')
            who=parent,family
            with np.load(io.BytesIO(buf),allow_pickle=False) as f:
                x,b,s,y=[f[k] for k in ('x','base','score','labels')]
                ids=[v.tobytes().hex() for v in f['identity']]
            entry=dict(idx=i,parent=parent,family=family,role=role(i),source=source)
            if source==0 and i in order:
                ys,eligible,receipts=routed(labels,parent,ids[:8])
                records[1].append(dict(entry,graphs=ids[:8],eligible=eligible,receipts=receipts))
                groups[1].append((x[:8],b[:8],s[:8],ys))
            for j,h in enumerate(ids):
                if not (y[j]>0.).all():
                    skips['unpriced']+=1
                    continue
                if h in batch:
                    skips['duplicate']+=1
                    continue
                batch[h]=(x[j],b[j],s[j],y[j,None])
        records[0].append(dict(entry,source='union',graphs=list(batch),
                 labels=sha(np.stack([e[-1] for e in batch.values()]).tobytes())))
        groups[0].append(tuple(np.stack(t) for t in zip(*batch.values(),strict=True)))
    # Exact graph repeats are allowed within one parent only. Coupled
    # actions at native resolution keep their address for diagnostics.
    seen={}
    for row in records[0]:
        for h in row['graphs']:
            require(seen.setdefault(h,row['role'])==row['role'],'identical graph across splits')
    for db in [*stores,labels]:db.close()
    info=dict(technology=sha(raw(l['platform'])),book=d['root']['book'],
       timing=c['model'],records=[sha(raw(r)) for r in records],skips=dict(skips),
       counts=[dict(Counter(e['role'] for e in part)) for part in records],
       graphs=[sum(len(e['graphs']) for e in part) for part in records])
    print('input',info,flush=True)
    return stack(records[0],groups[0]),stack(records[1],groups[1]),info
class Transfer(nn.Module):
    def __init__(self,n,width=32):
        super().__init__()
        self.spec=dict(n=n,width=width)
        self.shared=Estimator(n,width)
        d=width+2+8+2
        self.register_buffer('loc',torch.zeros(d))
        self.register_buffer('scale',torch.ones(d))
        self.register_buffer('link',torch.zeros(d+1,2))
        self.register_buffer('weights',torch.zeros(4))

    def latent(self,x,m,b,s):
        tape=[]
        # Capture only the last hidden state, never the output target.
        hook=self.shared.global_[-1].register_forward_pre_hook(lambda _,v:tape.append(v[0]))
        try:pred=self.shared(x,m,b)
        finally:hook.remove()
        require(len(tape)==1,'activation')
        vec=tape[0].reshape(*pred.shape[:-1],-1)
        features=torch.cat([vec,pred-b[...,0,:].log(),b.log().flatten(-2),s.log()],-1)
        return pred,features

    def forward(self,x,m,b,s):
        pred,features=self.latent(x,m,b,s)
        z=((features-self.loc)/self.scale).clamp(-5.,5.)
        correction=z@self.link[:-1]+self.link[-1]
        prior=(self.weights.view(4,1)*b.log()).sum(-2)
        return pred+prior+correction


def penalty(net,data,idx,objective):
    x,m,b,_=data.items(idx)
    pred=net.shared(x,m,b)
    good=data.take[idx]
    eps=pred-data.y[idx,:,0].log()
    err=eps/eps.new_tensor([.055,.12])
    point=F.smooth_l1_loss(err[good],torch.zeros_like(err[good]))
    if objective=='point':return point
    # Each pair sees exactly the same function and width. Pair contrasts
    # remove design-specific offset and include non-additive action effects.
    pair=torch.triu(good[:,None,:]&good[:,:,None],diagonal=1)
    diff=(err[:,:,None]-err[:,None,:])[pair]
    change=F.smooth_l1_loss(diff,torch.zeros_like(diff))
    return .3*point+.7*change


def priority(logq):
    return logq[...,0]+.08*F.softplus((logq[...,1].exp()-1.94)/.045)


@torch.no_grad()
def test(pred,data,j,which):
    # A reported gain needs both designs to meet timing under the same
    # measurement, including the unchanged reference. No oracle fallback
    # to the second address in the first-attempt column.
    take=data.take[j]
    y=data.y[j,:,which]
    ok=take&(y[...,1]<=2.)
    if len(data.rows) and 'eligible' in data.rows[0] and which==1:
        ok&=torch.tensor([data.rows[k]['eligible'] for k in j.tolist()])
    eligible=ok&ok[:,:1]
    area=y[...,0]
    savings=(1-area/area[:,:1]).clamp_min(0.)*eligible*100.
    score=priority(pred).masked_fill(~take,torch.inf)
    order=score.argsort(dim=-1,stable=True)
    row=torch.arange(len(j))
    top=order[:,0]
    take2=torch.triu(take[:,None,:]&take[:,:,None],diagonal=1)
    error=(pred-y.log())
    paired=(error[:,:,None]-error[:,None,:])[take2]
    best=savings.gather(1,order[:,:3]).amax(1)
    first=savings[row,top]
    return dict(n=len(j),terms=int(take.sum()),base_feasible=int(eligible[:,0].sum()),
       first=float(first.mean()),three=float(best.mean()),wins=int((first>0.).sum()),
       ceiling=float(savings.amax(1).mean()),failed=int((~ok[row,top]).sum()),
       absolute=error[take].abs().mean(0).tolist(),relative=paired.abs().mean(0).tolist(),
       choice=top.tolist(),gains=first.tolist(),best=best.tolist())


@torch.no_grad()
def calibrate(net,data,mode,seed):
    net.eval()
    net.weights.zero_()
    net.link.zero_()
    if mode=='mapped':return
    j=data.choose('fitting')
    x,m,b,s=data.items(j)
    pred,h=net.latent(x,m,b,s)
    keep=data.take[j]
    require(keep.all() and len(j)>=3,'incomplete physical blocks')
    net.loc.copy_(h.mean((0,1)))
    net.scale.copy_(h.std((0,1)).clamp_min(.002))
    z=((h-net.loc)/net.scale).clamp(-5.,5.).double()
    # The timing-network priors already include a coarse level shift.
    # Carry the mapped innovation through each downstream measurement.
    dev=1 if mode=='remap' else 3
    net.weights[0]=-1.
    net.weights[dev]=1.
    ref=pred+(b[:,:,dev].log()-b[:,:,0].log())
    y=data.y[j,:,0 if mode=='remap' else 1].log()
    if mode=='shuffle':
        generator=torch.Generator().manual_seed(seed+51437)
        y=torch.stack([v[torch.randperm(len(v),generator=generator)] for v in y])
    residual=(y-ref).double()
    # Fit both offsets and within-function contrasts. Dividing by number
    # of addresses makes each function (not each pair) one independent draw.
    cols=z.shape[-1]
    def center(u):return u-u.mean(1,keepdim=True)
    def design(u):
        if mode=='absolute':return (u-u.mean((0,1))).flatten(0,1)
        variation=center(u)
        offsets=u.mean(1)-u.mean((0,1))
        return torch.cat([variation.flatten(0,1),math.sqrt(.12*u.shape[1])*offsets])
    u=design(z)
    r=design(residual)
    a=u.T@u/keep.sum()
    v=u.T@r/keep.sum()
    beta=torch.linalg.solve(a+.16*torch.eye(cols,dtype=torch.float64),v)
    net.link[:-1].copy_(beta)
    net.link[-1].copy_((residual-z@beta).mean((0,1)))


def price(net,batch):
    return net(*batch)


@torch.no_grad()
def estimate(net,vectors):
    if not vectors:return {}
    b,x,s=zip(*vectors.values(),strict=True)
    x=torch.as_tensor(np.stack(x),dtype=torch.float32)
    b=torch.as_tensor(np.stack(b),dtype=torch.float32)
    s=torch.as_tensor(np.array(s),dtype=torch.float32)
    m=x.new_ones(x.shape[:-1])
    net.eval()
    p=net(x,m,b,s).exp()
    require(torch.isfinite(p).all() and (p>0.).all(),'invalid price')
    return dict(zip(vectors,p.tolist(),strict=True))


def load(path):
    with safe_open(str(path),framework='pt',device='cpu') as f:
        meta=json.loads(f.metadata()['experiment'])
        require(meta['engine']==code() and meta['mode'] in MODES,'changed physical estimator')
        net=Transfer(**meta['spec'])
        net.load_state_dict({k:f.get_tensor(k) for k in f.keys()},strict=True)
    return net.eval(),meta


def save(net,path,metadata):
    tmp=path.with_suffix('.tmp')
    save_file(net.state_dict(),str(tmp),metadata={'experiment':raw(metadata).decode()})
    tmp.replace(path)
    return load(path)[0]
def atomically(path,info):
    tmp=path.with_suffix('.tmp')
    tmp.write_bytes(raw(info)+b'\n')
    tmp.replace(path)


def fit(a,seed,objective,mapped,native,info):
    t=cpu()
    torch.manual_seed(seed)
    net=Transfer(mapped.x.size(-1),a.width)
    tr=mapped.choose('fitting')
    dev=mapped.choose('development')
    testmap=mapped.choose('diagnostic')
    testphys=native.choose('diagnostic')
    entry=dict(data=info,seed=seed,objective=objective,spec=net.spec,engine=code(),steps=a.epochs,
          batch=a.batch,mode='mapped')
    folder=a.out/(objective+'-'+str(seed))
    folder.mkdir(parents=True,exist_ok=True)
    state=folder/'progress.json'
    journal=dict(settings=entry,epochs=[])
    if state.exists():
        journal=json.loads(state.read_bytes())
        require(entry==journal['settings'],'different experiment')
    net.shared.norm(mapped.x[tr],mapped.m[tr]*mapped.take[tr].unsqueeze(-1))
    best=folder/'selected.safetensors'
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.01)
    checkpoint=folder/'private-checkpoint.pt'
    elapsed=0.
    if checkpoint.exists():
        item=torch.load(checkpoint,map_location='cpu',weights_only=True)
        require(item['settings']==entry,'different checkpoint')
        net.load_state_dict(item['net'])
        opt.load_state_dict(item['opt'])
        journal['epochs']=item['epochs']
        elapsed=item['cpu']
        torch.set_rng_state(item['rng'])
        if item['best'] is not None:
            previous=Transfer(**net.spec)
            previous.load_state_dict(item['best'])
            save(previous,best,entry)
            torch.set_rng_state(item['rng'])
    print('start',seed,objective,len(journal['epochs']),flush=True)
    for epoch in range(len(journal['epochs']),a.epochs):
        net.train()
        order=tr[torch.randperm(len(tr))]
        values=[]
        for block in order.split(a.batch):
            opt.zero_grad(set_to_none=True)
            v=penalty(net,mapped,block,objective)
            v.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            values.append(float(v.detach()))
        net.eval()
        with torch.no_grad():
            loss=float(penalty(net,mapped,dev,'contrast'))
        row=dict(loss=loss,mean=sum(values)/len(values),epoch=epoch,cpu=elapsed+cpu()-t)
        rng=torch.get_rng_state()
        if loss<min([r['loss'] for r in journal['epochs']]+[float('inf')]):save(net,best,entry)
        winner=load(best)[0].state_dict()
        torch.set_rng_state(rng)
        journal['epochs'].append(row)
        tmp=checkpoint.with_suffix('.tmp')
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng,settings=entry,
               cpu=row['cpu'],epochs=journal['epochs'],best=winner),tmp)
        tmp.replace(checkpoint)
        atomically(state,journal)
        print('step',objective,seed,epoch,round(row['mean'],6),round(loss,6),round(row['cpu'],3),
               resource.getrusage(0).ru_maxrss,flush=True)
    net=load(best)[0]
    report=dict(mapped=test(net(*mapped.items(testmap)),mapped,testmap,0),physical={})
    inputs=native.items(testphys)

    def physical(key,pred):
        report['physical'][key]=record=dict(rtl=test(pred,native,testphys,0),
                   route=test(pred,native,testphys,1))
        print('result',objective,seed,key,[(round(m['first'],3),round(m['three'],3),
           m['failed'],*[round(x,4) for x in m['relative']]) for m in record.values()],flush=True)
    for j,label in enumerate(lanes.HEADS):
        physical('prior_'+label,inputs[2][:,:,j].log())
    physical('size',torch.stack([inputs[3][:,:,0].log(),torch.zeros_like(inputs[3][:,:,0])],-1))
    for mode in MODES:
        calibrate(net,native,mode,seed)
        f=folder/(mode+'.safetensors')
        again=save(net,f,dict(entry,mode=mode))
        with torch.no_grad():
            pred=again(*inputs)
            require(torch.equal(net(*inputs),pred),'export')
            x,m,b,s=inputs
            w=int(m[0,0].sum())
            sample={j:(b[0,j].numpy(),x[0,j,:w].numpy(),s[0,j].tolist()) for j in range(len(x[0]))}
            restored=torch.tensor(list(estimate(again,sample).values()))
            require(torch.allclose(pred[0].exp(),restored,rtol=5.e-6,atol=1.e-5),'single inference')
        physical(mode,pred)
        report['physical'][mode]['file']=digest(f)
        report['physical'][mode]['parameters']=sum(q.numel() for q in again.state_dict().values())
    journal.update(report,cpu=elapsed+cpu()-t,peak_KiB=resource.getrusage(0).ru_maxrss)
    atomically(state,journal)


def run(a):
    boot()
    t=cpu()
    mapped,native,info=extract(a)
    a.out.mkdir(parents=True,exist_ok=True)
    atlas=a.out/'parents.json'
    rows=dict(mapping=mapped.rows,physical=native.rows)
    if atlas.exists():require(json.loads(atlas.read_bytes())==rows,'different cohort')
    atomically(atlas,rows)
    print('setup',cpu()-t,resource.getrusage(0).ru_maxrss,flush=True)
    for objective in a.objective:
        for seed in a.seed:fit(a,seed,objective,mapped,native,info)
    print('complete',cpu()-t,resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('lanes','words','routes','out'):p.add_argument(k,type=Path)
    for k,v in dict(rounds=8,end=256,width=32,batch=12,epochs=20).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--seed',type=int,nargs='+',default=[6511,8431,9067])
    p.add_argument('--objective',nargs='+',choices=['contrast','point'],default=['contrast','point'])
    run(p.parse_args())
