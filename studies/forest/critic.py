"""Learn implementation prices of complete two-output circuits.

A scope-aware head pools a signed DAG at one copy and at four copies.
Circuit labels are isolated Nangate mappings and static delays. The
loss compares all observed circuit pairs from the same joint relation.
Control fits retain the same examples, labels, and optimization budget.
"""
from description import (Path,HERE,sys,torch,np,sha,raw,check,code as data_code,
    encode,baseline,freeze,cpu,resource,Counter,json,argparse,file_sha,weights,store,N,F,D,
    FORMAT as SCHEMA,combinations)
from torch import nn
from torch.nn import functional as fn
import math,time
from collections import defaultdict
from decision import quantized

FORMAT='signed-circuit-estimator-1'
MODES=('joint','bag','linear','shuffled','point','noscope','unpriced')


def code():return sha(Path(__file__).read_bytes()+data_code().encode())


def signed_edges(m):
    # Sum separately along the unsigned and signed arcs. XOR is
    # represented by zero in the signed sum; its target is explicit.
    mask=m.ne(0).float()
    signs=torch.where(m==2,0.,m)
    return torch.cat([mask,signs,mask.transpose(1,2),signs.transpose(1,2)],1)


class Pass(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.local=nn.Linear(5*d,d)
        self.relay=nn.Linear(d,d)
        self.scale=nn.LayerNorm(d)

    def forward(self,x,edge,mask):
        z=torch.bmm(edge,x).reshape(len(x),4,N,-1).transpose(1,2).flatten(2)
        update=self.relay(fn.silu(self.local(torch.cat([x,z],2))))
        return self.scale(x+update)*mask


def geometry(x):
    """An untrained cost from signed gate counts. No observed prices."""
    one=x[:,:,0]
    many=one+3*x[:,:,4]
    count=torch.stack([one,many],2)
    unit=.266*(3.3*x[:,:,2]+6.0*x[:,:,3]+1.8*x[:,:,19]*x[:,:,1])
    return count,unit


def simple(x):
    count,unit=geometry(x)
    return (count*unit[:,:,None]).sum(1)


class Critic(nn.Module):
    def __init__(self,width=32,depth=2,mode='joint'):
        super().__init__()
        check(4<=width<=80 and 0<=depth<=5 and mode in MODES,'architecture')
        self.spec=dict(width=width,depth=depth,mode=mode)
        self.mode=mode
        self.register_buffer('unit',torch.tensor([1,1,1,1,1,1,6,6,2,6,2,2,2,2,2,2,2,2,1,1,
                                                   3,1,1,1,8,1],dtype=torch.float32))
        if mode=='linear':
            self.read=nn.Linear(D,4)
        else:
            self.first=nn.Sequential(nn.Linear(D,width),nn.SiLU(),nn.Linear(width,width))
            self.blocks=nn.ModuleList([Pass(width) for _ in range(depth if mode!='bag' else 0)])
            self.read=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,4))
        q=self.read if mode=='linear' else self.read[-1]
        nn.init.normal_(q.weight,std=.012)
        nn.init.zeros_(q.bias)

    def forward(self,m):
        # Predict [area_1, area_4, delay_1, delay_4]. The common node
        # correction and the incremental price of replicated logic are
        # separately identified by observing both hardware contexts.
        x=m[:,:,N:].float()
        if self.mode=='noscope':
            x=x.clone()
            x[:,:,4]=x[:,:,0]
            x[:,:,5]=0.
            x[:,:,10:12]=0.
            x[:,:,17]+=x[:,:,16]
            x[:,:,16]=0.
            x[:,:,23]=0.
        y=x/self.unit
        if self.mode!='linear':
            mask=x[:,:,0:1]
            y=self.first(y)*mask
            if self.blocks:
                edge=signed_edges(m[:,:,:N].float())
                for block in self.blocks:y=block(y,edge,mask)
        r=self.read(y)
        count,unit=geometry(x)
        v=x[:,:,0]
        mask=x[:,:,25]
        s=(unit+.3*r[:,:,0]*v)
        base=s.sum(1)
        wider=(s*count[:,:,1]+.3*r[:,:,1]*v).sum(1)
        depth=x[:,:,6].amax(1)
        delay=.055+.042*depth[:,None]+.025*(r[:,:,2:]*mask[:,:,None]).sum(1)
        return torch.cat([base[:,None],wider[:,None],delay],1)


def groups(table):
    by=defaultdict(list)
    for j,(f,i,k,*_) in enumerate(table.tolist()):
        check(f in (0,1) and (int(i)//8%5==4)==bool(f),'split')
        by[(int(f),int(i),int(k))].append(j)
    return [[v for k,v in sorted(by.items()) if k[0]==f] for f in (0,1)]


def pack(rows,cap):
    ids=[]
    pairs=[]
    for t in rows:
        n=len(ids)
        if n+len(t)>cap:
            yield torch.tensor(ids),torch.tensor(pairs,dtype=torch.long).reshape(-1,2)
            ids=[]
            pairs=[]
            n=0
        pairs.extend(combinations(range(n,n+len(t)),2))
        ids.extend(t)
    if ids:yield torch.tensor(ids),torch.tensor(pairs,dtype=torch.long).reshape(-1,2)


def labels(tab):
    y=tab[:,4:].float()
    return torch.cat([y[:,:2],2.-y[:,2:]],1)


def loss(p,y,pairs,mode):
    scale=p.new_tensor([.64,2.2,.045,.045])
    diff=(p-y)/scale
    direct=fn.smooth_l1_loss(diff,torch.zeros_like(diff),reduction='none')
    point=direct[:,:2].mean()+.15*direct[:,2:].mean()
    if mode=='point' or not len(pairs):return point
    a,b=pairs.T
    target=(y[a]-y[b])[:,:2]/scale[:2]
    pred=(p[a]-p[b])[:,:2]/scale[:2]
    paired=fn.smooth_l1_loss(pred,target)
    # Restrict ordering loss to unequal areas. Do not reward arbitrary
    # permutations of candidates tied after mapping.
    valid=target.abs().gt(1.e-5)
    order=(fn.softplus(-1.8*pred*target.sign())*valid).sum()/valid.sum().clamp_min(1)
    return .55*point+.45*paired+.08*order


@torch.no_grad()
def predict(net,x,cap=512):
    net.eval()
    return torch.cat([net(q) for q in x.split(cap)])


def metrics(pred,truth,rows,which=1):
    choices=[v for v in rows if len(v)>=2]
    t=truth[:,which].numpy()
    p=pred[:,which].numpy()
    pairs=np.asarray([k for s in choices for k in combinations(s,2)],dtype=int)
    assert len(pairs)
    a,b=pairs.T
    varying=np.abs(t[a]-t[b])>.00001
    agreements=(p[a]-p[b])*(t[a]-t[b])
    correct=int((agreements[varying]>0).sum())
    ties=int((agreements[varying]==0).sum())
    kk=np.asarray([v[int(np.argmin(p[v]))] for v in choices])
    best=np.asarray([min(t[v]) for v in choices])
    total=float(t[kk].astype(np.float64).sum())
    optimum=float(best.astype(np.float64).sum())
    return dict(questions=len(choices),pairs=int(varying.sum()),correct=correct,ties=ties,
            agreement=(correct+.5*ties)/max(1,int(varying.sum())),
            optimal=int((t[kk]<=best+1.e-5).sum()),area=total,oracle=optimum,gap=total/optimum-1.)


def evaluate(net,x,table,rows):
    # Reindex just this fold without drawing cache or prediction
    # samples from any other fold.
    p=torch.zeros(len(x),4)
    valid=[j for row in rows for j in row]
    p[valid]=predict(net,x[valid])
    y=labels(table)
    err=p[valid]-y[valid]
    return dict(areas=[metrics(p,y,rows,c) for c in (0,1)],
                mae=err.abs().mean(0).tolist(),rmse=err.square().mean(0).sqrt().tolist())


def quant(net):
    out={}
    for k,t in net.state_dict().items():
        if t.ndim==2:
            out[k],out[k+'.scale']=quantized(t)
        else:out[k]=t
    return out


def restore(path,expected=None):
    check(path.is_file() and not path.is_symlink() and path.stat().st_size<=4194304 and
          (not expected or file_sha(path)==expected),'changed estimator')
    h,state=weights(path)
    check(h['kind']==FORMAT and h['code']==code() and h['step']>=0 and h['precision'] in
          ('float','int8'),'checkpoint')
    net=Critic(**h['network'])
    data={}
    for k,v in net.state_dict().items():
        p=state.pop(k)
        if v.ndim==2 and h['precision']=='int8':
            s=state.pop(k+'.scale')
            check(p.dtype==torch.int8 and s.shape==(len(v),) and s.dtype==torch.float32 and
             bool((s>0).all()),'int8')
            p=p.float()*s[:,None]
        check(v.shape==p.shape and v.dtype==p.dtype and torch.isfinite(p).all(),'parameter')
        data[k]=p
    check(not state,'extra tensors')
    net.load_state_dict(data)
    return net.eval(),h


def checkpoint(path,net,opt,meta):
    params=dict(net.state_dict())
    for i,v in enumerate(net.parameters()):
        for k,x in opt.state[v].items():params[f'optim.{i}.{k}']=x
    return store(path,params,meta)


def resume(path,job,net,opt):
    meta,d=weights(path)
    check(meta['job']==job,'resume job')
    net.load_state_dict({k:d.pop(k) for k in net.state_dict()})
    for i,v in enumerate(net.parameters()):
        for k in ('step','exp_avg','exp_avg_sq'):
            opt.state[v][k]=d.pop(f'optim.{i}.{k}')
    check(not d,'optimizer state')
    return meta


def one(x,t,train,dev,folder,cfg,seed,mode,interruption):
    t0=cpu()
    start=time.monotonic()
    torch.manual_seed(seed)
    net=Critic(cfg['width'],cfg['depth'],mode)
    file=folder/(mode+'-'+str(seed)+'.safetensors')
    origin=file.with_suffix('.base.safetensors')
    compact=file.with_suffix('.int8.safetensors')
    ck=file.with_suffix('.resume.safetensors')
    book=file.with_suffix('.json')
    job=sha(raw([cfg,seed,mode]))
    if book.exists():
        info=json.loads(book.read_bytes())
        check(info['job']==job and [file_sha(q) for q in (origin,file,compact)]==info['hashes'],
            'existing experiment')
        return info
    header=dict(kind=FORMAT,code=code(),dataset=cfg['dataset'],network=net.spec,
                  job=job,seed=seed,precision='float',step=0)
    store(origin,net.state_dict(),header)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=2.e-4,foreach=False)
    y=labels(t)
    if mode=='shuffled':
        rng=np.random.default_rng(seed+45043)
        for row in train:y[row]=y[rng.permutation(row)]
    meta=dict(job=job,epoch=0,steps=0,loss=[],cpu=0.,wall=0.)
    if ck.exists():
        meta=resume(ck,job,net,opt)
        print('resume',mode,seed,meta['epoch'],flush=True)
    consumed=meta['cpu'],meta['wall']
    for e in range(meta['epoch'],0 if mode=='unpriced' else cfg['epochs']):
        net.train()
        opt.param_groups[0]['lr']=cfg['lr']*(.08+.92*math.cos(e*math.pi/(2*cfg['epochs']))**2)
        rng=np.random.default_rng(seed+e*997)
        total=0.
        n=0
        for ids,pairs in pack((train[j] for j in rng.permutation(len(train))),cfg['batch']):
            opt.zero_grad(set_to_none=True)
            z=loss(net(x[ids]),y[ids],pairs,mode)
            check(torch.isfinite(z),'non-finite loss')
            z.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            total+=float(z.detach())*len(ids)
            n+=len(ids)
            meta['steps']+=1
        meta['loss'].append(total/n)
        meta.update(epoch=e+1,cpu=consumed[0]+cpu()-t0,wall=consumed[1]+time.monotonic()-start)
        checkpoint(ck,net,opt,meta)
        print('fit',mode,seed,e+1,n,round(total/n,6),round(meta['cpu'],4),
                resource.getrusage(0).ru_maxrss,flush=True)
        if interruption==e+1:return None
    header['step']=meta['steps']
    store(file,net.state_dict(),header)
    store(compact,quant(net),dict(header,precision='int8'))
    result=evaluate(net,x,t,dev)
    q,h=restore(compact)
    compressed=evaluate(q,x,t,dev)
    answer=dict(meta,hashes=[file_sha(f) for f in (origin,file,compact)],header=header,
              real=result,compact=compressed,count=sum(p.numel() for p in q.parameters()),
              peak=resource.getrusage(0).ru_maxrss)
    tmp=book.with_suffix('.writing')
    tmp.write_bytes(raw(answer)+b'\n')
    tmp.replace(book)
    ck.unlink(missing_ok=True)
    return answer


def main(a):
    freeze()
    head,state=weights(a.data)
    check(head['kind']==SCHEMA and head['code']==data_code() and head['end']<=1024,'features')
    cfg=dict(encoder=head,source=code(),dataset=file_sha(a.data),**{k:getattr(a,k) for k in
                        ('width','depth','epochs','lr','batch')})
    a.out.mkdir(exist_ok=True,parents=True)
    plan=a.out/'config.json'
    if plan.exists():check(plan.read_bytes()==raw(cfg)+b'\n','training plan')
    else:
        with plan.open('xb') as file:file.write(raw(cfg)+b'\n')
    check(0<a.epochs<=256 and 0<a.lr<=.1 and 8<=a.batch<=2048,'config')
    x=state['graph']
    t=state['table']
    train,dev=groups(t)
    truth=labels(t)
    phase=t[:,3:4].float().expand(-1,2)
    heuristic=simple(x[:,:,N:].float())
    controls={k:[metrics(p,truth,dev,w) for w in (0,1)] for k,p in
                  [('phase',phase),('geometry',heuristic)]}
    print(len(train),len(dev),controls,flush=True)
    for s in a.seeds:
        for m in a.modes:
            out=one(x,t,train,dev,a.out,cfg,s,m,a.stop_after)
            if out is None:return
            print('trained',s,m,out['count'],out['compact'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','out'):p.add_argument(k,type=Path)
    for k,v in dict(width=32,depth=2,epochs=12,lr=.003,batch=224,stop_after=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--modes',choices=MODES,nargs='+',default=['joint','bag','linear','point','shuffled'])
    p.add_argument('--seeds',type=int,nargs='+',default=[5131,6901,9539])
    main(p.parse_args())
