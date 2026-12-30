"""Train and export an integer policy for the inner loop of native search.

The 64 transition coordinates include stable control bits and losses of
compatibility with each marginal and parity. Quantization uses integer
activations in [0,127] and signed 8-bit weights, with explicit bias and
two divisors. The search consumes no Python or floating-point callbacks.
"""
from decisions import (Path,HERE,STUDY,torch,np,sha,raw,json,check,resource,os,sqlite3,C,
        argparse,cpu,Counter,defaultdict,freeze,task,read,code as source,F,H,lru_cache,
        observe,arrays)
from safetensors.torch import load_file,save_file
from safetensors import safe_open
from torch import nn
from torch.nn import functional as fn
import math


def code():return sha(Path(__file__).read_bytes()+source().encode())


@lru_cache(1)
def native():
    dll=C.CDLL(str(HERE/'_drive.so'))
    dll.price_steps.argtypes=[C.c_int]+[C.c_void_p]*3
    dll.price_steps.restype=C.c_int
    dll.search_steps.argtypes=[C.c_int]*9+[C.c_void_p]*5
    dll.search_steps.restype=C.c_int
    return dll


class Force(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(F,H)
        self.readout=nn.Linear(H,1,bias=False)

    def forward(self,x):
        v=self.input(x.float()/64.).clamp(0,127./32.)
        return self.readout(v).squeeze(-1)


def scale(w):
    return 2**max(1,min(14,math.floor(math.log2(127/max(1.e-9,float(w.abs().max()))))))


@torch.no_grad()
def quantize(net):
    a=net.input.weight
    b=net.input.bias
    z=net.readout.weight
    left=scale(a)
    right=scale(z)
    convert=lambda w,s:torch.round(w*s).clamp(-127,127).to(torch.int8)
    return dict(kernel=convert(a.T,left).contiguous(),output=convert(z.flatten(),right),
                bias=torch.round(b*left*64).to(torch.int32),
                divisors=torch.tensor([2*left,right//2],dtype=torch.int32))


def packed(weights):
    for name,shape in dict(kernel=(F,H),output=(H,),bias=(H,),divisors=(2,)).items():
        v=weights[name]
        check(v.shape==shape and v.dtype==(torch.int8 if name in ('kernel','output') else torch.int32),
            'bad weight shape')
    out=np.concatenate([weights[k].flatten().numpy() for k in ('kernel','bias','output','divisors')])
    check(out.dtype==np.int32 and out.shape==(F*H+2*H+2,) and
          np.max(np.abs(out[F*H:F*H+H].astype('i8')))<=1048576 and
          np.all((out[-2:]>=1)&(out[-2:]<=65536)),'bad weight format')
    return out


def native_score(weights,x):
    w=packed(weights)
    a=np.ascontiguousarray(x)
    check(a.dtype==np.int8 and a.shape[-1]==F,'bad inputs')
    pred=np.zeros(a.shape[:-1],np.int32)
    check(native().price_steps(pred.size,a.ctypes.data,w.ctypes.data,pred.ctypes.data)==1,'score kernel')
    return pred


def reference(weights,x):
    # Int64 reference, independent of the SIMD reduction order.
    p,q=weights['divisors'].tolist()
    z=x.long()@weights['kernel'].long()+weights['bias'].long()
    z=torch.div(z+p//2,p,rounding_mode='floor').clamp(0,127)
    y=z@weights['output'].long()
    return torch.div(y,q,rounding_mode='trunc').clamp(-4096,4096)


def load(path,digest=None):
    if digest:check(sha(path.read_bytes())==digest,'model digest changed')
    with safe_open(path,framework='pt') as f:
        info=json.loads(f.metadata()['schema'])
    check(info['code']==code() and info['format'] in ('fp32','int8'),'incompatible policy')
    obj=load_file(path)
    if info['format']=='fp32':
        net=Force().eval()
        net.load_state_dict(obj,strict=True)
        check(all(torch.isfinite(q).all() for q in net.state_dict().values()),'bad parameters')
        return net,info
    packed(obj)
    return obj,info


def write(path,net,fmt,step,job,seed):
    meta=dict(code=code(),step=step,format=fmt,job=job,seed=seed)
    data=net.state_dict() if fmt=='fp32' else quantize(net)
    tmp=path.with_suffix('.writing')
    save_file(data,tmp,metadata={'schema':raw(meta).decode()})
    os.replace(tmp,path)
    return sha(path.read_bytes())


def open_groups(path,end):
    d=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    spec=json.loads(d.execute('select stamp from settings where i=0').fetchone()[0])
    check(spec['code']==source() and end<=1024 and end%8==0 and end>=40,'bad data')
    k=spec['samples']
    kmap=d.execute('select i,hash from batches where i<? order by i',(end,)).fetchall()
    check([i for i,h in kmap]==list(range(0,end,8)),'missing training group')
    groups=[[],[]]
    total=[Counter(),Counter()]
    for i,h in kmap:
        (x,y,r),stats=read(d,i,k)
        s=int((i//8)%5==4)
        # A private copy avoids writable aliases of the compressed archive.
        groups[s].append(tuple(torch.from_numpy(v.copy()) for v in (x,y,r)))
        total[s].update(stats)
    d.close()
    return groups,dict(spec=spec,payload=sha(raw(kmap)),totals=total)


def supervised(scores,y):
    valid=y>0
    target=y==2
    logits=scores.masked_fill(~valid,-1.e5)
    # Average the log losses of all valid witnesses. A single easy gate
    # cannot starve the remaining demonstrated continuations of gradient.
    return -((logits.log_softmax(1)*target).sum(1)/target.sum(1)).mean()


@torch.inference_mode()
def evaluate(agent,dev,quant=False):
    total=Counter()
    rows=0
    for x,y,r in dev:
        for ii in torch.arange(len(x)).split(1024):
            if quant:
                pred=torch.from_numpy(native_score(agent,x[ii].numpy()))
                if rows==0:
                    exact=reference(agent,x[ii][:128])
                    check(torch.equal(exact,pred[:len(exact)]),'integer inference disagrees')
                pred=pred.float()/64.
            else:pred=agent(x[ii])
            labels=y[ii]
            valid=labels>0
            tie=labels==2
            low=r[ii].int().masked_fill(~valid,100000).amin(1,keepdim=True)
            cheap=(r[ii]==low)&valid
            high=pred.masked_fill(~valid,-1.e6).amax(1,keepdim=True)
            chosen=(pred==high)&valid
            # Fractional credit for ties. Choosing the first column would
            # reveal the training label in these serialized groups.
            total.update(accuracy=float(((tie&chosen).sum(1)/chosen.sum(1)).double().sum()),
                  default=float(((tie&cheap).sum(1)/cheap.sum(1)).double().sum()),
                  ambiguous=int((chosen.sum(1)>1).sum()),loss=float(supervised(pred,labels))*len(ii))
            rows+=len(ii)
    return dict(rows=rows,**{k:v/rows for k,v in total.items()})


def train_one(groups,dev,a,seed,job,dst):
    t=cpu()
    torch.manual_seed(seed)
    net=Force()
    gen=torch.Generator().manual_seed(seed*53+41)
    files={'start':write(dst.with_suffix('.base.safetensors'),net,'fp32',0,job,seed)}
    fit=list(groups)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.012)
    curve=[]
    init=evaluate(net,dev)
    for epoch in range(1,a.epochs+1):
        net.train()
        total=0.
        n=0
        for j in torch.randperm(len(fit),generator=gen).tolist():
            x,y,r=fit[j]
            ii=torch.randperm(len(x),generator=gen)
            for b in ii.split(a.batch):
                u=y[b]
                if a.shuffled:
                    order=torch.rand(u.shape,generator=gen).masked_fill(u==0,2.).argsort(1)
                    u=u.gather(1,order)
                loss=supervised(net(x[b]),u)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                total+=float(loss.detach())*len(b)
                n+=len(b)
        curve.append(total/n)
        if epoch%3==0 or epoch in (1,a.epochs):
            check_step=dst.with_suffix('.progress.safetensors')
            write(check_step,net,'fp32',epoch,job,seed)
            print('train',seed,epoch,n,round(total/n,6),round(cpu()-t,4),
                  resource.getrusage(0).ru_maxrss,flush=True)
    results={}
    for q in ('fp32','int8'):
        path=dst.with_suffix('.'+q+'.safetensors')
        files[q]=write(path,net,q,a.epochs,job,seed)
        obj,meta=load(path,files[q])
        results[q]=evaluate(obj,dev,q=='int8')
    return dict(job=job,seed=seed,parameters=sum(z.numel() for z in net.parameters()),files=files,
        initial=init,history=curve,results=results,cpu=cpu()-t)


def main(a):
    freeze()
    t=cpu()
    (fit,dev),data=open_groups(a.source,a.end)
    a.out.mkdir(exist_ok=True,parents=True)
    desc=a.out/'job.json'
    cfg=json.loads(raw(dict(code=code(),source=data,
             config={k:v for k,v in vars(a).items() if not isinstance(v,Path)})))
    if desc.exists():check(json.loads(desc.read_bytes())==cfg,'different job')
    else:desc.write_bytes(raw(cfg)+b'\n')
    job=sha(raw(cfg))
    print('start',job,data['totals'],round(cpu()-t,5),flush=True)
    for seed in a.seeds:
        dst=a.out/('policy'+str(seed)+'.json')
        report=json.loads(dst.read_bytes()) if dst.exists() else train_one(fit,dev,a,seed,job,dst)
        check(report['job']==job and report['seed']==seed,'different training')
        for key,suffix in [('start','base'),('fp32','fp32'),('int8','int8')]:
            model,meta=load(dst.with_suffix('.'+suffix+'.safetensors'),report['files'][key])
            check(meta['job']==job and meta['seed']==seed,'different checkpoint')
            metrics=evaluate(model,dev,key=='int8')
            expected=report['initial'] if key=='start' else report['results'][key]
            check(expected==metrics,'score replay')
        tmp=dst.with_suffix('.writing')
        tmp.write_bytes(raw(report)+b'\n')
        os.replace(tmp,dst)
        print('done',seed,report['results'],round(cpu()-t,3),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','out'):p.add_argument(key,type=Path)
    for k,v in dict(end=1024,epochs=18,batch=512,lr=.008).items():
        p.add_argument('--'+k,default=v,type=type(v))
    p.add_argument('--shuffled',action='store_true')
    p.add_argument('--seeds',type=int,nargs='+',default=[1447,1907,2579])
    main(p.parse_args())
