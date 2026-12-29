"""Separate precision loss from the change in an activation's batch.

Compare identical signed 8-bit weights with float activations, dynamic
batch scaling, or a separate activation scale for every input vector.
Explicit signed products accumulate into int32. Weight-only loading is
a diagnostic. All energy sums and nonlinearities stay in float.
"""
from speculate import (code as engine,Conditional,torch,nn,commands,replace,raw,sha,load,read,
                  math,require,cpu,Path,write,time,json,np,pack,Counter)
from fit_speculate import arguments,argparse,dataset,stats,display
from dataclasses import replace as modify


def code():return sha(Path(__file__).read_bytes()+engine().encode())


class TokenLinear(nn.Module):
    def __init__(self,q,s,b):
        super().__init__()
        require(q.dtype==torch.int8 and (s>0).all() and len(q)==len(s) and q.shape[1]<65536,'byte shape')
        self.register_buffer('q',q.contiguous())
        self.register_buffer('s',s)
        self.register_buffer('bias',b)

    def forward(self,x):
        scale=x.abs().amax(-1,keepdim=True).clamp_min(1.e-9)/127
        u=(x/scale).round().clamp_(-127.,127.).to(torch.int8)
        flat=u.reshape(-1,u.shape[-1]).contiguous()
        if hasattr(torch,'_int_mm'):
            z=torch._int_mm(flat,self.q.T)
        else:z=flat.int()@self.q.int().T
        return z.view(*x.shape[:-1],len(self.s)).float()*(scale*self.s)+self.bias


def variant(f,mode):
    if mode=='float':return load(f/'last.safetensors')[0]
    if mode=='dynamic':return load(f/'int8.safetensors')[0]
    path=f/'int8.safetensors'
    info,params=read(path)
    require(info['kind']=='obligation-pair' and info['code']==engine() and
          info['precision']=='int8' and torch.equal(params['vocab'],commands()) and
          all(torch.isfinite(v).all() for v in params.values()),'export')
    net=Conditional(**info['cfg'])
    variants={}
    require(mode in ('bytes','row'),'inference mode')
    for key,module in net.named_modules():
        if not isinstance(module,nn.Linear):continue
        q=params.pop(key+'.int8')
        s=params.pop(key+'.scale')
        op=TokenLinear(q,s,params[key+'.bias'])
        params[key+'.weight']=q.float()*s[:,None]
        if mode=='row':variants[key]=op
    net.load_state_dict(params)
    for key,module in variants.items():replace(net,key,module)
    return net.eval()


def crop(ex,k):
    return modify(ex,indices=ex.indices[:k],costs=ex.costs[:k],masks=ex.masks[:k],
            moments=ex.moments[:k],teacher=ex.teacher[:k],mapped={})


@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=cpu()
    _,dev,sig,budget=dataset(a)
    meta,_=read(a.model/'int8.safetensors')
    require(meta['meta']['data']==sig,'validation set differs from model')
    report={}
    baseline=[]
    for method in ('float','bytes','dynamic','row'):
        model=variant(a.model,method)
        meter=Counter()
        stability=[]
        totals=Counter()
        start=cpu()
        for j,ex in enumerate(dev):
            solo=crop(ex,ex.blind)
            group=[dev[j//2*2],*dev[j//2*2+1:j//2*2+2]]
            n=sum(len(q.indices) for q in group[:j%2])
            batch=model(*pack(group))
            if j%2==0:stats(group,batch,meter)
            y=model(*pack([solo]))
            if method=='float':baseline.append(y)
            aligned=baseline[j]
            surprise={}
            for i,k in enumerate(('structural','mapping','slack')):
                v=y[i]
                alt=batch[i][n:n+ex.blind]
                ref=aligned[i]
                move=(ref-v).abs()
                shift=(alt-v).abs()
                if method=='row':require(float(shift.max())<1.e-5,'batch dependence')
                surprise[k]=[float(move.mean()),float(move.max()),float(shift.max()),
                 int(v.argmin()!=ref.argmin()),int(alt.argmin()!=v.argmin())]
                totals[k+'.error']+=float(move.mean())/len(dev)
                totals[k+'.changed']+=int(v.argmin()!=ref.argmin())
                totals[k+'.packing']+=int(alt.argmin()!=v.argmin())
            stability.append(dict(id=ex.id,comparison=surprise))
        report[method]=dict(evaluation=dict(meter),cpu=cpu()-start,rows=stability,summary=dict(totals))
        print(method,display(dict(stats=meter,loss=0)),dict(totals),round(cpu()-start,4),flush=True)
    write(a.out,dict(model=sha((a.model/'int8.safetensors').read_bytes()),results=report,code=code(),
              data=sig,counts=budget,cpu=cpu()-t))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','out'):p.add_argument(name,type=Path)
    run(arguments(p))
