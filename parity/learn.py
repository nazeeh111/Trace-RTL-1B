"""Listwise learning from competing counterfactual gate continuations."""
from pathlib import Path
import numpy as np,time,json,sys,resource,os

def encode(x):
    return np.sign(x)*np.log1p(abs(x))

def soft(z):
    t=np.exp(z-z.max(1,keepdims=True))
    return t/t.sum(1,keepdims=True)

def forward(p,x):
    hs=[x]
    for j in range(0,len(p),2):
        z=hs[-1]@p[j]+p[j+1]
        hs.append(np.tanh(z) if j+2<len(p) else z)
    return hs

def train(src,arch,seed,epochs,folder):
    t=time.monotonic()
    width=8 if arch=='local' else 32
    raw=np.concatenate([np.fromfile(src/f'{i}.bin',dtype='f').reshape(-1,12,33) for i in range(1,5)])
    x=encode(raw[:,:,:width])
    y=raw[:,:,32]
    del raw
    # Last shard is a separate RNG stream, used for validation only.
    stop=len(y)*3//4
    mu=x[:stop].mean((0,1),dtype='d').astype('f')
    std=x[:stop].std((0,1),dtype='d').astype('f').clip(.15)
    x=(x-mu)/std
    targets=soft(y*2.)
    rng=np.random.default_rng(seed)
    dims=[width]+([] if arch=='linear' else [128,64,32] if arch=='wide' else [64,32])+[1]
    p=[]
    for i,j in zip(dims,dims[1:]):
        p.extend([(rng.normal(size=(i,j))/np.sqrt(i)).astype('f'),np.zeros(j,'f')])
    mom=[np.zeros_like(a) for a in p]
    var=[np.zeros_like(a) for a in p]
    name=folder/f'{arch}-{seed}'
    ck=name.with_suffix('.state')
    start=0;steps=0;log=[]
    if ck.exists():
        with np.load(ck,allow_pickle=False) as saved:
            for i,a in enumerate(p+mom+var):a[:]=saved[f'arr_{i}']
            start=int(saved['epoch']);steps=int(saved['steps']);log=json.loads(str(saved['log']))
    def metrics(z):
        ix=z.argmax(1)
        regret=y[stop:].max(1)-y[stop:][np.arange(len(ix)),ix]
        return dict(regret=float(regret.mean()),hit=float((regret<1e-4).mean()))
    for epoch in range(start,epochs):
        indices=np.random.default_rng(seed+epoch).permutation(stop)
        for i in range(0,stop,192):
            ix=indices[i:i+192]; steps+=1
            hs=forward(p,x[ix].reshape(-1,width))
            grad=((soft(hs[-1].reshape(-1,12))-targets[ix])/len(ix)).reshape(-1,1)
            for j in range(len(p)-2,-1,-2):
                g=[hs[j//2].T@grad,grad.sum(0)]
                if j:grad=(grad@p[j].T)*(1-hs[j//2]**2)
                for k,d in enumerate(g,j):
                    mom[k]=.9*mom[k]+.1*d
                    var[k]=.999*var[k]+.001*d*d
                    p[k]-=.003*np.sqrt(1-.999**steps)/(1-.9**steps)*mom[k]/(np.sqrt(var[k])+1e-7)
        m=metrics(forward(p,x[stop:].reshape(-1,width))[-1].reshape(-1,12))
        log.append(m)
        print(arch,seed,epoch,m,flush=True)
        with open(str(ck)+'.tmp','wb') as f:np.savez(f,*p,*mom,*var,epoch=epoch+1,steps=steps,log=json.dumps(log))
        os.replace(str(ck)+'.tmp',ck)
    np.savez(str(name)+'.npz',*p,mu=mu,std=std)
    q={'mu':mu,'std':std}
    for j,a in enumerate(p):
        scale=np.float32(max(abs(a).max(),1e-9)/127)
        q['q'+str(j)]=np.rint(a/scale).astype('int8');q['s'+str(j)]=scale
    np.savez(str(name)+'-q8.npz',**q)
    r=resource.getrusage(resource.RUSAGE_SELF)
    quant=[q[f'q{j}']*q[f's{j}'] for j in range(len(p))]
    report=dict(history=log,validation_q8=metrics(forward(quant,x[stop:].reshape(-1,width))[-1].reshape(-1,12)),
        greedy=metrics(x[stop:,:,0]),train=stop,validation=len(y)-stop,parameters=sum(a.size for a in p),
        wall=time.monotonic()-t,cpu=r.ru_utime+r.ru_stime,rss_kib=r.ru_maxrss)
    Path(str(name)+'.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    root=Path(sys.argv[1])
    folder=Path('models');folder.mkdir(exist_ok=True)
    train(root,sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),folder)
