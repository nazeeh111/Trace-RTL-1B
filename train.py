from bench import designs
from flow import candidates,digest
from model import *
import json, time, resource, sys, os

def init(seed):
    r=np.random.default_rng(seed)
    def rand(a,b):
        return (r.standard_normal((a,b))/np.sqrt(a)).astype('f')
    return [rand(256,8)*4,rand(CTX*8,64),np.zeros(64,'f'),rand(64,256),np.zeros(256,'f')]

def step(p,x,y,lr):
    e,w,b,v,c=p
    flat,h,z=forward(p,x)
    g=np.exp(z-z.max(axis=1,keepdims=True))
    g/=g.sum(axis=1,keepdims=True)
    loss=-np.log(g[np.arange(len(y)),y]).mean()
    g[np.arange(len(y)),y]-=1
    g/=len(y)
    dh=(g@v.T)*(1-h*h)
    de=np.zeros_like(e)
    np.add.at(de,x,(dh@w.T).reshape(*x.shape,8))
    for a,grad in zip(p,[de,flat.T@dh,dh.sum(0),h.T@g,g.sum(0)]):
        a-=lr*grad
    return float(loss)

def fit(p,x,y,start,end,seed):
    for i in range(start,end):
        ids=np.random.default_rng(seed+i).integers(len(x),size=128)
        loss=step(p,x[ids],y[ids],.18)
    return loss

def restore(path):
    with np.load(path,allow_pickle=False) as f:
        return [f[f'arr_{i}'] for i in range(5)]

def train(seed):
    src=[candidates(n,o)[0].encode() for n,o in designs('train')]
    assert len(set(src))==len(src)
    x=np.array([context(s[:i]) for s in src for i in range(len(s))])
    y=np.array(list(b''.join(src)))
    p=init(seed)
    start=time.monotonic()
    first=fit(p,x,y,0,100,seed)
    ck=Path('weights')/f'step100-{seed}.npz'
    np.savez('weights/tmp.npz',*p)
    os.replace('weights/tmp.npz',ck)
    q=restore(ck)
    last=fit(q,x,y,100,200,seed)
    sec=time.monotonic()-start
    fit(p,x,y,100,200,seed)
    assert all(np.array_equal(a,b) for a,b in zip(p,q))
    stem=f'weights/{seed}-'
    np.savez(stem+'base.npz',*q)
    export(stem+'base-q8.npz',q)
    rows=json.loads(Path('results/train.json').read_text())['rows']
    for mode in ['sft','ce','area','both']:
        a=[v.copy() for v in q]
        prompts=[]
        labels=[]
        for s in src:
            rs=[r for r in rows if r['sha']==digest(s)]
            assert len(rs)==3 and all('error' not in r for r in rs)
            # Human factorization demonstration plus one pseudo-label per source.
            label=1
            if mode in ('ce','both'):
                safe=[r for r in rs if 'witness' not in r and r['checked']]
                label=safe[-1]['action']
            if mode in ('area','both'):
                label=max(rs,key=lambda r:r.get('gain',-1))['action']
            prompts.extend([context(s)]*2)
            labels.extend([49,48+label])
        for _ in range(30):
            step(a,np.array(prompts),np.array(labels),.04)
        export(stem+mode+'-q8.npz',a)
        if mode=='both': np.savez(stem+'final.npz',*a)
    return dict(seed=seed,parameters=sum(a.size for a in p),unique_bytes=len(y),tokens=25600,
                seconds=sec,tokens_s=25600/sec,loss100=first,loss200=last,recovery_exact=True)

if __name__=='__main__':
    data=[train(i) for i in [11,23,37]]
    r=resource.getrusage(resource.RUSAGE_SELF)
    Path('results/training.json').write_text(json.dumps(dict(runs=data,peak_kib=r.ru_maxrss,cpu_s=r.ru_utime+r.ru_stime),indent=2))
