"""Fit the same frozen panel to neural and classical models, then replay."""
from surrogate import (torch,Path,options,argparse,run,require,cpu)
from comparison import replay_dev
from types import SimpleNamespace


def fit(a):
    a.out.mkdir(exist_ok=True,parents=True)
    args=vars(a).copy()
    start=cpu()
    models=[]
    specs=[('joint',s,'policy') for s in a.seeds]
    specs+=[('joint',a.seeds[0],'shuffle')]
    specs+=[(k,a.seeds[0],k) for k in a.include]
    for mode,seed,label in specs:
        name=label+('-'+str(seed) if label=='policy' else '')+'.safetensors'
        file=a.out/name
        settings=dict(args,mode=mode,seed=seed,shuffle=label=='shuffle',out=file,complete=a.limit)
        if not (a.resume and file.exists()):run(SimpleNamespace(**settings))
        models.append((label,file))
        print('saved',file.name,round(cpu()-start,3),flush=True)
    replay_dev(SimpleNamespace(**dict(args,limit=a.dev_limit,model=models,
        controls=['size','cover','blend'],feedback=['policy','blend',*a.include],
        headline='policy_adapt',ablate=['policy'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument('out',type=Path)
    p.add_argument('--include',nargs='*',default=['aig','cuts','affine','linear','statistics','kernel'])
    p.add_argument('--seeds',nargs='+',type=int,default=[5171,6513,3571])
    p.add_argument('--lr',type=float,default=.004)
    p.add_argument('--resume',action='store_true')
    for k,v in dict(width=48,epochs=44,batch=16).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    require(0<a.limit<100000 and 0<a.dev_limit<100000 and a.seeds,'set panel sizes')
    fit(a)

