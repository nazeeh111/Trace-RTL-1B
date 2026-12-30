"""Rank solver witnesses with zero calls to technology mapping.

This module is deliberately independent of the measured-pool database.
Ties favor the solver's incumbent(s), then original submission order.
Deduplicate only identical signed programs. When emulating a baseline's
budget, allow as many submissions as the original pair of beam runs.
"""
from critic import (Path,sys,sha,raw,check,torch,json,np,predict,restore,file_sha,
        encode,N,F,cpu,resource,Counter,freeze,argparse,code as trained,simple)
from landscape import open_source,read,code as solver,solution,task,create,commit
from polarity import cost,code as polarity
from proposals import portable
from types import SimpleNamespace
from collections import OrderedDict

RULES=('default','gates','aig','phase','weighted','geometry','depth','shuffle')


def code():return sha(Path(__file__).read_bytes()+(trained()+solver()+polarity()).encode())


def definition(paths=(),expected=()):
    if not paths:return None
    checks=list(expected) or [None]*len(paths)
    models=[]
    refs=[]
    for p,d in zip(paths,checks,strict=True):
        net,head=restore(Path(p),d)
        check(head['precision']=='int8' and head['step']>0,'signed estimator')
        models.append(net)
        refs.append(dict(digest=file_sha(Path(p)),meta=head))
    return SimpleNamespace(models=models,refs=refs)


def features(items):
    x=np.zeros((len(items),N,F),dtype=np.int8)
    for i,(n,z) in enumerate(items):encode(n,z,x[i])
    return torch.from_numpy(x)


@torch.no_grad()
def score(items,method,contexts=None,width=4):
    check(width in (1,4),'unseen price range')
    q=0 if width==1 else 1
    if method=='gates':v=[len(z.gates) for n,z in items]
    elif method=='aig':v=[sum(1+2*(k==4) for a,b,k in z.gates) for n,z in items]
    elif method=='phase':v=cost(items,1)
    elif method=='weighted':v=cost(items,width)
    elif method=='shuffle':
        v=[int(sha(raw([n,portable(z)]))[:10],16) for n,z in items]
    elif method=='geometry':
        v=simple(features(items)[:,:,N:].float())[:,q].numpy()
    elif method=='depth':
        p=features(items)[:,:,N:]
        v=(10000*p[:,:,6].int().amax(1)).numpy()+cost(items,width)
    else:
        check(method=='network' and contexts and contexts.models,'missing graph model')
        x=features(items)
        pred=torch.stack([predict(net,x) for net in contexts.models]).mean(0)
        v=pred[:,q].numpy()
    y=np.asarray(v,dtype=float)
    check(y.shape==(len(items),) and np.isfinite(y).all(),'nonfinite ranking')
    return y


def order(requests,pools,default,method,contexts=None,width=4,top=0):
    check(0<=top<=16 and len(requests)==len(pools)==len(default),'pools')
    options=[set(v) for v in pools]
    base=[set(v) for v in default]
    check(all(s<=o and len(o)==len(v) and bool(s)==bool(o) for s,o,v in
                   zip(base,options,pools,strict=True)),'invalid options')
    if method=='default':return default
    flat=[(len(p.inputs),z) for (p,_),v in zip(requests,pools,strict=True) for z in v]
    if not flat:return default
    prices=score(flat,method,contexts,width)
    results=[]
    i=0
    for pool,prior in zip(pools,default,strict=True):
        leaders={p:j for j,p in enumerate(prior)}
        n=top or len(prior)
        ids=sorted(range(len(pool)),key=lambda j:(prices[i+j],leaders.get(pool[j],len(prior)),j))
        results.append([pool[j] for j in ids[:n]])
        i+=len(pool)
    return results


def rank(r,methods,copies):
    requests=[(task(v['profile'])[1],10) for v in r['rows']]
    pools=[[solution(z).verify(p) for z in row['programs']]
                for row,(p,l) in zip(r['rows'],requests,strict=True)]
    default=[[choices[j] for j in item['baseline']] for item,choices in zip(r['rows'],pools,strict=True)]
    predictions={}
    for k,graph in methods.items():
        t=cpu()
        answers=order(requests,pools,default,'network' if graph else k,graph,copies)
        seconds=cpu()-t
        ids=[[v.index(z) for z in ans] for v,ans in zip(pools,answers,strict=True)]
        check(all(len(group)==len(s) for group,s in zip(ids,default,strict=True)),'different budget')
        predictions[k]=dict(order=ids,seconds=seconds)
    return predictions


def run(a):
    freeze()
    db,h=open_source(a.pool)
    check(h['code']==solver(),'pool version')
    methods={k:None for k in RULES} if a.rules else {}
    for p in a.estimator:
        k=p.name.split('.')[0]
        check(k not in methods,'same name')
        methods[k]=definition([p])
    if a.ensemble:methods['ensemble']=definition(a.ensemble)
    check(methods,'no methods')
    metadata={k:v.refs if v else None for k,v in methods.items()}
    dst=create(a.out,dict(code=code(),pool=sha(raw(h)),methods=metadata,copies=a.copies))
    seconds=Counter()
    for i in range(1024,1216,8):
        r=read(db,i)
        check(r and r['i']==i,'incomplete pool')
        src=sha(raw(r['rows']))
        v=read(dst,i)
        if v is None:
            v=dict(source=src,results=rank(r,methods,a.copies))
            commit(dst,i,v)
        check(v['source']==src,'different contestants')
        seconds.update({k:x['seconds'] for k,x in v['results'].items()})
        print(i,{k:round(y,4) for k,y in seconds.items()},resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('pool','out'):p.add_argument(k,type=Path)
    p.add_argument('--rules',action='store_true')
    p.add_argument('--copies',choices=(1,4),type=int,default=4)
    for k in ('estimator','ensemble'):p.add_argument('--'+k,type=Path,nargs='+',default=[])
    run(p.parse_args())
