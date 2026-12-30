"""Independent direct X1 cut-cover nominations on the identical solver pools."""
from nominate import (Path,sha,raw,check,json,cpu,np,Counter,freeze,argparse,
    open_source,read,solver,solution,task,create,commit,code as ranking)
from cutmap import code as mapper,mapcuts,matches


def code():return sha(Path(__file__).read_bytes()+(mapper()+ranking()).encode())


def order(requests,pools,default,cap,copies,top=0):
    check(0<=top<=16 and len(requests)==len(pools)==len(default),'pools')
    flat=[(len(p.inputs),z) for (p,_),v in zip(requests,pools,strict=True) for z in v]
    prices=mapcuts(flat,copies,cap)[:,0]
    results=[]
    i=0
    for pool,prior in zip(pools,default,strict=True):
        leaders={p:j for j,p in enumerate(prior)}
        check(len(set(pool))==len(pool) and set(leaders)<=set(pool),'unpaired programs')
        n=top or len(prior)
        ids=sorted(range(len(pool)),key=lambda j:(prices[i+j],leaders.get(pool[j],len(prior)),j))
        results.append([pool[j] for j in ids[:n]])
        i+=len(pool)
    return results


def main(a):
    freeze()
    db,h=open_source(a.pool)
    check(h['code']==solver(),'pool version')
    methods={f'cut{n}':dict(engine=code(),max_leaves=n) for n in (3,4)}
    dst=create(a.out,dict(code=ranking(),pool=sha(raw(h)),methods=methods,copies=a.copies))
    seconds=Counter()
    t=cpu()
    matches()
    print('setup',cpu()-t,flush=True)
    for i in range(1024,1216,8):
        r=read(db,i)
        check(r and r['i']==i,'incomplete pool')
        src=sha(raw(r['rows']))
        v=read(dst,i)
        if v is None:
            requests=[(task(v['profile'])[1],10) for v in r['rows']]
            pools=[[solution(z).verify(p) for z in row['programs']]
                for row,(p,l) in zip(r['rows'],requests,strict=True)]
            default=[[choices[j] for j in item['baseline']]
                for item,choices in zip(r['rows'],pools,strict=True)]
            predictions={}
            for name,info in methods.items():
                t=cpu()
                answers=order(requests,pools,default,info['max_leaves'],a.copies)
                sec=cpu()-t
                ids=[[v.index(z) for z in ans] for v,ans in zip(pools,answers,strict=True)]
                check(all(len(group)==len(s) for group,s in zip(ids,default,strict=True)),'different budget')
                predictions[name]=dict(order=ids,seconds=sec)
            v=dict(source=src,results=predictions)
            commit(dst,i,v)
        check(v['source']==src,'different contestants')
        seconds.update({k:x['seconds'] for k,x in v['results'].items()})
        print(i,{k:round(y,4) for k,y in seconds.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('pool','out'):p.add_argument(k,type=Path)
    p.add_argument('--copies',choices=(1,4),type=int,default=4)
    main(p.parse_args())
