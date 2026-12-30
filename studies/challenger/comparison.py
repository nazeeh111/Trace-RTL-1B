"""Measure equal-budget submissions. Aggregate only across complete sources.

The fallback is the conventional static bit program with a Brent-Kung
prefix and the same outer integration. It is charged once outside the
three-slot budget to define a shared starting area for every method.
A failed or larger submission never increases the reported saving.
"""
from cohort import (Field,Site,Path,sha,raw,require,read,parents,cpu,resource,time,
    json,Counter,np,torch,argparse,library,outcome,stamp,db_open,save,zlib,gc,
    safe_verify,rtl,measure,processor,code as compiler)
from ballot import (advisors,reported,Jurors,decisions,code as voting)
from potential_cost import Cache,material,signature
import exhaust
from dataclasses import dataclass
import itertools
import math
import tempfile
import subprocess


def code():return sha(Path(__file__).read_bytes()+(compiler()+voting()+exhaust.code()).encode())


def passed(v):
    return all(k in v for k in ('area','slack')) and v['slack']>=0 and v['area']>0


def best(vals,ids):
    return min((h for h in ids if passed(vals[h])),key=lambda h:vals[h]['area'],default=None)


def benefits(record):
    rates={}
    ok={}
    vals=record['metrics']
    h=record['reference']
    for k,ids in record['nominated'].items():
        require(len(ids)==3,'wrong budget')
        winner=best(vals,ids)
        rate=0.
        if winner and passed(vals[h]):rate=max(0.,100.*(1.-vals[winner]['area']/vals[h]['area']))
        rates[k]=rate
        ok[k]=winner
    return rates,ok


def paired(values,ref):
    delta=values-ref
    n=len(delta)
    rng=np.random.default_rng(55071)
    z=delta[rng.integers(n,size=(20000,n))].mean(1)
    win,lose=int((delta>1.e-9).sum()),int((delta<-1.e-9).sum())
    m=win+lose
    p=min(1.,2*sum(math.comb(m,j) for j in range(min(win,lose)+1))/2**m)
    lo,hi=np.percentile(z,(2.5,97.5)).tolist()
    return dict(points=float(delta.mean()),interval=[lo,hi],wins=win,ties=n-m,losses=lose,signp=p)


def aggregate(rows,target=None):
    require(rows and len({r['parent'] for r in rows})==len(rows),'empty or duplicate')
    labels=sorted(rows[0]['nominated'])
    results=[benefits(x) for x in rows]
    require(all(sorted(a)==labels for a,b in results),'different arms')
    gains={k:np.array([a[k] for a,b in results]) for k in labels}
    summary={}
    for k in labels:
        data=gains[k]
        selected=[v[k] for u,v in results]
        first=[x['nominated'][k][0] for x in rows]
        meta=dict(mean=float(data.mean()),median=float(np.median(data)),
            improved=int((data>0).sum()),feasible=sum(t is not None for t in selected),
            timely_first=sum(passed(t['metrics'][h]) for t,h in zip(rows,first,strict=True)))
        if all('plans' in t for t in rows):
            meta['dual_best']=sum(h is not None and not isinstance(t['plans'][h]['cell'],str)
                for t,h in zip(rows,selected,strict=True))
            meta['dual_proposed']=sum(sum(not isinstance(t['plans'][h]['cell'],str) for h in t['nominated'][k])
                                      for t in rows)
        if target:meta['target_minus_this']=paired(gains[target],data)
        summary[k]=meta
    return dict(count=len(rows),eligible=sum(passed(r['metrics'][r['reference']]) for r in rows),
        implementations=sum(len(x['metrics']) for x in rows),methods=summary)


def show(rows,target=None):
    stats=aggregate(rows,target)
    print('cases',len(rows),'eligible',stats['eligible'],'measured',stats['implementations'],flush=True)
    for k,v in sorted(stats['methods'].items(),key=lambda k:-k[1]['mean']):
        t=v.get('target_minus_this')
        brief=[] if not t else [round(t['points'],4),tuple(round(x,4) for x in t['interval']),
                               [t[q] for q in ('wins','ties','losses')], round(t['signp'],5)]
        print(k,round(v['mean'],4),v['improved'],v['feasible'],v['timely_first'],v.get('dual_best'),*brief,flush=True)
    return stats


def options(p):
    p.add_argument('--model',nargs=2,action='append',default=[])
    p.add_argument('--feedback',nargs='*',default=[])
    p.add_argument('--ablate',nargs='*',default=[])
    p.add_argument('--headline')
    p.add_argument('--controls',nargs='*',default=['size','cover','blend'])


def policies(a,models):
    names=a.controls+list(models)
    require(len(set(names))==len(names) and set(a.feedback+a.ablate)<=set(names),'method identities')
    return names,a.feedback,a.ablate


def replay_dev(a):
    start=cpu()
    models,identity=advisors(a.model)
    cache=Cache(a.cache)
    raw=material(a.dev,dict(parents(a.book,'dev')),cache,limit=a.limit)
    cache.close()
    rows=[]
    names,serial,ablate=policies(a,models)
    for panel in raw:
        v=Jurors.measured(panel,models)
        def observe(keys):return {h:panel.row['metrics'][h] for h in keys}
        picks,metrics=decisions(v,names,serial,observe,ablate)
        rows.append(dict(parent=panel.parent,plans=panel.row['plans'],nominated=picks,
                  metrics=metrics,reference=panel.hashes[1]))
    print('dev',signature(raw),round(cpu()-start,3),'used sampled entries',flush=True)
    show(rows,a.headline)


def run_case(i,row,lib,models,a):
    t=cpu()
    site=Site.synthetic(row)
    field=Field(site,lib).explore()
    r=Jurors.explore(field,models)
    names,feedback,ablate=policies(a,models)
    ref=next(h for p,h in field.history if p==dict(cell='static',tree='bk'))
    hashes=r.signature()
    planning=cpu()-t
    proof={}
    timing=Counter()
    def observe(keys):
        start=cpu()
        proof.update(field.check(keys))
        timing['proof']+=cpu()-start
        s=cpu()
        values=outcome({h:field.graph[h] for h in keys})
        timing['implementation']+=cpu()-s
        return values
    picks,metrics=decisions(r,names,feedback,observe,ablate)
    if a.tables:
        ordered=[h for plan,h in field.history]
        picks.update(exhaust.fixed(ordered,site.w,a.tables))
    outstanding=({ref}|set(itertools.chain.from_iterable(picks.values())))-metrics.keys()
    if outstanding:metrics.update(observe(sorted(outstanding)))
    require(set(metrics)==proof.keys() and all('area' in v for v in metrics.values()),'mapping failure')
    data=dict(parent=row['digest'],i=i,width=row['width'],family=row['family'],reference=ref,
           panel=field.seal(),plans=field.plan,forecast=hashes,metrics=metrics,nominated=picks,
           proof=proof,queries=field.queries,unique=len(field.graph),cost=dict(timing),planning=planning,
           cpu=cpu()-t)
    return data,{h:field.graph[h] for h in metrics}


def collect(a):
    models,identities=advisors(a.model)
    rows=parents(a.book,a.split)
    a.tables=exhaust.read_tables(a.fixed) if a.fixed else None
    require(a.stop>=a.start>=0 and a.stride>0,'invalid slice')
    setup=dict(engine=code(),parents=sha(raw(rows)),split=a.split,tech=stamp(),models=identities,
               actions=policies(a,models),target=a.headline,fixed=sha(a.fixed.read_bytes()) if a.fixed else None)
    db=db_open(a.out,setup)
    begin=cpu()
    start=time.monotonic()
    print(sha(raw(setup)),setup,len(rows),flush=True)
    lib=library()
    results=[]
    for i,row in rows[a.start:a.stop:a.stride]:
        old=db.execute('select parent,item from records where idx=?',(i,)).fetchone()
        if old:
            require(old[0]==row['digest'],'wrong source')
            x=json.loads(zlib.decompress(old[1]))
        else:
            x,pool=run_case(i,row,lib,models,a)
            save(db,i,x,pool)
        results.append(x)
        if len(results)<=3 or len(results)%5==0:
            print(i,len(results),sum(len(z['metrics']) for z in results),round(cpu()-begin,3),
                  round(time.monotonic()-start,2),resource.getrusage(0).ru_maxrss,flush=True)
            gc.collect()
    db.close()
    show(results,a.headline)


def inspect(a):
    db=db_open(a.out)
    cfg=json.loads(db.execute('select meta from job').fetchone()[0])
    records=[json.loads(zlib.decompress(b)) for b, in db.execute('select item from records order by idx')]
    db.close()
    require(cfg['engine']==code() and cfg['tech']==stamp(),'incompatible audit')
    rows=parents(a.book,cfg['split'])
    require(sha(raw(rows))==cfg['parents'],'changing population')
    if not a.partial:
        require([x['i'] for x in records]==[i for i,r in rows],'incomplete population')
    lookup=dict(rows)
    for x in records:
        r=lookup[x['i']]
        require(x['parent']==r['digest'] and x['family']==r['family'] and x['width']==r['width'],
                'source metadata')
        due={x['reference']}|set(itertools.chain.from_iterable(x['nominated'].values()))
        require(due==x['metrics'].keys()==x['proof'].keys() and due<=x['plans'].keys() and
                all(isinstance(x['proof'][k],int) and x['proof'][k]>0 for k in due),'plan mismatch')
    report=show(records,cfg['target'])
    report['by_family']={f:aggregate([r for r in records if r['family']==f],cfg['target'])
                         for f in sorted(set(x['family'] for x in records))}
    if a.export:
        a.export.write_bytes(raw(dict(config=cfg,results=report))+b'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='cmd',required=True)
    t=sub.add_parser('dev')
    options(t)
    for k in ('book','dev','cache'):t.add_argument(k,type=Path)
    t.add_argument('--limit',type=int,default=100000)
    t=sub.add_parser('measure')
    options(t)
    for k in ('book','out'):t.add_argument(k,type=Path)
    t.add_argument('--split',choices=('fit','dev','transfer'),default='transfer')
    t.add_argument('--fixed',type=Path)
    for k,v in dict(start=0,stop=100000,stride=1).items():t.add_argument('--'+k,type=int,default=v)
    t=sub.add_parser('report')
    for k in ('book','out'):t.add_argument(k,type=Path)
    t.add_argument('--partial',action='store_true')
    t.add_argument('--export',type=Path)
    a=parser.parse_args()
    torch.set_num_threads(1)
    {'dev':replay_dev,'measure':collect,'report':inspect}[a.cmd](a)

