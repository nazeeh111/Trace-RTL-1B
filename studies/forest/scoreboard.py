"""Join independent nominations to post-hoc implementation measurements.

Report first and best-of-k separately. Every algorithm must consume the
same pool and submit exactly as many circuits as the default. A solver
miss is reported, never imputed as zero cost. Fully measured pools are
used exclusively as a diagnostic upper bound.
"""
from nominate import (Path,sys,sha,raw,check,json,cpu,np,file_sha,code as ranking,Counter,
        freeze,argparse,open_source,read,solver,solution,task)
from landscape import materialize,tools
from expanded import code as original
from proposals import portable
from collections import defaultdict
import gzip


def code():return sha(Path(__file__).read_bytes()+ranking().encode())


def paired(x,y,blocks,r=6000):
    """Descriptive interval from resampling complete archive batches."""
    target=np.array(x,np.float64)
    pred=np.array(y,np.float64)
    unique=sorted(set(blocks))
    matrix=np.zeros((len(unique),2))
    for i,a,b in zip(blocks,target,pred,strict=True):matrix[unique.index(i)]+=[a,b]
    rng=np.random.default_rng(50261)
    m=matrix[rng.integers(len(unique),size=(r,len(unique)))].sum(1)
    check(np.all(m[:,0]>0),'empty cluster')
    rate=1.-m[:,1]/m[:,0]
    return dict(delta=float((target-pred).sum()),percent=100*(1.-float(pred.sum()/target.sum())),
               lower=int((pred+1.e-5<target).sum()),higher=int((pred>target+1.e-5).sum()),
               ties=int((np.abs(target-pred)<=1.e-5).sum()),
               cluster_percent=(100*np.quantile(rate,[.025,.975])).tolist())


def load(a):
    db,h=open_source(a.pool)
    price,e=open_source(a.prices)
    base,c=open_source(a.reference)
    key=sha(raw(h))
    cfg=h['settings']
    copies=e['copies']
    check(h['code']==solver() and e['code']==solver() and e['pool']==key and e['technology']==tools()
        and c['code']==original() and c['tools']==e['technology'] and c['source']==h['archive'] and
        c['metadata']['width']==cfg['width'] and c['metadata']['keys']==[0,1],'unmatched configuration')
    cond={}
    arms={}
    for file in a.files:
        ranking_db,info=open_source(file)
        check(info['code']==ranking() and info['pool']==key and info['copies']==copies and
              not set(info['methods']).intersection(arms),'incompatible selector')
        arms.update(info['methods'])
        cond[file.stem]=(ranking_db,info)
    check('default' in arms and a.compare in arms,'missing controls')
    stats=Counter()
    times=Counter()
    records=[]
    allkeys=set()
    for i in range(1024,a.stop,8):
        y=read(price,i)
        if not y and a.partial:continue
        r=read(db,i)
        prev=read(base,i)
        check(y is not None and prev['i']==r['i']==y['i']==i and y['source']==sha(raw(r['rows'])),
             'incomplete group '+str(i))
        ids,graphs=materialize(r,copies)
        check(ids==y['ids'] and sorted(graphs)==sorted(y['metrics']),'changed circuit')
        membership={}
        for name,(rd,_) in cond.items():
            q=read(rd,i)
            check(q and q['source']==y['source'],'different pool')
            for k,z in q['results'].items():
                times[k]+=z['seconds']
                check(len(z['order'])==len(r['rows']),'missing nominations')
                membership[k]=z['order']
        check(set(membership)==set(arms),'missing arm')
        stats.update(groups=1,search=r['stats']['search_s'],mapping=y['measure'],graphs=len(graphs),
            total=r['cpu'],expanded=r['stats']['expanded'],truncated=r['stats']['truncated'])
        for j,(row,trial,keys) in enumerate(zip(r['rows'],prev['rows'],ids,strict=True)):
            uid=sha(raw(row['profile'][:2]))
            check(uid not in allkeys and row['profile']==trial['profile'],'duplicate or different query')
            allkeys.add(uid)
            submitted={k:v[j] for k,v in membership.items()}
            idx=row['baseline']
            size=len(idx)
            check(idx==submitted['default'] and len(idx)==len(trial['kept']) and
                 all(len(v)==len(set(v))==size and all(0<=k<len(keys) for k in v)
                         for v in submitted.values()),'different budget')
            measures=[y['metrics'][k] if k else [0.,2.,None] for k in keys]
            check(all(v[0]>=0 and v[1]>=0 for v in measures),'local timing')
            for x,z in zip(idx,trial['kept'],strict=True):
                check(z['solution']==row['programs'][x] and z['graphs'][int(copies==4)]==keys[x],
                       'changed default')
                if keys[x]:check(prev['metrics'][keys[x]]==measures[x],'default remapping mismatch')
            stats.update(queries=1,solved=int(bool(idx)),circuits=len(keys),budget=size)
            entry=dict(batch=i,index=j,key=uid,options=len(keys),budget=size)
            if idx:
                best=min(range(len(keys)),key=lambda k:measures[k][0])
                def describe(k):
                    return dict(program=sha(raw(row['programs'][k])),rank=k,area=measures[k][0],
                                slack=measures[k][1],implementation=measures[k][2])
                entry.update(oracle=describe(best),actions={k:[describe(l) for l in v]
                                                         for k,v in submitted.items()})
            records.append(entry)
    return dict(engine=code(),anchor=a.compare,pool=h,measure=e,arms=arms,ranking=dict(times),stats=dict(stats),
                  records=records,reference=sha(raw(c)),partial=a.partial or a.stop<1216)


def analyze(data,ref):
    records=data['records']
    cases=[v for v in records if v['budget']]
    blocks=[v['batch'] for v in cases]
    results={}
    for budget in ('first','search'):
        metrics={}
        for k in data['arms']:
            offers=[v['actions'][k] for v in cases]
            choices=[v[0] if budget=='first' else min(v,key=lambda x:x['area']) for v in offers]
            metrics[k]=choices
        metrics['bound']=[v['oracle'] for v in cases]
        panel={}
        for k,chosen in metrics.items():
            p=np.array([v['area'] for v in chosen])
            baseline=np.array([v['area'] for v in metrics[ref]])
            summary=paired(baseline,p,blocks)
            summary.update(area=float(p.sum()),minimum_slack=min(v['slack'] for v in chosen),
                       optimal=sum(x['area']==b['area'] for x,b in zip(chosen,metrics['bound'],strict=True)),
                       different=sum(x['program']!=b['program'] for x,b in zip(chosen,metrics[ref],strict=True)))
            panel[k]=summary
        results[budget]=panel
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('pool','prices','reference'):p.add_argument(k,type=Path)
    p.add_argument('files',type=Path,nargs='+')
    p.add_argument('--partial',action='store_true')
    p.add_argument('--output',type=Path)
    p.add_argument('--compare',default='weighted')
    p.add_argument('--stop',type=int,default=1216)
    a=p.parse_args()
    freeze()
    check(1024<a.stop<=1216 and not a.stop%8,'range')
    t=cpu()
    data=load(a)
    print(data['stats'],flush=True)
    result=analyze(data,a.compare)
    for k in result['first']:
        print(k,round(data['ranking'].get(k,0.),4),*[(round(q['area'],3),round(q['percent'],4),
            q['lower'],q['higher'],np.round(q['cluster_percent'],3).tolist())
            for q in [result['first'][k],result['search'][k]]],flush=True)
    data.update(results=result,vs_default=analyze(data,'default'),analysis=cpu()-t)
    if a.output:a.output.write_bytes(gzip.compress(raw(data),mtime=0))
