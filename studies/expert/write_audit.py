"""Recompute development program validity, quality proxies and paired contrasts.

Use an AIG evaluator independently of the gate interpreter, then verify
the signed binary technology assignment and nominal cell charge. No
number in this report is a full design implementation result.
"""
from write_eval import (code as generate_code,batches,read,identity,check,sha,Path,
                        file_sha,Counter,defaultdict,json,np,gzip,argparse)
from specification import Solution,Graph
from phase import replay,map_all


def verify(p,a):
    n=len(p.inputs)
    check(a==a.prune(n),'dead logic')
    g=Graph(n)
    g.out=list(a.emit(g,list(range(2,2*n+1,2))))
    x=[0,*p.inputs]
    def lit(j):return x[j>>1]^(p.mask if j&1 else 0)
    for i,j in g.gates[n+1:]:x.append(lit(i)&lit(j))
    u,v=map(lit,g.out)
    pairs=((~u&~v)&p.mask,u&~v,~u&v,u&v)
    check(all(not(a&~b) for a,b in zip(pairs,p.allowed,strict=True)),'invalid output tuple')
    check((u,v)==a.run(p),'interpreter mismatch')


def load(folder):
    info=json.loads((folder/'report.json').read_text())
    cfg=info['config']
    check(cfg['checksum']==generate_code(),'generation code changed')
    result={}
    for arm in cfg['arms']:
        for schedule in cfg['steps']:
            for r in range(cfg['repeats']):
                name=f'{schedule}-{arm}-{r}.json.gz'
                file=folder/name
                meta=info['results'][name]
                check(file_sha(file)==meta['sha'],'trace digest')
                row=json.loads(gzip.decompress(file.read_bytes()))
                check(row['request']==dict(config=cfg,arm=arm,budget=schedule,repeat=r)
                     and all(meta[k]==row[k] for k in ('cpu','wall','metrics')),'run mismatch')
                result[(schedule,r,arm)]=row
    check(len(result)==len(info['results']),'additional runs')
    return cfg,result


def audit(source,folder,ref):
    cfg,records=load(folder)
    tasks={}
    import hashlib
    m=hashlib.sha256()
    for key,seed,kind,body in batches(source,1190,'dev',cfg['n']):
        p,inc=read(body)
        check(key==identity(p) and key not in tasks,'source integrity')
        tasks[key]=(seed,p,inc)
        m.update(repr((key,seed,body)).encode())
    check(m.hexdigest()==cfg['data'] and len(tasks)==cfg['n'],'source order')
    cache={}
    def cost(p,a):
        if a not in cache.setdefault(len(p.inputs),{}):
            verify(p,a)
            u=map_all([(len(p.inputs),a)])[0]
            cache[len(p.inputs)][a]=replay(p,a,u)
        else:verify(p,a)
        return cache[len(p.inputs)][a]
    prices={key:cost(p,a) for key,(s,p,a) in tasks.items()}
    parents=sorted({seed for seed,p,a in tasks.values()})
    ids={p:i for i,p in enumerate(parents)}
    values={}
    stats={}
    for (step,r,arm),row in records.items():
        plan=cfg['steps'][step]
        check(row['records'].keys()==tasks.keys(),'wrong roots')
        by_parent=np.zeros((len(parents),4),np.float64)
        sums=Counter()
        for key,(seed,trans,calls,cut,late,ns,raw) in row['records'].items():
            group,p,a=tasks[key]
            check(seed==group and 0<=trans<=plan['cap'] and calls>=0 and ns>=0 and
                  cut in (0,1) and late in (0,1) and cut>=late,'observation')
            sums.update(trials=1,transitions=trans,calls=calls,cut=cut,timeout=late,nanoseconds=ns)
            before=prices[key]
            after=before
            if raw is not None:
                check(not cut and (not plan['micros'] or ns<plan['micros']*1000),'late credit')
                candidate=Solution(tuple(map(tuple,raw[0])),tuple(raw[1]))
                check(len(candidate.gates)<=7,'overlong')
                after=cost(p,candidate)
                sums.update(accepted=1,cheaper=int(before>after),costlier=int(before<after),
                    gates=len(candidate.gates),shorter=int(len(a.gates)>len(candidate.gates)),
                    longer=int(len(a.gates)<len(candidate.gates)))
            sums.update(source_units=before,returned_units=after,saved_units=max(0,before-after))
            by_parent[ids[group]]+=[int(raw is not None),max(0,before-after),before,1]
        metrics=Counter(row['metrics'])
        for k in ('trials','transitions','calls','cut','timeout','nanoseconds','accepted','gates','shorter','longer'):
            check(sums[k]==metrics[k],('counter disagreement',k))
        label=f'{step}-{r}-{arm}'
        values[(step,r,arm)]=by_parent
        stats[label]=dict(sums,seconds=sums['nanoseconds']/1e9,
             saved_fraction=sums['saved_units']/sums['source_units'])
    if ref:
        check(ref in cfg['arms'],'unknown comparator')
        # Resample parents jointly across arms. Count all failures as
        # zero savings. Repeated runs never add independent parents.
        weights=np.random.default_rng(829).multinomial(len(parents),[1/len(parents)]*len(parents),10000)
        for (step,r,arm),a in values.items():
            b=values[step,r,ref]
            z=weights@(a-b)[:,:2]
            scale=weights@a[:,[3,2]]
            stats[f'{step}-{r}-{arm}']['delta95']=np.percentile(z/scale,[2.5,97.5],axis=0).tolist()
    return dict(checksum=sha(Path(__file__).read_bytes()),rows=stats,config=cfg,groups=len(parents),
                reference=ref,bootstrap=10000,seed=829)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','folder','out'):p.add_argument(k,type=Path)
    p.add_argument('--reference',default='witness')
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    report=audit(a.source,a.folder,a.reference)
    for k,v in sorted(report['rows'].items()):
        print(k,v['accepted'],v['cheaper'],v['costlier'],v['saved_units'],round(v['seconds'],4))
    if a.check:check(json.loads(a.out.read_text())==report,'receipt mismatch')
    else:a.out.write_text(json.dumps(report,sort_keys=True,allow_nan=False,indent=2)+'\n')
