"""Map controlled interventions to train a policy over hidden encodings.

All cases come from the training fold. Keep the cheapest free and
stationary grammars, the proxy-best continuation in each style, plus
randomly selected off-policy interventions. Deduplicate by actual AIG
before SAT-equivalent mapping. Do not discard timing misses.
"""
from paths import (Relation,library,STYLES,raw,Path,cfg,require,db_open,resolve,load,restore,
                   options,sha,cpu,time,Counter,resource,random,zlib,json,
                   unpack,argparse,score,code as proposal)
from basis import equivalence,stamp
from feedback import measure,code as instrument


def code():return sha(Path(__file__).read_bytes()+(proposal()+instrument()).encode())


def configuration(b,a,ref):
    return dict(inputs=sha(raw(b)),version=code(),tree=a.tree,extra=a.extra,
                traces=ref,flow=stamp())


def attempts(record,extra):
    rng=random.Random('intervention.1.'+record['parent'])
    keys=[('free',0),('steady',0)]
    for k in STYLES:keys.append((k,record['traces'][k]['winner']))
    left=[(k,j) for k,j,t in options(record) if (k,j) not in keys]
    rng.shuffle(left)
    return list(dict.fromkeys(keys+left[:extra]))


def generate(row,record,lib,a):
    pool={}
    actions=[]
    vals=restore(row)
    by={k:Relation(vals,k) for k in STYLES}
    for k,j in attempts(record,a.extra):
        path=record['traces'][k]['trajectories'][j]
        b=resolve(by[k],lib,path)
        g=b.graph(row['width'],a.tree)
        sig=sha(g.binary())
        pool[sig]=g
        actions.append(dict(style=k,index=j,trajectory=sha(raw(path)),graph=sig,
                            price=path[4],score=score(path[3]),size=g.score()))
    return actions,pool


def trial(row,rec,lib,a):
    t=cpu()
    wall=time.monotonic()
    actions,pool=generate(row,rec,lib,a)
    seal=sha(raw(actions))
    prep=cpu()-t
    nodes=equivalence(row,pool)
    post=cpu()
    results=measure(pool)
    return dict(parent=row['digest'],actions=actions,metrics=results,seal=seal,nodes=nodes,
              cpu=cpu()-t,wall=time.monotonic()-wall,propose=prep,measurement=cpu()-post)


def collect(a):
    b=load(a.book)
    lib=library()
    src=db_open(a.traces)
    config=json.loads(src.execute('select config from header where idx=0').fetchone()[0])
    require(config==cfg(b,argparse.Namespace(**config)),'configuration')
    target=db_open(a.output,configuration(b,a,config))
    totals=Counter()
    for i,r in enumerate(b['parts']['train'][:a.end]):
        if i<a.start or i%a.lanes!=a.lane:continue
        tag=(r['digest'],'train',i)
        sql='select item from attempts where parent=? and fold=? and idx=?'
        match=src.execute(sql,tag).fetchone()
        require(match,'missing trajectory '+str(i))
        record=json.loads(zlib.decompress(match[0]))
        require(record['parent']==tag[0],'case')
        old=target.execute(sql,tag).fetchone()
        if old:q=json.loads(zlib.decompress(old[0]))
        else:
            require(not a.replay,'incomplete')
            q=trial(r,record,lib,a)
            with target:target.execute('insert into attempts values(?,?,?,?)',(*tag,zlib.compress(raw(q),4)))
        require(q['parent']==tag[0] and q['seal']==sha(raw(q['actions'])),'receipt')
        if a.replay:
            acts,pool=generate(r,record,lib,a)
            require(raw(acts)==raw(q['actions']) and q['nodes']==equivalence(r,pool),'replay failed')
        metrics=q['metrics']
        totals.update(n=1,graphs=len(metrics),cpu=q['cpu'],wall=q['wall'],measure=q['measurement'],
              pins=sum(len(v.get('charges',())) for v in metrics.values()),
              bad=sum('error' in v for v in metrics.values()),
              misses=sum(v.get('slack',0)<0 for v in metrics.values()))
        clean=[(t,metrics[t['graph']]) for t in q['actions'] if metrics[t['graph']].get('slack',-1)>=0]
        if len(clean)>1:
            start,m=clean[0]
            win,v=min(clean,key=lambda a:a[1]['area'])
            totals.update(strict=int(v['area']<m['area'] and win['price']>start['price']),
                          saving=100*(1.-v['area']/m['area']))
        if totals['n'] in (1,4,12) or totals['n']%40==0:print(i,dict(totals),flush=True)
    print('total',dict(totals),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','traces','output'):p.add_argument(k,type=Path)
    p.add_argument('--tree',choices=('linear','bk','sk','ks'),default='bk')
    p.add_argument('--replay',action='store_true')
    for k,v in dict(lanes=1,lane=0,start=0,end=2048,extra=2).items():p.add_argument('--'+k,type=int,default=v)
    collect(p.parse_args())
