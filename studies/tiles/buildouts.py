"""Paired layout feedback on training parents selected before sizing.

A single fixed graph sets the floorplan for all substitutions. Select
three programs without reading any implementation results. Include a
deliberately different continuation with greater local price whenever
one exists. A failed attempt stays in the ledger.
"""
from consequences import (Path,raw,sha,require,cpu,time,library,restore,configuration,
                load,db_open,Counter,resource,random,zlib,json,equivalence,argparse,
                generate,cfg,code as mapping)
from realize import (environment,result_db,measure,approved,code as placement)


def code():
    return sha(Path(__file__).read_bytes()+(mapping()+placement()).encode())


def assignments(actions,parent):
    pool={}
    for q in actions:pool.setdefault(q['graph'],q)
    start=actions[0]
    best=min(pool.values(),key=lambda q:(q['score'],q['price']))
    choices=list(dict.fromkeys([start['graph'],best['graph']]))
    rest=[q for q in pool.values() if q['graph'] not in choices]
    rng=random.Random('delayed.1.'+parent)
    while rest and len(choices)<3:
        larger=[q for q in rest if q['price']>start['price']]
        q=rng.choice(larger or rest)
        rest.remove(q)
        choices.append(q['graph'])
    return choices


def entry(d,row,i):
    t=d.execute('select item from attempts where parent=? and fold=? and idx=?',
                    (row['digest'],'train',i)).fetchone()
    require(t,'missing trial '+str(i))
    x=json.loads(zlib.decompress(t[0]))
    require(x['parent']==row['digest'],'wrong parent')
    return x


def params(d):
    return json.loads(d.execute('select config from header where idx=0').fetchone()[0])


def collect(a):
    b=load(a.book)
    lib=library()
    design=db_open(a.traces)
    labels=db_open(a.outcomes)
    v=params(design)
    settings=argparse.Namespace(**params(labels))
    require(v==cfg(b,argparse.Namespace(**v)) and vars(settings)==configuration(b,settings,v),'origin')
    target=result_db(a.output,dict(inputs=sha(raw(b)),engine=code(),env=environment(a.platform),
                          pool=vars(settings),sizing='native'))
    totals=Counter()
    for i,row in enumerate(b['parts']['train'][:a.end]):
        if i%a.lanes!=a.lane or i<a.start or row['width']>a.width:continue
        paths=entry(design,row,i)
        actions,pool=generate(row,paths,lib,settings)
        token=row['digest']
        selected=assignments(actions,token)
        stamp=sha(raw(actions))
        mapped=entry(labels,row,i)
        require(mapped['seal']==stamp and mapped['nodes']==equivalence(row,pool),'plan')
        source=pool[actions[0]['graph']]
        for k,h in enumerate(selected):
            key=(token,h,0)
            t=target.execute('select payload from vertices where parent=? and graph=? and trial=?',key).fetchone()
            if t:q=json.loads(zlib.decompress(t[0]))
            else:
                q=measure(source,pool[h],a.platform)
                q.update(seal=stamp,slot=k,index=i)
                with target:target.execute('insert into vertices values(?,?,?,?)',(*key,zlib.compress(raw(q),5)))
            require(q['graph']==h and q['source']==sha(source.binary()) and q['seal']==stamp
                         and q['slot']==k and q['index']==i,'placement identity')
            x=q.get('physical',{})
            print(i,row['width'],k,h[:10],approved(q),mapped['metrics'][h].get('area'),
                   q.get('result_impl',{}).get('area'),x.get('area'),x.get('slack'),
                   round(q['cpu'],3),q.get('codes',''),flush=True)
            totals.update(n=1,cpu=q['cpu'],verified=int(approved(q)))
    print('total',dict(totals),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','traces','outcomes','platform','output'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,end=80,lanes=1,lane=0,width=24).items():
        p.add_argument('--'+k,type=int,default=v)
    collect(p.parse_args())
