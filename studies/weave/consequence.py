"""Measure entire prefixes, including intermediate regressions, with ABC.

The replay database contains the random seed implied by the parent
digest. Complete a partially generated program at every visited step
on one selected path with identical synthesis settings. The selection
depends on proxy scores and the seed, never on the results of mapping.
"""
from rollout import (Task,Relation,GATES,library,require,STYLES,load,restore,
              low,costs,np,sha,raw,Path,random,cpu,time,json,db_open,stamp,zlib,
              resource,Counter,argparse,SIMPLE,equivalence,static,config,options,
              read_path,material,decode,code as teacher)
from feedback import measure,code as instrument


def code():return sha(Path(__file__).read_bytes()+(teacher()+instrument()).encode())


def candidate(q,name):
    if name=='terminal':return min(q['paths'],key=lambda t:t['cost'])
    if name=='cost':return min(q['paths'],key=lambda t:t['score'][0])
    if name=='fast':return min(q['paths'],key=lambda t:t['score'][0]+2.5*t['score'][1])
    if name=='step':return min((v for v in q['paths'] if len(v['gates'])<=1),key=lambda t:t['score'][0])
    if name=='delayed':
        paths={tuple(x['gates']):x for x in q['paths']}
        root=paths[()]['score'][0]
        choices=[v for k,v in paths.items() if len(k)>=2 and
                          any(paths[k[:j]]['score'][0]>root for j in range(1,len(k)))]
        return min(choices or q['paths'],key=lambda t:t['score'][0])
    raise ValueError('candidate')


def choose(q):
    rng=random.Random('step.1.'+q['parent'])
    pick=rng.choice(('cost','cost','cost','fast','delayed','delayed','terminal','off-policy'))
    if pick=='off-policy':chosen=rng.choice(q['paths'][1:])
    else:chosen=candidate(q,pick)
    path=tuple(chosen['gates'])
    paths=[path[:i] for i in range(len(path)+1)]
    for criterion in ('cost','terminal','step'):
        seq=tuple(candidate(q,criterion)['gates'])
        if seq not in paths:paths.append(seq)
    extra=[tuple(v['gates']) for v in q['paths'] if tuple(v['gates']) not in paths]
    k=max(0,5-len(paths))
    paths+=rng.sample(extra,min(k,len(extra)))
    return pick,path,paths


def proposal(row,rec,lib,tree):
    require(row['digest']==rec['parent'] and options(row)==rec['style'],'role')
    task=Task(Relation(restore(row),rec['style']),lib)
    pick,line,paths=choose(rec)
    acts={}
    pool={}
    def add(name,q,seq,estimate):
        g=q.graph(row['width'],tree)
        h=sha(g.binary())
        pool[h]=g
        acts[name]=dict(path=seq,graph=h,score=g.score(),estimate=estimate)
    v,b=static(task.rel,lib)
    require(v==rec['classic'],'reference')
    add('classic',b,None,v)
    found={tuple(v['gates']):v for v in rec['paths']}
    for i,x in enumerate(paths):
        path=found[x]
        b=read_path(task,path)
        add(str(i),b,x,path['cost'])
    p=dict(actions=acts,traced=line,method=pick,style=rec['style'])
    return p,pool


def trial(r,src,lib,tree):
    t=cpu()
    start=time.monotonic()
    q,pool=proposal(r,src,lib,tree)
    prep=cpu()-t
    nodes=equivalence(r,pool)
    checking=cpu()-t-prep
    metrics=measure(pool)
    return dict(parent=r['digest'],seal=sha(raw(q)),data=q,source=sha(raw(src)),metrics=metrics,
                cpu=cpu()-t,wall=time.monotonic()-start,proposal=prep,proof=checking,nodes=nodes)


def fetch(d,tag):
    match=d.execute('select item from attempts where parent=? and fold=? and idx=?',tag).fetchone()
    if match:return json.loads(zlib.decompress(match[0]))


def source(book,db):
    s=db_open(db)
    config_=json.loads(s.execute('select config from header where idx=0').fetchone()[0])
    require(config_==config(book,argparse.Namespace(**config_)),'wrong trajectory settings')
    return config_,s


def protocol(conf,tree):
    return dict(source=conf,tree=tree,tool=stamp(),kernel=code())


def analysis(v):
    results=v['metrics']
    info=v['data']
    acts=info['actions']
    b=Counter(n=1,graphs=len(results),cpu=v['cpu'],wall=v['wall'],proof=v['proof'],
                build=v['proposal'],failed=sum('area' not in q for q in results.values()),
                misses=sum(q.get('slack',0)<0 for q in results.values()))
    clean={k:results[t['graph']]['area'] for k,t in acts.items()
                     if results[t['graph']].get('slack',-1)>=0}
    if 'classic' in clean and '0' in clean:
        start=clean['classic']
        trial=min(q for t,q in clean.items() if t!='classic')
        b.update(matches=1,gain=100*(1.-trial/start),wins=int(trial<start),loss=int(trial>start))
    path=[str(j) for j in range(len(info['traced'])+1)]
    if len(path)>=3 and all(k in clean for k in path):
        values=[clean[k] for k in path]
        best=min(values[1:-1])
        worst=max(values[1:-1])
        strict=values[-1]<min(best,values[0])
        b.update(lines=1,improves=int(strict),barriers=int(strict and worst>values[0]),
                 beyond=int(strict and worst>values[0] and clean.get('classic',0)>values[-1]))
    return b


def collect(a):
    b=load(a.book)
    conf,s=source(b,a.traces)
    d=db_open(a.out,protocol(conf,a.tree))
    lib=library()
    count=Counter()
    for i,r in enumerate(b['parts']['train'][:a.end]):
        if i<a.start or i%a.lanes!=a.lane:continue
        key=r['digest'],'train',i
        info=fetch(s,key)
        require(info and info['seal']==sha(raw(info['data'])),'missing training paths '+str(i))
        v=fetch(d,key)
        if not v:
            require(not a.replay,'incomplete campaign')
            v=trial(r,info['data'],lib,a.tree)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
        require(v['seal']==sha(raw(v['data'])) and v['source']==info['seal'] and
                v['parent']==r['digest'],'bad evidence')
        if a.replay:
            p,pool=proposal(r,info['data'],lib,a.tree)
            require(raw(p)==raw(v['data']) and v['nodes']==equivalence(r,pool),'replay')
        count.update(analysis(v))
        if count['n'] in (1,4,12) or count['n']%40==0:print(i,dict(count),flush=True)
    print('total',dict(count),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for v in ('book','traces','out'):p.add_argument(v,type=Path)
    p.add_argument('--tree',choices=('bk','linear','ks','sk'),default='bk')
    for k,v in dict(start=0,end=3072,lane=0,lanes=1).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--replay',action='store_true')
    collect(p.parse_args())

