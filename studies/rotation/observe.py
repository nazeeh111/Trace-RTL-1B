"""Measure unchosen actions at the same shift-network boundary."""
from assign import (plan,config,load,raw,json,np,restore,require,sha,cpu,time,fetch,
             Path,Counter,random,db_open,resource,compile,prove,zlib,code as teacher)
from barrel import outcome,stamp,argparse


def code():return sha(Path(__file__).read_bytes()+(teacher()+stamp()).encode())


def choose(s,q):
    proxy=np.asarray(q['data']['forward'])[:,0]
    best=int(proxy.argmin())
    m=s.width
    half=1<<(s.k//2)
    words=list(dict.fromkeys([0,half-1,m-half,best]))
    rng=random.Random(q['parent']+'.alternative.1')
    rest=[x for x in range(m) if x not in words]
    if rest:
        test=max(rest,key=lambda j:proxy[j])
        words.append(test)
        rest.remove(test)
    rng.shuffle(rest)
    words.extend(rest[:6-len(words)])
    return words


def circuit(s,subset):
    a=plan(s.k,subset,range(s.ctrl))
    return compile(s,a)


def group(s,options):
    pool={}
    decisions={}
    for z in options:
        g=circuit(s,z)
        h=sha(g.binary())
        if h in pool:require(pool[h].binary()==g.binary(),'digest collision')
        pool[h]=g
        decisions[str(z)]=dict(graph=h,score=g.score(),care=prove(s,g))
    return pool,decisions


def setup(cfg):return dict(engine=code(),inputs=cfg,technology=stamp())


def header(d):return json.loads(d.execute('select config from header where idx=0').fetchone()[0])


def gather(a):
    b=load(a.book)
    src=db_open(a.prices)
    cfg=config(b)
    require(header(src)==cfg,'teacher')
    dst=db_open(a.out,setup(cfg))
    total=Counter()
    for i,r in enumerate(b['parts']['train'][:a.end]):
        if i<a.start or i%a.lanes!=a.lane:continue
        key=r['digest'],'train',i
        v=fetch(src,key)
        require(v and v['parent']==key[0] and sha(raw(v['data']))==v['seal'],'prices')
        entry=fetch(dst,key)
        if not entry:
            t=cpu()
            w=time.monotonic()
            s=restore(r)
            selected=choose(s,v)
            pool,plans=group(s,selected)
            seal=sha(raw(plans))
            compiled=cpu()-t
            prices=outcome(pool)
            entry=dict(parent=key[0],teacher=v['seal'],selected=selected,plans=plans,seal=seal,
                   compiled=compiled,prices=prices,cpu=cpu()-t,wall=time.monotonic()-w)
            with dst:dst.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(entry))))
        e=entry
        require(e['parent']==key[0] and e['seal']==sha(raw(e['plans'])) and
               e['teacher']==v['seal'],'movement')
        valid=[t for t in e['prices'].values() if t.get('slack',-1)>=0]
        ref=e['prices'][e['plans']['0']['graph']]
        if ref.get('slack',-1)>=0:
            best=min(t['area'] for t in valid)
            total.update(eligible=1,gain=100*(1.-best/ref['area']),win=int(best<ref['area']))
        total.update(n=1,candidates=len(e['plans']),maps=len(e['prices']),valid=len(valid),
                 failed=sum('area' not in x for x in e['prices'].values()),
                 compiled=e['compiled'],cpu=e['cpu'],wall=e['wall'])
        if total['n'] in (1,4,16) or total['n']%32==0:print(i,dict(total),flush=True)
    print('total',dict(total),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','prices','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,end=1024,lanes=1,lane=0).items():p.add_argument('--'+k,type=int,default=v)
    gather(p.parse_args())

