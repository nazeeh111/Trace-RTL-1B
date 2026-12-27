"""Measure matched paths without exposing results to proposal generation.

For every attempted pair retain the four vertices (neither, each,
both), even when a single intervention is unpromising. No circuit
from a processor panel enters a training table. Program identities
and measurement records are bound to the same parent and chart.
"""
from future import (decisions,force,inflate,require,ints,np,Path,Counter,pack,unpack,load,
                    spec,verify,connect,sha,raw,code as prior)
from fabric import config,restore
from partition import ROOT,sys
sys.path.append(str(ROOT/'order'))
from map_cost import measured,cpu,stamp
from itertools import islice
import sqlite3,resource,time,json,argparse,subprocess,zlib,math


def code():
    return sha(Path(__file__).read_bytes()+prior().encode()+stamp().encode())


def cohort(book,part,limit):
    return enumerate(book['parts'][part][:limit])


def db_open(path,settings=None):
    if settings is None:return sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=120)
    d=sqlite3.connect(path,timeout=120)
    d.executescript('''
        pragma journal_mode=wal;
        create table if not exists header (idx int primary key, config blob not null);
        create table if not exists attempts (parent text primary key,fold text,idx int,item blob,
                        unique(fold,idx));
    ''')
    with d:d.execute('insert or ignore into header values(0,?)',(raw(settings),))
    validate(d,settings)
    return d


def validate(d,settings):
    require(d.execute('select config from header where idx=0').fetchone()==(raw(settings),),'measurement setup')


def targets(data,first,second):
    f=inflate(data)
    start=data['last0']
    pairs,result=decisions(f,start,first,second)
    programs={tag:data[key] for tag,key in dict(anchor='dp',depth='shortest',shared='discounted',
              local='last0',balanced='last1',shallow='last2').items()}
    # Select one pair with an initially more expensive move, and one
    # pair drawn from alternatives with a non-increasing first move.
    chosen={}
    for name in ('rise','flat'):
        j=result['selected'].get(name)
        if j is None:continue
        test=pairs[j]
        a,b=force(start,test)
        other=start.copy()
        other[test[2]]=test[3]
        programs.update({name+'1':a,name+'2':other,name+'12':b})
        chosen[name]=test.tolist()
    return programs,dict(totals=result,selected=chosen)


def propose(c,data,first,second):
    f=inflate(data)
    plans,details=targets(data,first,second)
    records={}
    graphs={}
    for key,indices in plans.items():
        g,info=c.realize(f.plan(indices))
        graphs[info['digest']]=g
        differences=np.flatnonzero(indices!=data['dp'])
        info['edits']=[[int(i),int(indices[i])] for i in differences]
        records[key]=info
    graphs[sha(c.g.binary())]=c.g
    return records,graphs,details


def outcome(pool,cache=None):
    cache=dict(cache or {})
    todo=iter(h for h in pool if h not in cache)
    # If an endpoint fails, isolate it before crediting any result.
    def attempt(ids):
        try:
            response=measured([pool[h] for h in ids])
            for h,(area,slack,digest) in zip(ids,response,strict=True):
                require(area>0 and -100.<slack<=2. and len(digest)==64,'invalid implementation')
                cache[h]=dict(area=area,slack=slack,net=digest)
        except (ValueError,ArithmeticError,subprocess.TimeoutExpired) as exc:
            if len(ids)>1:
                mid=len(ids)//2
                attempt(ids[:mid])
                attempt(ids[mid:])
            else:cache[ids[0]]=dict(error=type(exc).__name__)
    while group:=list(islice(todo,12)):attempt(group)
    return {h:cache[h] for h in pool}


def one(row,rec,blob,a):
    tick=cpu()
    origin=time.monotonic()
    if not blob:return dict(parent=row['digest'],reason=rec['reason'])
    data=unpack(blob)
    c=config(row)
    require(rec['chart']==c.signature(),'chart mismatch')
    arms,pool,details=propose(c,data,a.first,a.second)
    dt=cpu()-tick
    values=outcome(pool)
    return dict(parent=row['digest'],arms=arms,measurements=values,chart=rec['chart'],program=details,
                anchor=row['hash'],prepare_cpu=dt,cpu=cpu()-tick,wall=time.monotonic()-origin)


def edits(data,record):
    x=data['dp'].copy()
    for i,v in record['edits']:x[i]=v
    return x


def replay(c,data,item):
    f=inflate(data)
    require(item['chart']==c.signature() and item['anchor']==sha(c.g.binary()),'changed case')
    seen={item['anchor']}
    result={}
    for key,r in item['arms'].items():
        g,out=c.realize(f.plan(edits(data,r)))
        require(out=={k:v for k,v in r.items() if k!='edits'},'circuit replay')
        result[key]=g
        seen.add(out['digest'])
    require(seen==set(item['measurements']),'measurement assignment')
    return result


def assess(x,stats):
    stats.update(cases=1)
    if 'reason' in x:
        stats['missing']+=1
        return
    stats.update(n=1,graphs=len(x['measurements']),cpu=x['cpu'],wall=x['wall'])
    observations={k:x['measurements'][v['digest']] for k,v in x['arms'].items()}
    observations['source']=x['measurements'][x['anchor']]
    stats.update(errors=sum('error' in q for q in x['measurements'].values()))
    def area(name):
        rec=observations.get(name,{})
        return rec['area'] if rec.get('slack',-1)>=0. else None
    local=area('local')
    source=area('source')
    if source and local:
        stats.update(valid=1,saving=max(0.,1.-local/source),loss=int(local>source))
    if not local:return
    for label in ('rise','flat'):
        one,other,both=[area(label+k) for k in ('1','2','12')]
        if not (one and other and both):continue
        def add(**kwargs):stats.update({label+'_'+k:v for k,v in kwargs.items()})
        add(valid=1,first_up=int(one>local),win=int(both<local),gain=max(0.,1.-both/local),
            valley=int(one>local and both<local),parallel=int(one>=local and other>=local and both<local),
            strict=int(one>local and other>local and both<local))


def specification(book,a):
    return dict(version=code(),manifest=sha(raw(book)),first=a.first,second=a.second,technology=stamp())


def run(a):
    book=load(a.book)
    chart=connect(a.data)
    verify(chart,spec(book))
    d=db_open(a.out,specification(book,a))
    stats=Counter()
    for part in a.parts:
        for j,row in cohort(book,part,a.limit):
            if j%a.lanes!=a.lane:continue
            old=d.execute('select item from attempts where parent=?',(row['digest'],)).fetchone()
            inp=chart.execute('select report,arrays from sample where parent=?',(row['digest'],)).fetchone()
            require(inp is not None,'finish chart generation')
            if old:
                item=json.loads(zlib.decompress(old[0]))
            else:
                require(not a.audit,'missing trial')
                item=one(row,json.loads(inp[0]),inp[1],a)
                with d:d.execute('insert into attempts values(?,?,?,?)',(row['digest'],part,j,zlib.compress(raw(item))))
            require(item['parent']==row['digest'],'parent mismatch')
            if a.audit and 'reason' not in item:replay(config(row),unpack(inp[1]),item)
            assess(item,stats)
            if stats['cases']<=2 or stats['cases']%25==0:print(part,j,dict(stats),flush=True)
    print('result',dict(stats),'rss',resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','data','out'):p.add_argument(k,type=Path)
    for k,n in dict(first=32,second=512,lane=0,lanes=1,limit=1511).items():p.add_argument('--'+k,type=int,default=n)
    p.add_argument('--parts',nargs='+',choices=['train','selection'],default=['train','selection'])
    p.add_argument('--audit',action='store_true')
    a=p.parse_args()
    require(a.limit>=1 and 0<=a.lane<a.lanes,'lane')
    run(a)

