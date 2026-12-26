"""Training targets using the larger, independently checked action space."""
from lessons import (Network,check,Schedule,contract,persist,partition,arrays,examples,
                     Path,itertools,collections,np,cpu,json,argparse,time,digest,HERE,resource)
from invent import extend, usage
import sqlite3


def lesson(net,seed,walks):
    a=Network(net)
    b,statistics=extend(a)
    s=Schedule(b)
    local,greedy=s.descend(s.seed)
    goal,record=s.teacher(seed,walks=walks)
    check(record['descend']==local and record['rebuild']==a.walk(a.seed)[0],'invalid seed')
    record.update(statistics)
    record.update({k:int(v) for k,v in usage(b,goal).items()})
    blob=arrays(seed=s.seed,greedy=greedy,goal=goal,offset=s.offset,ops=s.ops,out=s.out,
                gate=np.asarray([op.gate for group in b.choices for op in group],dtype='S16'))
    return blob,record


def run(a):
    t=cpu()
    begin=time.monotonic()
    config=contract(a)
    config.update(source='labels-two-cell',extension={p:digest(HERE/p) for p in ('invent.py','expand.py')})
    db=persist(a.output,config)
    with sqlite3.connect(a.roster.resolve().as_uri()+'?mode=ro',uri=True) as ref:
        registry={k:(r,h,g,f,json.loads(q)) for k,r,h,g,f,q in ref.execute(
            'select seed,root,structure,fold,kind,measures from derived where seed<?',(a.stop,))}
        check(max(registry)>=a.stop-4,'incomplete parent collection')
    totals=collections.defaultdict(collections.Counter)
    records=itertools.chain(*(examples(a.corpus,g,a.stop) for g in ['train','validation']))
    for i,(seed,root,sig,fold,kind,net) in enumerate(partition(records),1):
        meta=registry.pop(seed)
        check(meta[:4]==(root,sig,fold,kind),'wrong split')
        if fold=='duplicate':continue
        cached=db.execute('select root,measures from derived where seed=?',(seed,)).fetchone()
        if cached:
            check(root==cached[0],'changed root')
            row=json.loads(cached[1])
        else:
            tic=cpu()
            blob,row=lesson(net,a.seed+seed,a.walks)
            row['simple']=meta[4]['teacher']
            db.execute('insert into derived values(?,?,?,?,?,?,?,?)',
                       (seed,root,sig,fold,kind,json.dumps(row),cpu()-tic,blob))
            db.commit()
        totals[fold].update(row)
        totals[fold].update(cases=1)
        if i<=3 or i%40==0:
            d=totals[fold]
            print(i,fold,d['simple'],d['teacher'],d['invented'],d['reused'],round(cpu()-t,2),flush=True)
    check(not registry,'missing roots')
    db.close()
    print(json.dumps(dict(cpu=cpu()-t,wall=time.monotonic()-begin,totals=totals,
                     gpu_seconds=0,peak_kib=resource.getrusage(0).ru_maxrss),sort_keys=True))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('corpus','roster','output'):p.add_argument(k,type=Path)
    p.add_argument('--stop',type=int,default=1200)
    p.add_argument('--seed',type=int,default=16384)
    p.add_argument('--walks',type=int,default=64)
    run(p.parse_args())
