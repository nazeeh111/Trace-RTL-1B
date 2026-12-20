"""Prepare features once per distinct implementation in the training rollout."""
from ripple import features,fingerprint,DIMENSION,np,torch
from measured import build,sha,LIB_HASH,FLOW,STA,version
from rollout import digest
from pathlib import Path
from collections import Counter
import sqlite3,time,zlib,resource,json,argparse

def inventory(folder):
    meta=None;plans={};seeds={}
    for path in sorted(folder.glob('plans-*.json')):
        rows=json.loads(path.read_text())
        if meta is None:meta=rows['meta']
        if meta!=rows['meta']:raise ValueError('incompatible rollout parts')
        for key,r in rows['output'].items():
            if key in plans or r['kind'] in ('blend','mix'):raise ValueError('training manifest')
            seeds[key]=r['seed']
            plans[key]={'p'+str(i):v for i,v in enumerate(r['plans'])}
    if (not meta or digest(list(plans))!=meta['fit'] or meta['library']!=LIB_HASH or
            meta['flow']!=sha((FLOW+STA).encode()) or meta['corpus']!=version()):
        raise ValueError('rollout not complete')
    return meta,{k:r for k,r in plans.items() if r},seeds

def encode(h):
    x,e,c,a=features(h)
    return zlib.compress(np.column_stack([x,e,c,a]).astype('<f4').tobytes(),1)
def decode(raw):
    z=np.frombuffer(zlib.decompress(raw),'<f4').reshape(-1,DIMENSION+4)
    return z[:,:-4],z[:,-4:-2].astype(np.int64),z[:,-2],z[:,-1]

def collect(args):
    torch.set_num_threads(1)
    t=time.process_time();wall=time.monotonic()
    meta,rows,seeds=inventory(args.rollout)
    with sqlite3.connect(f'file:{args.source}?mode=ro',uri=True) as ref:
        allowed=dict(ref.execute("select id,seed from examples where fold='fit'"))
        if any(allowed.get(k)!=v for k,v in seeds.items()):raise ValueError('outside fitting subset')
    cases,pools=build(args,rows)
    if set(cases)!=set(rows):raise ValueError('incomplete')
    print('recovered',len(cases),len(pools),round(time.process_time()-t,3),flush=True)
    key=digest([meta,rows])
    header=(key,fingerprint(),sha(Path(__file__).read_bytes()))
    db=sqlite3.connect(args.out,timeout=60)
    db.executescript("""
        pragma journal_mode=WAL;
        create table if not exists meta(rollout text,features text,code text);
        create table if not exists cases(id text primary key,seed int,choices text);
        create table if not exists graphs(id text primary key,inputs int,gates int,body blob);
        create table if not exists timing(n int,cpu real,wall real);
    """)
    old=db.execute('select * from meta').fetchone()
    if old and old!=header:raise ValueError('inconsistent cache')
    if not old:
        with db:
            db.execute('insert into meta values(?,?,?)',header)
            db.executemany('insert into cases values(?,?,?)',
               [(k,seeds[k],json.dumps(v,sort_keys=True)) for k,v in sorted(cases.items())])
            db.execute('insert into timing values(0,?,?)',(time.process_time()-t,time.monotonic()-wall))
    keys=sorted(set(pools)-{r[0] for r in db.execute('select id from graphs')})
    for i in range(0,len(keys),256):
        t0=time.process_time();w0=time.monotonic();part=[]
        for k in keys[i:i+256]:
            h=pools[k]
            # A cut with only an inverted leaf as output may have no AND
            # vertices. Keep it in the accounting and skip its fit group.
            payload=encode(h) if h.score()[0] else None
            part.append((k,h.n,h.score()[0],payload))
        with db:
            db.executemany('insert into graphs values(?,?,?,?)',part)
            db.execute('insert into timing values(?,?,?)',(len(part),time.process_time()-t0,time.monotonic()-w0))
        if i%2048==0 or i+len(part)==len(keys):
            print('cached',i+len(part),round(time.process_time()-t,3),
                    round(time.monotonic()-wall,3),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    db.close()

def load(path,folder):
    meta,rows,seeds=inventory(folder)
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        header=db.execute('select * from meta').fetchone()
        if header!=(digest([meta,rows]),fingerprint(),sha(Path(__file__).read_bytes())):raise ValueError('cache')
        choices={k:json.loads(s) for k,s in db.execute('select id,choices from cases order by id')}
        graphs={k:decode(raw) if raw else None for k,raw in db.execute('select id,body from graphs order by id')}
    # Bind the local target to the exact graph list measured in the batch.
    pairs={}
    report=json.loads((folder/'report.json').read_text())
    if report['meta']!=meta or set(choices)!=set(rows):raise ValueError('stale rollout')
    entries=json.loads((folder/'training.json').read_text())
    if digest(entries)!=report['labels']:raise ValueError('stale measurements')
    all_keys=sorted(graphs)
    batch=meta['settings']['batch']
    for i in range(0,len(graphs),batch):
        result=json.loads((folder/('map-%06d.json'%i)).read_text())
        if result['graphs']!=all_keys[i:i+batch] or result['id']!=header[0]:raise ValueError('different graphs')
        pairs.update(zip(result['graphs'],result['pairs'],strict=True))
    groups=[];summary=Counter();included=set()
    for k,r in choices.items():
        order=list(dict.fromkeys([r['source']]+[r[q] for q in rows[k]]))
        if k not in entries or 'free' in order or any(graphs[z] is None for z in order):
            summary['no_label']+=1;continue
        costs={z:pairs[z][0] for z in order if pairs[z][0]>0 and pairs[z][1] is not None and pairs[z][1]>=0}
        if len(costs)<2 or order[0] not in costs:
            summary['no_pair']+=1;continue
        if entries[k]['source']!=pairs[order[0]]:raise ValueError('changed observation')
        for tag,choice in rows[k].items():
            if r[tag] in costs and [choice,pairs[r[tag]]] not in entries[k]['items']:raise ValueError('changed measurement')
        values=list(costs.values())
        summary.update(tasks=1,items=len(costs),unequal=int(min(values)<max(values)),
                       better=int(min(values)<values[0]))
        groups.append((k,tuple(costs.items())))
        included.update(costs)
    summary['unique']=len(included)
    return groups,{k:graphs[k] for k in sorted(included)},summary,digest([header,report['labels'],groups])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','ledger','rollout','out'):p.add_argument(k,type=Path)
    collect(p.parse_args())
