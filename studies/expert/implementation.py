"""Observed cost labels for complete combinational windows.

Use the training parents for fitting. Restore original observable cones
before proposing changes. Exclude training windows sharing a signature
with a development window, then remove later duplicates. Each candidate
is subject to exact joint replay, all-output observation replay, its own
isolated ABC mapping, CEC and static timing. No mixed split is opened.
"""
from remap import (circuit_costs,code as map_code,check,sha,cpu,LIB_HASH,Path,
                   time,json,np,os,resource)
from measured import recover,extract,Graph
from author import Runtime,restore
from portfolio import generate,code as program_code
from rollout import prices,torch
from corpus import read,identity
from switch_data import batches
from package import sha as file_sha
from collections import defaultdict,Counter
from racer_run import code as runtime_code
import argparse
import hashlib
import sqlite3
import zlib


def code():
    return sha(Path(__file__).read_bytes()+(program_code()+map_code()+runtime_code()).encode())


def signature(n,sig):
    # Fingerprint output multisets after ignoring order and output
    # polarity. Not a full test of permutations of primary inputs.
    mask=(1<<(1<<n))-1
    return sha(repr((n,sorted(min(v,v^mask) for v in sig))).encode())


def groups(a):
    registry={}
    for split in ('dev','fit'):
        items=defaultdict(list)
        count=3072 if split=='dev' else 0
        for key,seed,kind,body in batches(a.source,1190,split,count):
            check(registry.setdefault(seed,split)==split and kind not in ('mix','blend'),'split')
            if split=='dev' or len(items[seed])<a.per_parent:items[seed].append(key)
        parents=sorted(items)
        for idx in range(0,len(parents),a.stripe):
            batch=parents[idx:idx+a.stripe]
            keys={tag:parent for parent in batch for tag in items[parent]}
            check(len(keys)==sum(len(items[parent]) for parent in batch) and
                  set(keys.values())==set(batch),'ambiguous or missing parent')
            yield split,idx,keys


def pack(a,keys,known,net):
    entries={}
    aliases=Counter()
    for key,g,view,q,origin in recover(a.source,a.ledger,keys):
        p=q.problem
        check(identity(p)==key,'wrong window')
        ref,sig=extract(g,view,q)
        mark=signature(len(p.inputs),sig)
        if mark in known:
            aliases['overlap']+=1
            continue
        if not ref.out:
            aliases['trivial']+=1
            continue
        known.add(mark)
        entries[key]=(g,view,q,origin,ref,sig,mark)
    check(len(entries)+sum(aliases.values())==len(keys),'incomplete reconstruction')
    req=[(q.problem,7) for g,view,q,*_ in entries.values()]
    with torch.inference_mode():
        pool=generate(req,net,cap=a.cap,extra=1,quota=a.quota)
    tasks=[(q.problem,[org,*offers]) for (_,_,q,org,*_),(offers,stats) in zip(entries.values(),pool,strict=True)]
    charges=prices(tasks)
    catalog={}
    graphs={}
    logs=Counter(aliases)
    for key,(_,plans),cost in zip(entries,tasks,charges,strict=True):
        g,view,q,origin,ref,sig,mark=entries[key]
        saved=[]
        for j,(p,u) in enumerate(zip(plans,cost,strict=True)):
            h,observed=extract(g,view,q,p if j else None)
            check(sig==observed and h.out,'observable changed or lost ports')
            token=sha(h.binary())
            graphs.setdefault(token,h)
            saved.append([token,len(p.gates),u,p.gates,p.roots])
        logs['choices']+=len(saved)-1
        logs['change']+=int(len({s[0] for s in saved})>1)
        catalog[key]=[keys[key],mark,saved]
    return catalog,graphs,logs


def graph(raw):
    header=raw.split(b'\n',1)[0].split()
    check(len(header)==6 and header[0]==b'aig','format')
    g=Graph.load(raw,int(header[2]),int(header[4]))
    check(g.binary()==raw,'AIG round trip')
    return g


def query(database):
    db=sqlite3.connect(f'file:{database}?mode=ro',uri=True)
    meta=json.loads(db.execute('select data from meta').fetchone()[0])
    check(meta['code']==code() and meta['library']==LIB_HASH,'ledger version')
    return db,meta


def records(db,fold,upto=0):
    check(fold in ('dev','fit'),'split')
    n=0
    for start,h,b in db.execute('select i,digest,data from blocks where fold=? order by i',(fold,)):
        if upto and start>=upto:break
        check(sha(b)==h,'corrupt records')
        for key,v in json.loads(zlib.decompress(b)).items():
            n+=1
            yield key,v
    check(n>0,'no records')


def materialize(db,ids):
    for k in sorted(ids):
        raw=db.execute('select bits from graphs where id=?',(k,)).fetchone()[0]
        check(sha(raw)==k,'graph hash')
        yield k,graph(raw)


def run(a):
    torch.set_num_threads(1)
    check(1<=a.per_parent<=128 and 1<=a.stripe<=64 and 1<=a.batch<=128 and
        sha(Path(os.environ['LIB']).read_bytes())==LIB_HASH,'inputs')
    cfg=dict(code=code(),library=LIB_HASH,model=file_sha(a.model),per_parent=a.per_parent,stripe=a.stripe,
             cap=a.cap,quota=a.quota,batch=a.batch)
    db=sqlite3.connect(a.database,timeout=90)
    db.executescript('''
        pragma journal_mode=WAL;
        create table if not exists meta(data text);
        create table if not exists graphs(id text primary key,bits blob);
        create table if not exists blocks(fold text,i int,src text,digest text,data blob,metrics text,
                                  cpu real,wall real,primary key(fold,i));
        create table if not exists completion(fold text primary key,tag text);
    ''')
    with db:
        if not db.execute('select 1 from meta').fetchone():
            db.execute('insert into meta values(?)',(json.dumps(cfg,sort_keys=True),))
    check(json.loads(db.execute('select data from meta').fetchone()[0])==cfg,'different study')
    net=Runtime(restore(a.model)[0])
    known=set()
    sums=defaultdict(Counter)
    digests=defaultdict(hashlib.sha256)
    done=0
    for split,index,keys in groups(a):
        src=sha(repr((split,index,keys)).encode())
        old=db.execute('select src,digest,data,metrics from blocks where fold=? and i=?',(split,index)).fetchone()
        if old:
            check(src==old[0] and sha(old[2])==old[1],'checkpoint changed')
            digest=old[1]
            catalog=json.loads(zlib.decompress(old[2]))
            for seed,mark,offers in catalog.values():
                check(mark not in known,'duplicate')
                known.add(mark)
            counts=json.loads(old[3])
        else:
            if a.until and done>=a.until:return
            t=cpu()
            w=time.monotonic()
            catalog,graphs,counts=pack(a,keys,known,net)
            counts.update(requests=len(keys),retained=len(catalog),graphs=len(graphs))
            costs,log=circuit_costs(a,graphs)
            for key,(seed,mark,offers) in catalog.items():
                for row in offers:row.append(costs[row[0]])
                def value(rec):
                    area,slack,proof=rec[-1]
                    check(area>0 and slack is not None and len(proof)==64,'unverified mapped label')
                    return area if slack>=0 else float('inf')
                prices0=[value(r) for r in offers]
                counts['wins']+=int(min(prices0)<prices0[0])
                counts['changed_price']+=int(len(set(prices0))>1)
            data=zlib.compress(json.dumps(catalog,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),4)
            digest=sha(data)
            with db:
                db.executemany('insert or ignore into graphs values(?,?)',[(k,g.binary()) for k,g in graphs.items()])
                db.execute('insert into blocks values(?,?,?,?,?,?,?,?)',(split,index,src,digest,data,
                           json.dumps(dict(counts),sort_keys=True),cpu()-t,time.monotonic()-w))
            print(split,index,dict(counts),round(cpu()-t,3),round(time.monotonic()-w,3),
                  resource.getrusage(0).ru_maxrss)
            done+=1
        check(all(k in keys and keys[k]==row[0] for k,row in catalog.items()),
              'wrong parent in checkpoint')
        sums[split].update(counts)
        digests[split].update((src+digest).encode())
    for split,stats in sums.items():
        stamp=digests[split].hexdigest()
        with db:db.execute('insert or ignore into completion values(?,?)',(split,stamp))
        check(db.execute('select tag from completion where fold=?',(split,)).fetchone()==(stamp,),'identity')
        print(split,stamp,dict(stats),db.execute('select sum(cpu),sum(wall) from blocks where fold=?',(split,)).fetchone())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','ledger','model','cache','database'):p.add_argument(k,type=Path)
    for k,v in dict(stripe=12,per_parent=12,batch=64,cap=180000,quota=4,until=0).items():
        p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    run(p.parse_args())
