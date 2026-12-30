"""Induce new synthesis problems from the consequences of gate interventions.

The fit set is fixed before rollout. A program is a constructive upper
bound on the minimum, including a suffix of a suboptimal program. Carry
all topologically available actions and the exact last uses of their
arguments. The labels use charges recomputed for each polarity.
"""
from recombine import (HERE,Path,check,read,sha,code as producer,program,decode,checksum,
                       raw,sqlite3,Counter,defaultdict,stream,TRUE,restore,hashlib,resource,
                       argparse,os,json,time,zlib)
from residual import compose,Solution,Problem,map_all,replay,axes
from functools import lru_cache
import random
import struct


def code():return sha(Path(__file__).read_bytes()+producer().encode())


@lru_cache(None)
def index(n):
    return {(i,j,k):a for a,(i,j,k) in enumerate(
        (i,j,k) for i in range(n) for j in range(i+1,n) for k in range(5))}


def lead(n,solution):
    """All gates executable with the current wires, with live-after flags."""
    counts=Counter(v>>1 for v in solution.roots if v>=0)
    for i,j,_ in solution.gates:counts.update((i,j))
    check(all(counts[k] for k in range(n+len(solution.gates))),'spurious wire')
    use=[]
    for i,j,k in solution.gates:
        if i>=n or j>=n:continue
        check(i<j,'unsorted operands')
        h=int(counts[i]>1)+2*int(counts[j]>1)
        use.append(4*index(n)[i,j,k]+h)
    check(use,'no ready instruction')
    return tuple(sorted(set(use)))


def shuffled(p,n,bits):
    # Rephase inputs only. Preserve every row of the joint relation.
    inputs=tuple(v^(p.mask if bits>>i&1 else 0) for i,v in enumerate(p.inputs))
    return Problem(inputs,p.allowed,p.mask)


def orient(sol,n,bits):
    literals=tuple(2*i+((bits>>i)&1) for i in range(n))
    a=compose((),n,literals,0,sol)
    check(len(a.gates)==len(sol.gates),'changed length')
    return a


def import_bank(a,conn):
    """Bind entries to the exact fit splits and global trajectory ledger."""
    check(checksum(a.ledger)==TRUE and a.blocks>=0,'wrong training data')
    version=producer()
    counts=Counter()
    db=sqlite3.connect(a.db.resolve().as_uri()+'?mode=ro',uri=True)
    conn.executescript('''
      create table if not exists forms(t blob,shape blob,cost integer,primary key(t,shape))
        without rowid;
      create table if not exists origins(i integer primary key,tag text,source text);
    ''')
    h=hashlib.sha256()
    for j,key,entries in stream(a):
        rec=db.execute('select payload,hash,query from records where kind="harvest" and id=?',(j,)).fetchone()
        check(rec is not None,'missing harvest '+str(j))
        payload,digest,query=rec
        check(query==sha(raw([key,version])) and sha(payload)==digest,'changed donor block')
        fit={e[0]:e[2] for e in entries if not e[4]}
        rows,stats=read(payload)
        check(all(fit[example]==parent for _,_,_,parent,example in rows),'non-fit donor')
        h.update(digest.encode())
        counts.update(stats)
        row=conn.execute('select tag,source from origins where i=?',(j,)).fetchone()
        if row:
            check(row==(code(),digest),'duplicate ledger')
        else:
            with conn:
                conn.executemany('insert or ignore into forms values(?,?,?)',
                                  ((bytes.fromhex(t),bytes.fromhex(z),v) for t,z,v,_,_ in rows))
                conn.execute('insert into origins values(?,?,?)',(j,code(),digest))
        if j%10==0:print('ingest',j,len(rows),dict(counts),flush=True)
    used=conn.execute('select count(*) from origins').fetchone()[0]
    check(used==j+1 and (a.blocks or counts['states']==33826),'different corpus')
    return h.hexdigest(),dict(counts)


def sequence(conn,n):
    """Ordered by full projected table. Cap frequent trivial symmetries."""
    prev=None
    pool=[]
    for t,z,c in conn.execute('select t,shape,cost from forms where length(t)=? order by t,shape',(1<<n,)):
        if t!=prev:
            if prev is not None:yield prev,sorted(pool)[:24]
            prev=t
            pool=[]
        pool.append((c,z))
    if prev is not None:yield prev,sorted(pool)[:24]


def generate(groups,n,epoch,validate=True):
    batch=[]
    data=[]
    for tab,pool in groups:
        reference=restore(tab)
        flip=0 if epoch==0 else int(sha(raw([tab.hex(),epoch]))[:8],16)%(1<<n)
        p=shuffled(reference,n,flip)
        candidates=[]
        for original,shape in pool:
            a=decode(shape)
            if flip:a=orient(a,n,flip)
            if validate:a.verify(p)
            candidates.append((a,lead(n,a),original))
            batch.append((n,a))
        data.append((tab,flip,p,candidates))
    charges=iter(map_all(batch))
    for table,flip,p,candidates in data:
        prices={}
        lengths={}
        for a,moves,c in candidates:
            row=next(charges)
            cost=replay(p,a,row) if validate else int(row[0])
            check(cost>0 and (flip or cost==c),'cost mismatch')
            for move in moves:
                prices[move]=min(prices.get(move,255),cost)
                lengths[move]=min(lengths.get(move,255),len(a.gates))
        yield [table.hex(),flip,sorted([m,v,lengths[m]] for m,v in prices.items()),len(candidates)]
    check(next(charges,None) is None,'unused prices')


def build(conn,a,source,stats):
    conn.executescript('''
      create table if not exists samples(n integer,e integer,i integer,
        key text,digest text,payload blob,cpu real,wall real,primary key(n,e,i));
    ''')
    version=code()
    manifest=[]
    totals=Counter()
    for e in range(a.epochs):
        for n in range(2,9):
            rows=sequence(conn,n)
            counts=Counter()
            pos=0
            while True:
                from itertools import islice
                part=list(islice(rows,512))
                if not part:break
                tag=sha(raw([version,source,n,e,pos]))
                prior=conn.execute('select key,digest,payload,cpu,wall from samples where n=? and e=? and i=?',
                                   (n,e,pos)).fetchone()
                if not prior:
                    t=time.process_time()
                    w=time.monotonic()
                    output=zlib.compress(raw(list(generate(part,n,e))),3)
                    prior=tag,sha(output),output,time.process_time()-t,time.monotonic()-w
                    with conn:conn.execute('insert into samples values(?,?,?,?,?,?,?,?)',(n,e,pos,*prior))
                key,dg,z,t,w=prior
                check(tag==key and dg==sha(z),'wrong sample')
                manifest.append([n,e,pos,key,dg])
                data=read(z)
                check([bytes.fromhex(item[0]) for item in data]==[tab for tab,_ in part],'reordered samples')
                for _,_,moves,k in data:
                    best=min(v for _,v,_ in moves)
                    choices=[m for m,v,_ in moves if v==best]
                    counts.update(states=1,activated=k,moves=len(moves),
                                  choices=len(choices),growth=all((m&3)==3 for m in choices),
                                  contrast=max(v for _,v,_ in moves)>best)
                counts.update(cpu=t,wall=w)
                pos+=1
            print('made',e,n,dict(counts),flush=True)
            totals.update(counts)
    return dict(version=version,source=source,epochs=a.epochs,blocks=a.blocks,
                samples=manifest,harvest=stats,totals=dict(totals),identity=sha(raw(manifest)))


def run(a):
    t=time.process_time()
    w=time.monotonic()
    check(1<=a.epochs<=10,'phases')
    conn=sqlite3.connect(a.out)
    conn.executescript('pragma journal_mode=WAL;pragma cache_size=-16384;pragma temp_store=FILE;')
    source,stats=import_bank(a,conn)
    value=build(conn,a,source,stats)
    target=a.out.with_suffix('.json')
    payload=raw(value)
    if target.exists():check(target.read_bytes()==payload,'different generation')
    else:target.write_bytes(payload)
    print('finish',value['identity'],value['totals'],time.process_time()-t,time.monotonic()-w,
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('ledger','db','out'):p.add_argument(k,type=Path)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--blocks',type=int,default=0)
    run(p.parse_args())
