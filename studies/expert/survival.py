"""Supervise the last use of each operand jointly with the next gate.

At a frontier, every remaining instruction over currently live operands
can move to the front. Count consumers, including both output pins. The
targets say which operands must survive to execute THAT continuation.
They do not assert that every other implementation is impossible.
"""
from live import (code as features,moves,columns,actions,observe,Problem,Solution,
                  step,sha,check,contract,close,Counter,Path,json,np,time,defaultdict)
from trails import exclusion,invariant
from exhaust import code as teacher,batches,unpack
from cell_labels import FORGE
import sqlite3
import argparse
import resource
import hashlib
import zlib


def code():
    return sha(Path(__file__).read_bytes()+Path(__file__).with_name('trails.py').read_bytes()+
           (FORGE/'evaluation/fold_guard.py').read_bytes()+(features()+teacher()).encode())


def frontier(p,solution):
    n=len(p.inputs)
    x=list(p.inputs)
    solution.verify(p)
    check(solution==solution.prune(n),'dead input program')
    for j,(a,b,k) in enumerate(solution.gates):
        base=n+j
        rest=solution.gates[j:]
        uses=Counter(i>>1 for i in solution.roots if i>=0)
        uses.update(u for g in rest for u in g[:2])
        ids=sorted(u for u in uses if u<base)
        m=len(ids)
        check(2<=m<=12,'training width')
        coords={v:t for t,v in enumerate(ids)}
        signals=tuple(x[i] for i in ids)
        if close(signals,p) is None:
            choices=[]
            for a0,b0,k0 in rest:
                if b0>=base:continue
                u,v=coords[a0],coords[b0]
                keep=int(uses[a0]>1)+2*int(uses[b0]>1)
                pos=5*(u*(2*m-u-1)//2+v-u-1)+k0
                check(moves(m)[pos]==(u,v,k0),'incorrect move')
                choices.append(pos*4+keep)
            check(choices,'no ready instruction')
            yield j,Problem(signals,p.allowed,p.mask),len(rest),sorted(set(choices))
        x.append(step(a,b,k,x,p.mask))


def label(rows,buf,seen,blocked,parents):
    counts=Counter()
    output=[]
    grouping=defaultdict(list)
    for (_,seed,kind,_),(tag,p,w,d,_,_,u) in zip(rows,unpack(buf,rows),strict=True):
        check(kind not in ('mix','blend') and seed not in parents,'family')
        counts['roots']+=1
        # Give an optimal path precedence at a duplicated frontier.
        # The ablations subsequently use identical retained states.
        for path in [u,w]:
            if not path or not path.gates:continue
            for t,q,length,ready in frontier(p,path):
                n=len(q.inputs)
                if length>12:
                    counts['too_long']+=1
                    continue
                projection,_=contract(p,q.inputs,False)
                check(projection,'invalid projection')
                key=invariant(n,projection.allowed)
                if key in blocked:
                    counts['blocked']+=1
                    continue
                if key in seen:
                    counts['duplicates']+=1
                    continue
                seen.add(key)
                counts['states']+=1
                counts['width%d'%n]+=1
                counts['distance%d'%length]+=1
                if t==0:counts['initial']+=1
                if path is u:counts['minimum']+=1
                else:counts['source']+=1
                counts['choices']+=len(ready)
                counts['retain']+=sum(int(bool(z%4)) for z in ready)
                counts['both']+=sum(int(z%4==3) for z in ready)
                grouping[n].append((q,ready))
                output.append([key,tag,seed,t,int(path is u),q.inputs,q.allowed,length,ready])
    for n,block in grouping.items():
        for l in range(0,len(block),128):
            batch=block[l:l+128]
            _,h=observe([(p.inputs,p) for p,r in batch])
            for (_,r),e in zip(batch,h,strict=True):
                check(e[:,:,0].reshape(-1)[r].all(),'teaching impossible retirement')
    return zlib.compress(json.dumps(output,separators=(',',':')).encode(),4),counts


def stream(path,limit):
    db=sqlite3.connect(f'file:{path}?mode=ro',uri=True)
    rev,held,cfg=db.execute('select * from meta').fetchone()
    check(rev==code(),'revision')
    f=json.loads(cfg)
    check(limit>0 and limit<=f['total'] and (limit%f['batch']==0 or limit==f['total']),'length')
    end=0
    for lo,h,b in db.execute('select lo,hash,data from batches where lo<? order by lo',(limit,)):
        check(lo==end and sha(b)==h,'training rows')
        for k,tag,seed,t,exact,leaves,fields,d,r in json.loads(zlib.decompress(b)):
            q=Problem(tuple(leaves),tuple(fields),fields[0]|fields[1]|fields[2]|fields[3])
            yield k,tag,seed,t,exact,q,d,r
        end=min(end+f['batch'],f['total'])
    db.close()
    check(end==limit,'missing examples')


def main(a):
    t=time.process_time();wall=time.monotonic()
    root=sqlite3.connect(f'file:{a.roots}?mode=ro',uri=True)
    rev,cfg=root.execute('select * from meta').fetchone()
    cfg=json.loads(cfg)
    check(rev==teacher() and cfg['stop']==1190,'wrong source')
    rows=list(batches(a.source,cfg['stop'],'fit',cfg['fit']))
    size=cfg['batch']
    end=a.limit or len(rows)
    check(0<end<=len(rows) and (end==len(rows) or not end%size),'whole blocks')
    db=sqlite3.connect(a.out)
    db.executescript('''
        pragma journal_mode=WAL;
        create table if not exists meta(code text,held text,config text);
        create table if not exists batches(lo integer primary key,src text,hash text,data blob,
                                              counts text,cpu real,wall real);
    ''')
    held,parents=exclusion(a.source)
    stamp=(code(),sha(repr((sorted(held),sorted(parents))).encode()),
           json.dumps(dict(total=len(rows),batch=size,teacher=cfg),sort_keys=True))
    if not db.execute('select 1 from meta').fetchone():
        with db:db.execute('insert into meta values(?,?,?)',stamp)
    check(db.execute('select * from meta').fetchall()==[stamp],'version changed')
    seen=set()
    count=Counter()
    h=hashlib.sha256()
    for lo in range(0,end,size):
        chunk=rows[lo:lo+size]
        src=root.execute("select src,hash,buf from chunks where fold='fit' and i=?",(lo,)).fetchone()
        check(src and sha(repr(chunk).encode())==src[0] and sha(src[2])==src[1],'missing teacher')
        prev=db.execute('select src,hash,data,counts from batches where lo=?',(lo,)).fetchone()
        if prev:
            ref,k,b,s=prev
            check(src[1]==ref and sha(b)==k,'source changed')
            stats=json.loads(s)
            for z in json.loads(zlib.decompress(b)):
                check(z[0] not in seen and z[0] not in held,'overlap')
                seen.add(z[0])
        else:
            start=time.process_time()
            wall0=time.monotonic()
            b,stats=label(chunk,src[2],seen,held,parents)
            k=sha(b)
            with db:db.execute('insert into batches values(?,?,?,?,?,?,?)',
                (lo,src[1],k,b,json.dumps(dict(stats)),time.process_time()-start,time.monotonic()-wall0))
        h.update((k+src[1]).encode())
        count.update(stats)
        if not lo%(size*8):
            print(lo,count['states'],count['retain'],count['both'],count['minimum'],
                  round(time.process_time()-t,3),resource.getrusage(0).ru_maxrss)
    check(len(seen)==count['states'] and count['roots']==end,'counts')
    print(json.dumps(dict(counts=count,identity=h.hexdigest(),cpu=time.process_time()-t,
            wall=time.monotonic()-wall,peak_kib=resource.getrusage(0).ru_maxrss,gpu_seconds=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','roots','out'):p.add_argument(k,type=Path)
    p.add_argument('--limit',type=int,default=0)
    main(p.parse_args())
