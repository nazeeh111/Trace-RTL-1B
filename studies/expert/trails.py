"""Build counterexample and shortest-suffix targets on live coordinates.

No neural feature contains the incumbent or its continuation. Training
and evaluation parents are already disjoint. A second, deliberately
lossy filter rejects any relation with the same cofactor invariant as
a non-fitting source. Deduplication uses stable first occurrence.
"""
from exhaust import code as teacher,unpack,actions,solve,check,Path,sha,np,sqlite3,json,zlib,batches
from project import code as projection,trace
from splices import code as counterexamples,errors
from corpus import read,encode
from cell_labels import FORGE
from collections import defaultdict,Counter
import time
import argparse
import hashlib
import resource
import sys
sys.path.append(str(FORGE/'evaluation'))
from fold_guard import invariant


def code():
    return sha(Path(__file__).read_bytes()+(FORGE/'evaluation'/'fold_guard.py').read_bytes()+
               (teacher()+projection()+counterexamples()).encode())


def exclusion(source):
    blocked=set()
    parents=set()
    with sqlite3.connect(f'file:{source}?mode=ro',uri=True) as db:
        for seed,body in db.execute("select seed,body from examples where fold!='fit' order by id"):
            n,fields,*_=json.loads(body)
            blocked.add(invariant(n,fields))
            parents.add(seed)
    return blocked,parents


def steps(p,w):
    if len(w.gates)<=7:yield -1,p,w
    for t,q,a in trace(p,w):
        if len(a.gates)<=7 and q!=p:yield t,q,a


def build(rows,buf,seen,blocked,parents,cap):
    counts=Counter()
    groups=defaultdict(list)
    known=[]
    for (_,seed,kind,_),(tag,p,w,d,x,c,u) in zip(rows,unpack(buf,rows),strict=True):
        check(seed not in parents and kind not in ('mix','blend'),'parent')
        counts['tasks']+=1
        # A source frontier wins ties. Only the second pass through
        # the training recipe may use additional oracle-path states.
        for origin,answer in enumerate((w,u)):
            if answer is None or not answer.gates:continue
            for t,q,suffix in steps(p,answer):
                n=len(q.inputs)
                key=invariant(n,q.allowed)
                if key in blocked:
                    counts['blocked']+=1
                    continue
                if key in seen:
                    counts['duplicate']+=1
                    continue
                seen.add(key)
                item=(key,tag,seed,origin,t,q,suffix)
                if t==-1:
                    known.append((*item,d,c))
                else:
                    groups[n,len(suffix.gates)].append(item)
    for (n,limit),items in sorted(groups.items()):
        for i in range(0,len(items),256):
            group=items[i:i+256]
            depths,_,costs,*_=solve([r[-2] for r in group],limit,cap)
            for row,d,c in zip(group,depths.tolist(),costs,strict=True):
                check(d!=-1 and (d==-3 or 0<=d<=limit),'missing suffix')
                if row[3]:check(d in (-3,limit),'shorter optimal continuation')
                known.append((*row,d,c))
    output=[]
    for key,tag,seed,origin,t,p,a,d,c in known:
        counts['admitted']+=1
        counts['d%d'%d]+=1
        if t<0:counts['root']+=1
        elif origin:counts['optimal_path']+=1
        else:counts['source_path']+=1
        rows=errors(p,a)
        counts['splices']+=len(rows)
        counts['valid']+=int((rows==0).sum())
        counts['hard']+=int((rows==1).sum())
        if d>0:
            check((c!=255).any(),'no optimum')
            counts['contexts_disagree']+=int(not np.any((c==c.min())&(rows==0)))
        row=(key,tag,seed,origin,t,encode(p,a),d,
             c.tobytes().hex() if d>0 else '',rows.tobytes().hex())
        output.append(row)
    return zlib.compress(json.dumps(output,separators=(',',':')).encode(),3),counts


def stream(dbpath,length,contexts):
    check(contexts in ('root','source','both') and length>0,'context choice')
    with sqlite3.connect(f'file:{dbpath}?mode=ro',uri=True) as db:
        rev,cfg,held=db.execute('select * from meta').fetchone()
        check(rev==code(),'different teacher')
        cfg=json.loads(cfg)
        n=0
        for start,k,data in db.execute('select i,h,data from blocks where i<? order by i',(length,)):
            check(n==start and k==sha(data),'cache integrity')
            for key,tag,seed,origin,t,body,d,raw,miss in json.loads(zlib.decompress(data)):
                if contexts=='root' and t>=0:continue
                if contexts=='source' and origin:continue
                p,a=read(body)
                m=len(p.inputs)
                check(key==invariant(m,p.allowed),'incorrect exposure')
                y=np.asarray([g in a.gates for g in actions(m)],dtype=np.uint8)
                check(y.any(),'no incumbent')
                if d>0:
                    c=np.frombuffer(bytes.fromhex(raw),np.uint8)
                    check(y.shape==c.shape and c.min()<255,'declaration')
                    y+=2*(c<255).astype(np.uint8)+4*(c==c.min()).astype(np.uint8)
                e=np.frombuffer(bytes.fromhex(miss),'<u2')
                check(e.shape==y.shape and e.max()<=p.mask.bit_count() and (e[(y&1)>0]==0).all(),'invalid denial')
                if d!=0:yield tag,seed,p,y,d,len(a.gates),e
            n+=cfg['batch']
        check(n==length or (length==cfg['count'] and n-cfg['batch']<length<=n),'incomplete prefix')


def main(a):
    t=time.process_time()
    w=time.monotonic()
    root=sqlite3.connect(f'file:{a.roots}?mode=ro',uri=True,timeout=60)
    rev,cfg=root.execute('select * from meta').fetchone()
    check(rev==teacher() and a.cap>0,'root teacher')
    conf=json.loads(cfg)
    size=conf['batch']
    tasks=list(batches(a.source,1190,'fit',conf['fit']))
    blocked,parents=exclusion(a.source)
    held=sha(repr((sorted(blocked),sorted(parents))).encode())
    config=json.dumps(dict(batch=size,count=len(tasks),cap=a.cap,source=conf),sort_keys=True)
    db=sqlite3.connect(a.out,timeout=60)
    db.executescript('''
        pragma journal_mode=WAL;
        create table if not exists meta(code text,cfg text,held text);
        create table if not exists blocks(i int primary key,src text,h text,data blob,metrics text,cpu real,wall real);
    ''')
    stamp=code(),config,held
    if not db.execute('select 1 from meta').fetchone():
        with db:db.execute('insert into meta values(?,?,?)',stamp)
    check(db.execute('select * from meta').fetchall()==[stamp],'counterexample configuration')
    print('reserved',len(blocked),len(parents),'setup',round(time.process_time()-t,2))
    seen=set()
    counts=Counter()
    identity=hashlib.sha256()
    n=a.limit or len(tasks)
    check(0<n<=len(tasks) and (not n%size or n==len(tasks)),'whole chunks required')
    for lo in range(0,n,size):
        rows=tasks[lo:lo+size]
        src=root.execute("select src,hash,buf from chunks where fold='fit' and i=?",(lo,)).fetchone()
        check(src and src[0]==sha(repr(rows).encode()) and src[1]==sha(src[2]),'root coverage')
        row=db.execute('select src,h,data,metrics from blocks where i=?',(lo,)).fetchone()
        if row:
            root_hash,k,b,s=row
            check(src[1]==root_hash and k==sha(b),'checkpoint integrity')
            for z in json.loads(zlib.decompress(b)):
                check(z[0] not in seen and z[0] not in blocked,'overlap')
                seen.add(z[0])
            stats=json.loads(s)
        else:
            u=time.process_time();v=time.monotonic()
            b,stats=build(rows,src[2],seen,blocked,parents,a.cap)
            k=sha(b)
            with db:db.execute('insert into blocks values(?,?,?,?,?,?,?)',(lo,src[1],k,b,
                       json.dumps(stats,sort_keys=True),time.process_time()-u,time.monotonic()-v))
            if not lo%(size*8):print(lo,dict(stats),round(time.process_time()-u,3))
        identity.update((src[1]+k).encode())
        counts.update(stats)
    check(len(seen)==counts['admitted'],'deduplication')
    print('aggregate',dict(counts),identity.hexdigest(),round(time.process_time()-t,3),
          round(time.monotonic()-w,3),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','roots','out'):p.add_argument(k,type=Path)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--cap',type=int,default=120000)
    main(p.parse_args())
