"""Build graph learning examples on the hypercube of control inputs.

Each candidate names the actual truth table for one physical wire.
Vertices are opcode assignments. Edges toggle one control input.
Channels include changes in joint feasible domains and downstream loads.
No outcome, target or episode identity enters the features.
"""
from trajectory import (Path,np,torch,raw,sha,cpu,time,resource,Counter,json,require,read,
    argparse,training,unpack,pack,Instantiated,Frame,Domain,cost,cheapest,complete,basis,
    support,number,branch,packet,bind,lru_cache,db_open,fetch,zlib,code as teacher,
    dataclass,options,nearest,bound,dataset)
from capabilities import SIZE
from predicates import cof
from twoport import FIXED,S,MUX,TICKS
import sqlite3
import io
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+teacher().encode())


@lru_cache(4096)
def downstream(key):
    r=unpack(key)
    n=FIXED+r.pins+len(r.gates)
    d=[[-100]*n for j in range(2)]
    fan=[0]*n
    for j,u in enumerate(r.roots):d[j][u>>1]=0
    for i,g in reversed(list(enumerate(r.gates,FIXED+r.pins))):
        for u in g[1:4 if g[0]==MUX else 3]:
            fan[u>>1]+=1
            for table in d:table[u>>1]=max(table[u>>1],table[i]+TICKS[g[0]])
    return tuple((max(-1,d[0][i]),max(-1,d[1][i]),fan[i]) for i in [*range(FIXED,FIXED+r.pins),S])


@lru_cache(65536)
def geometry(m,x):
    n=1<<m
    q=[(x>>j)&1 for j in range(n)]
    cross=[]
    for i in range(m):
        lo,hi=cof(m,x,i)
        cross.append((lo^hi).bit_count()/n)
    return (x.bit_count()/n,support(m,x).bit_count()/m,min(cross),max(cross),
            sum(cross)/m,sum(v*v for v in cross)/m),q


def ambiguity(s):
    ns=[v.bit_count() for v in s.bits]
    return sum(u>1 for u in ns),sum(ns),max(ns)


def context(s):
    dom=s.task
    m=dom.m
    n=1<<m
    arity=dom.width
    uses=downstream(dom.key)
    count=sum(len(v) for v in dom.records)
    start=ambiguity(s)
    est=bound(s)
    touched=cost(s)
    for (j,x),after in options(s):
        on,off=s.forced[j]
        conf=on|off
        unresolved=[t for t in after.forced]
        end=ambiguity(after)
        cheap=cheapest(m,on,off)[0]
        depth=uses[j]
        f,q=geometry(m,x)
        adj=bound(after)
        # Estimate only the committed subgraph. Exact prices of
        # private rollouts are never computed during feature extraction.
        paid=cost(after)
        features=[m/5,arity/8,len(s.trace)/arity,(j==arity-1),cheap/12,(x in s.literals),
                  conf.bit_count()/n,on.bit_count()/n,off.bit_count()/n,
                  (x&~conf).bit_count()/n,depth[0]/10,depth[1]/10,depth[2]/4,
                  start[0]/n,start[1]/count,start[2]/64,end[0]/n,end[1]/count,end[2]/64,
                  len(unresolved)/arity,touched/500,paid/500,(paid-touched)/100,
                  est/50,adj/50,(est-adj)/12,(paid/10+adj)/50,*f]
        previous=s.bits
        afterbits=after.bits
        channels=[]
        pin=dom.pins[j]
        for i,word in enumerate(q):
            u=previous[i].bit_count()
            v=afterbits[i].bit_count()
            a=0
            b=0
            free=0
            for k in unresolved:
                z=dom.pins[k][i]
                plus=(z&afterbits[i]).bit_count()
                if 0<plus<v:free+=1
                a+=plus/v
                b+=(plus/v)*(1.-plus/v)
            setting=sum((val>>i)&1 for k,val in s.trace)
            channels.append((word,(on>>i)&1,(off>>i)&1,(pin[i]&previous[i]).bit_count()/u,
                  u/len(dom.records[i]),v/u,min(1.,u/16),min(1.,v/16),free/arity,a/arity,4*b/arity,
                  setting/arity,dom.values[i].flag,bool(dom.values[i].transition)))
        yield (j,x),after,features,channels


def batch(v):
    offer=list(context(v))
    return ([(cmd,step) for cmd,step,_,_ in offer],
            np.array([f for _,_,f,_ in offer],np.float32),
            np.array([c for _,_,_,c in offer],np.float32))


def lesson(t,v):
    dom=Domain.make(v,bytes.fromhex(t['key']))
    s=dom.initial.solved()
    for slot,r in enumerate(t['actions']):
        pairs,f,c=batch(s)
        require([cmd for cmd,step in pairs]==[tuple(z[:2]) for z in r['options']],'different actions')
        y=np.array([min(x[2:]) for x in r['options']],np.float32)
        require((y>=0).all() and len(y)>0,'bad labels')
        yield slot,f,c,y
        s=pairs[r['chosen']][1]
    require(not s.forced and cost(s)==t['final'],'episode replay')
    dom.solve(s)


def sample(src,record):
    r,v,p=src
    require(record['parent']==r['digest'],'different origin')
    pieces=[]
    for j,t in enumerate(record['records']):
        require(bytes.fromhex(t['key']) in p,'unknown base')
        for slot,f,c,y in lesson(t,v):pieces.append((j,slot,f,c,y))
    if not pieces:return b'',0,0
    h=io.BytesIO()
    np.savez_compressed(h,meta=np.array([(j,slot,len(y)) for j,slot,f,c,y in pieces],np.int32),
            f=np.concatenate([z[2] for z in pieces]),c=np.concatenate([z[3] for z in pieces]),
            y=np.concatenate([z[4] for z in pieces]))
    return h.getvalue(),len(pieces),sum(len(z[4]) for z in pieces)


def make(a):
    roots=training(a.src,a.book,a.n)
    teacherdb=db_open(a.episodes)
    h=json.loads(teacherdb.execute('select config from header').fetchone()[0])
    require(h['code']==teacher() and h['book']==sha(raw(read(a.book))),'episode lineage')
    settings=dict(version=code(),input=h)
    dest=sqlite3.connect(a.out,timeout=90)
    dest.executescript("""
    pragma journal_mode=wal;
    create table if not exists meta(i int primary key,config blob);
    create table if not exists training(i int primary key,parent text unique,fold text,labels text,blob blob,
                                        steps int,decisions int,cost real);
    """)
    with dest:dest.execute('insert or ignore into meta values(0,?)',(raw(settings),))
    require(dest.execute('select config from meta').fetchone()[0]==raw(settings),'wrong features')
    total=Counter()
    print('preparing',sha(raw(settings)),flush=True)
    for j,s in enumerate(roots):
        r,v,p=s
        key=r['digest'],'train',j
        rec=fetch(teacherdb,key)
        require(rec is not None,'missing training origin '+str(j))
        seal=sha(raw(rec['records']))
        idx=dest.execute('select steps,decisions,cost,labels,parent from training where i=?',(j,)).fetchone()
        if idx is None:
            t=cpu()
            b,m,n=sample(s,rec)
            sec=cpu()-t
            with dest:dest.execute('insert into training values(?,?,?,?,?,?,?,?)',
                  (j,r['digest'],r['family'],seal,b,m,n,sec))
        else:
            m,n,sec,stored,parent=idx
            require(stored==seal and parent==r['digest'],'inconsistent lessons')
        total.update(steps=m,decisions=n,cpu=sec)
        if j<2 or j%16==15:print(j,dict(total),resource.getrusage(0).ru_maxrss,flush=True)
    print('finished',dict(total))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','episodes','out'):p.add_argument(k,type=Path)
    p.add_argument('--n',type=int,default=256)
    make(p.parse_args())

