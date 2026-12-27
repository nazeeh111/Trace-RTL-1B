"""Semantic coordinate graph for a neural encoder.

A vertex is one possible bit of the intermediate code (a nontrivial
bipartition, up to complement) or a required output bit. For every raw
symbol, pulling a later bit back through the transition produces a
constant or a bit on earlier states. No training labels, state IDs,
menus or assigned codes participate in this graph.
"""
from coordinates import (np,sha,raw,Path,require,ints,Counter,lru_cache,
                          possibilities,canonical,code as solver)
from oracle import pairs,separates
from machines import reconstruct,load
from recourse import pack,unpack
import argparse,json,sqlite3,time,math,resource
from collections import defaultdict


def code():
    return sha(Path(__file__).read_bytes()+solver().encode()+(Path(__file__).parent/'oracle.py').read_bytes())


NODE=26
EDGE=8


def minority(mask,n):
    k=mask.bit_count()
    return min(k,n-k)


@lru_cache(32)
def links(m):
    a=[]
    b=[]
    if m>=3:
        for i,mask in enumerate(possibilities(m)):
            word=separates(m,mask)
            while word:
                bit=(word&-word).bit_length()-1
                a.append(i)
                b.append(bit)
                word&=word-1
    return ints(a),ints(b)


@lru_cache(8192)
def description(m,width,table):
    # Input symbol coordinates do not encode state numbers. All
    # orientation-dependent values occur in complement-invariant pairs.
    total=m*width
    full=(1<<m)-1
    row=(1<<width)-1
    kinds=Counter()
    var=0
    mixed=0
    for i in range(m):
        x=(table>>(i*width))&row
        kinds[x]+=1
        mixed+=0<x<row
        var+=minority(x,width)
    groups=sorted(kinds.values(),reverse=True)
    info=[(table==0 or table==(1<<total)-1),minority(table,total)/total,
          mixed/m,var/total,len(groups)/m,groups[0]/m,
          sum(g==1 for g in groups)/m,sum(g*g for g in groups)/(m*m),
          sum(min(k,kinds.get(row^col,0)) for col,k in kinds.items())/m]
    response=tuple(sum(((table>>(q*width+a))&1)<<q for q in range(m))
                   for a in range(width))
    ids=[canonical(x,m) for x in response]
    mult=Counter(ids)
    distances=[(i^j).bit_count()/m for p,i in enumerate(response) for j in response[p+1:]]
    info.extend([len(mult)/width,max(mult.values())/width,mult.get(0,0)/width,
                 sum(distances)/max(1,len(distances)),min(distances,default=0.),
                 max(distances,default=0.),sum(x==1 for x in distances)/max(1,len(distances))])
    edges=[]
    for j,mask in enumerate(ids):
        if not mask:continue
        diffs=[(response[j]^x).bit_count()/m for k,x in enumerate(response) if k!=j]
        edges.append((mask,(minority(mask,m)/m,mult[mask]/width,
             response.count(response[j])/width,response.count(full^response[j])/width,
             sum(diffs)/max(1,len(diffs)),min(diffs,default=0.),max(diffs,default=0.),
             sum(x==0 for x in diffs)/max(1,len(diffs)))))
    return tuple(info),tuple(edges)


def represent(chain):
    rows=[]
    send=[]
    receive=[]
    attributes=[]
    pos=[]
    cursor=0
    ps=[]
    qs=[]
    # First boundary has one state. There is no intermediate signal.
    pos.append(0)
    for t in chain.stages:
        m=t.following
        require(m<=10 and t.count<=10 and t.rows<=64,'graph budget')
        pos.append(len(rows))
        a,b=links(m)
        if len(a):
            ps.append(a+pos[-1])
            qs.append(b+cursor)
            cursor+=len(pairs(m))
        masks=possibilities(m)
        for terminal,bit,truth in ([(False,z,t.lift(z)) for z in masks]+
                                   [(True,0,v) for v in t.values]):
            stats,edges=description(t.count,t.alphabet,truth)
            fraction=minority(bit,m)/m
            local=[float(terminal),t.count/8,m/8,t.n/2,fraction,
                   int(m>=3 and minority(bit,m)==1),
                   int(minority(bit,m)*2==m),len(t.ports)/4,
                   math.log2(m)/3,math.log2(t.count)/3,*stats]
            for left,features in edges:
                send.append(len(rows))
                receive.append(pos[-2]+left//2-1)
                attributes.append(features)
            rows.append(local)
    x=np.array(rows,np.float32).reshape(-1,NODE)
    edges=np.array(attributes,np.float32).reshape(-1,EDGE)
    combine=lambda xs:ints(np.concatenate(xs) if xs else [])
    require(len(rows)>0 and len(x)==len(rows) and len(edges)==len(receive) and
           all(0<=b<a<len(rows) for a,b in zip(send,receive)),'pullback structure')
    return dict(x=x,edge=edges,send=ints(send),receive=ints(receive),positions=ints(pos),
                state=ints(chain.sizes),coordinate=combine(ps),pair=combine(qs))


def labeling(record,prices):
    # Materialize membership only after the input graph is sealed.
    index=[]
    group=[]
    layer=[]
    costs=[]
    for i,m in enumerate(record['state']):
        if m<3:continue
        menu=prices['menus'][i]
        for j,bits in enumerate(menu):
            for mask in bits:
                require(not (mask&1) and 0<mask<1<<int(m),'coordinate label')
                index.append(record['positions'][i]+mask//2-1)
                group.append(len(costs))
            layer.append(i)
            costs.append([prices[key][i][j] for key in ('future','now','prefix')])
    require(len(costs)>0 and np.all(record['x'][index,0]==0),'labels on output')
    return dict(used=ints(index),code=ints(group),boundary=ints(layer),
                regrets=np.array(costs,np.float32))


def config(book):
    return dict(version=code(),manifest=sha(raw(book)))


def database(path,settings=None):
    if settings:
        db=sqlite3.connect(path,timeout=120)
        db.executescript('''
            pragma journal_mode=wal;
            create table if not exists header (id int primary key, config blob);
            create table if not exists features (fold text, idx int, digest text, blob blob, cpu real, wall real,
               primary key(fold,idx),unique(digest));
        ''')
        with db:db.execute('insert or ignore into header values(0,?)',(raw(settings),))
        validate(db,settings)
    else:db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=120)
    return db


def validate(d,settings):
    require(d.execute('select config from header where id=0').fetchone()==(raw(settings),),'input graph drift')


def fill(a):
    book=load(a.book)
    d=database(a.out,config(book))
    for part in a.parts:
        totals=Counter()
        for i,row in enumerate(book['parts'][part]):
            old=d.execute('select digest,cpu,wall from features where fold=? and idx=?',(part,i)).fetchone()
            if old:
                require(old[0]==row['digest'],'mismatched graph')
                totals.update(cached=1,cpu=old[1],wall=old[2])
                continue
            tick=time.process_time()
            start=time.monotonic()
            rec=represent(reconstruct(row))
            blob=pack(rec)
            cpu=time.process_time()-tick
            wall=time.monotonic()-start
            with d:d.execute('insert into features values(?,?,?,?,?,?)',(part,i,row['digest'],blob,cpu,wall))
            totals.update(n=1,bytes=len(blob),nodes=len(rec['x']),edges=len(rec['send']),pairs=len(rec['pair']),
                          cpu=cpu,wall=wall)
            if i<2 or i%200==199:print(part,i,dict(totals),flush=True)
        print('done',part,dict(totals),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--parts',nargs='+',choices=['train','selection'],default=['selection','train'])
    fill(p.parse_args())
