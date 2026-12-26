"""Data-only readers for implemented windows and training-only lane graphs."""
from impact import (encode,signals,axes,Path,Graph,query,records,materialize,Counter,sha,
                    np,json,time,check,UNIT)
from implementation import code as labels
from dataclasses import dataclass
import sqlite3
import hashlib


@dataclass
class Task:
    tag:str
    parent:int
    versions:list
    price:list
    metrics:list
    programs:list


def unit(area):
    n=round(area*1000/UNIT)
    check(n>0 and abs(n*UNIT-area*1000)<1.e-3,'off-library area')
    return n


def metadata(fold,tag,tasks,bins):
    h=hashlib.sha256()
    h.update(tag.encode())
    count=Counter()
    for t in tasks:
        count['tasks']+=1
        count['graphs']+=len(t.versions)
        count['pairs']+=len(t.versions)*(len(t.versions)-1)//2
        count['varying']+=int(len({unit(v[0]) for v in t.metrics})>1)
        count['useful']+=int(any(v[0]<t.metrics[0][0] and v[1]>=0 for v in t.metrics))
        h.update(repr((t.tag,t.parent,t.metrics,t.programs)).encode())
    return dict(fold=fold,labels=h.hexdigest(),parents=len({r.parent for r in tasks}),
                counts=dict(count),bins=dict(bins))


def windows(path,fold,limit=0):
    db,cfg=query(path)
    total=db.execute('select count(*) from blocks where fold=?',(fold,)).fetchone()[0]
    if not limit:
        check(db.execute('select tag from completion where fold=?',(fold,)).fetchone(),'incomplete fold')
    else:
        check(cfg['stripe']*total>=limit>0 and limit%cfg['stripe']==0,'request complete stripes')
    start=0
    manifest=hashlib.sha256()
    for i,src,digest in db.execute('select i,src,digest from blocks where fold=? order by i',(fold,)):
        if limit and i>=limit:break
        check(start==i,'gap')
        manifest.update((src+digest).encode())
        start+=cfg['stripe']
    if not limit:
        check((manifest.hexdigest(),)==db.execute('select tag from completion where fold=?',(fold,)).fetchone(),
              'different dataset')
    entries=[]
    seen=set()
    bins=Counter()
    for tag,(seed,stamp,offers) in records(db,fold,limit):
        check(stamp not in seen and offers,'alias')
        seen.add(stamp)
        by_graph={}
        for j,offer in enumerate(offers):
            token,length,charge,gates,roots,measurement=offer
            check(len(measurement)==3 and len(measurement[2])==64,'unverified')
            prev=by_graph.get(token)
            if prev is not None:
                check(prev[-1]==measurement,'inconsistent price')
                bins['repeated']+=1
                # Preserve the reference. Pick the lowest charge for
                # equal AIGs among the proposed versions.
                if token==offers[0][0] or (prev[2],prev[1])<=(charge,length):continue
            by_graph[token]=offer
        cache=dict(materialize(db,by_graph))
        rows=list(by_graph.values())
        check(rows[0]==offers[0],'replaced reference')
        entries.append(Task(tag,seed,[encode(cache[k]) for k in by_graph],
                     [(s[2],s[1]) for s in rows],[s[-1] for s in rows],[s[0] for s in rows]))
    db.close()
    return entries,seen,metadata(fold,manifest.hexdigest(),entries,bins)


def unpad(program):
    steps,root,phase=program
    inputs={v for a,b,k in steps for v in (a,b) if v<24}
    n=len(inputs)
    if n>12:return
    check(n>=2 and inputs==set(range(n)),'padded inputs')
    g=Graph(n)
    wires=[2*(i+1) for i in range(n)]+[None]*(24-n)
    for i,j,k in steps:
        x,y=wires[i],wires[j]
        check(0<=k<=4 and x and y,'lane instruction')
        wires.append(g.XOR(x,y) if k==4 else g.AND(x^(k&1),y^((k>>1)&1)))
    g.out=[wires[root]^phase]
    return g.prune()


def fingerprint(g):
    # A conservative permutation, input and output phase invariant.
    # Equal aggregates may over-exclude distinct functions.
    m,x,h,_=signals(g)
    z=h[g.out[0]>>1]
    size=m.bit_count()
    def weight(v,n):return min(v.bit_count(),n-v.bit_count())
    profile=[]
    for j,col in enumerate(x):
        c=(z&col)>>(1<<j)
        d=z&~col
        profile.append((min(weight(c,size//2),weight(d,size//2)),
                        max(weight(c,size//2),weight(d,size//2)),(c^d).bit_count()))
    return sha(repr((len(x),weight(z,size),sorted(profile))).encode())


def lanes(path,limit=0):
    # From forge/lift/cells.py, synthetic four-input training family.
    # All rows are individually mapped labels from disjoint primary pins.
    # The broadcast inputs are independent during measurement, so even
    # two programs from a single generator are not a comparable pair.
    db=sqlite3.connect(f'file:{path}?mode=ro',uri=True)
    config,stop=db.execute('select * from run').fetchone()
    check(config=='86cb66007671579822518dade9abc54507d05bf7faa51bdb1e8b733c11faa46c' and stop==15000,
          'expected generated lane training labels')
    count=db.execute('select count(*) from costs').fetchone()[0]
    check(count==14179 and 0<=limit<=count,'lane prefix')
    db.close()
    parent={}
    bins=Counter()
    groups=[[],[]]
    db=sqlite3.connect(f'file:{path}?mode=ro',uri=True)
    for token,raw,area,slack,batch in db.execute(
        'select digest,program,area,slack,batch from costs order by digest limit ?',(limit or count,)):
        program=json.loads(raw)
        check(sha(json.dumps(program,separators=(',',':')).encode())==token and slack>=0,'lane integrity')
        g=unpad(program)
        if g is None:
            bins['oversize']+=1
            continue
        k=fingerprint(g)
        p=parent.setdefault(k,len(parent))
        partition=int(int(k[:12],16)%9==0)
        groups[partition].append(Task(token,p,[encode(g)],[(0,len(program[0]))],
                                       [[area,slack,batch]],[sha(g.binary())]))
    db.close()
    check({r.parent for r in groups[0]}.isdisjoint(r.parent for r in groups[1]),'lane leakage')
    return (*groups,dict(train=metadata('lane-fit',config,groups[0],bins),
                         validation=metadata('lane-validation',config,groups[1],bins)))


def load(path,domain,limit,dev):
    if domain=='lanes':
        check(dev==0,'lane validation is fixed')
        return lanes(path,limit)
    train,marks,fit=windows(path,'fit',limit)
    validation,held,valid=windows(path,'dev',dev)
    check(marks.isdisjoint(held) and {r.parent for r in train}.isdisjoint(r.parent for r in validation),
          'training overlap')
    return train,validation,dict(train=fit,validation=valid)


if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        p=Path(name)
        t=time.process_time()
        if 'lane' in p.name:
            tr,dev,m=lanes(p)
        else:
            dev,_,m=windows(p,'dev',12)
        print(json.dumps(m),round(time.process_time()-t,3))
