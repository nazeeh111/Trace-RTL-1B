"""At which decision does a known cheap program leave the search?

Compare the unmodified terminal search with an instrumented build. It
recognizes the same operation DAG under any valid topological order,
preserving signed operands and last uses. A second, diagnostic run can
promote these known paths to measure recoverable errors. This is an
offline upper-bound probe for a particular teacher, never a test policy.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
sys.path.insert(0,str(STUDY/'forest'))
import terminals as tm
from terminals import (sha,raw,check,task,torch,np,cpu,resource,Counter,defaultdict,
       freeze,read,Problem,Solution,arrays,empty,prior,Settings,C,argparse,json,lru_cache)
from teaching import open_source,pool,payload_hash,origin,peer,invariant,contract
from experts import overlap,digest_db
from proposals import model,portable
from continued import attach
sys.path.insert(0,str(HERE))
from observable_solver import tracking
import sqlite3,zlib,math
from contextlib import closing
from dataclasses import dataclass


def code():return sha(Path(__file__).read_bytes()+tracking().encode()+tm.code().encode())


@lru_cache(1)
def lib():
    q=C.CDLL(str(HERE/'_paths.so'))
    q.paths.argtypes=[C.c_int,C.c_void_p,C.c_void_p]+[C.c_int]*10+[C.c_void_p]*5
    q.paths.restype=C.c_int
    return q


def encode(w,n):
    check(0<len(w.gates)<=10 and w.prune(n)==w,'non-minimal witness')
    v=np.zeros(34,np.int32)
    v[:3]=[len(w.gates),*w.roots]
    seq=np.int32(w.gates).ravel()
    v[4:4+len(seq)]=seq
    return v


def shape(w,n):
    # Exact DAG canonicalization modulo gate order for a structurally
    # hashed program, including complemented operands and output phase.
    ids=[('input',i) for i in range(n)]
    for i,j,k in w.gates:
        x,y=(ids[i],k&1),(ids[j],(k>>1)&1)
        ids.append(('xor' if k==4 else 'and',*sorted([x,y])))
    def literal(r):return (ids[r//2] if r>=0 else ('constant',),r&1)
    return tuple(map(literal,w.roots))


def call(problems,goals,mode,logits,limit=10,width=64,root=16,reward=0,slots=128,audit=False):
    b=len(problems)
    n=len(problems[0].inputs)
    checked=Settings(width,0,0,0,root,(0,1))
    checked.check()
    ws=np.stack([encode(w,n) for w in goals])
    x=arrays(problems)
    t=np.zeros((b,10,10),np.int32)
    out=np.zeros((b,slots+1,34),np.int32)
    counts=np.zeros((b,9),np.uint64)
    w=empty()
    check(1<=b<=64 and ws.shape==(b,34) and
          all(len(q.inputs)==n and sol.verify(q)==sol for q,sol in zip(problems,goals,strict=True)) and
          logits.shape==(b,n*(n-1)*10) and logits.dtype==np.int32 and
          all(v.flags.c_contiguous for v in (ws,t,x,w,logits,out,counts)),'trace batch')
    result=lib().paths(reward,ws.ctypes.data,t.ctypes.data,b,n,limit,width,mode,slots,
          0,0,0,root,*(v.ctypes.data for v in (x,w,logits,out,counts)))
    check(result==1,'failed status '+str(result))
    if audit and reward==0:
        reference=list(tm.stream(problems,limit,mode,logits,w,checked,slots))
    for i,q in enumerate(problems):
        stat=counts[i].tolist()
        primary=tm.build(q,out[i,0]) if out[i,0,0]>=0 else None
        options=[tm.build(q,out[i,j+1]) for j in range(stat[7])]
        if audit and reward==0:
            check((primary,options,stat)==reference[i],'instrumentation changed native search')
        yield primary,options,stat,t[i]


def training_keys(db,end=1024):
    # Admit only roots represented on the V4 training side. Use its
    # existing cofactor and input guard. New development tasks drawn
    # elsewhere can never be used to derive teachers.
    origins,tags=overlap(db,end)
    allowed=set()
    for i,checksum,b in db.execute('select i,digest,body from records where i<? order by i,part,n',(end,)):
        if i//8%5==4:continue
        check(sha(b)==checksum,'bad teaching batch')
        for _,row in json.loads(zlib.decompress(b)):
            if row[0][3]==0 and row[-3] in origins and row[-2] in tags:
                allowed.add((row[-3],row[-2]))
    return allowed


@dataclass(frozen=True)
class Task:
    key:str
    p:object
    witness:object
    area:float
    maximum:float
    alternatives:tuple


def sources(r,more,keys,seen,total):
    check(r['i']==more['i'] and payload_hash(r)==more['source'] and
          r['i']<1024 and r['i']//8%5!=4,'unregistered origin')
    for q,v in zip(r['rows'],more['groups'],strict=True):
        total.update(rows=1)
        k=sha(raw(q['profile'][:2]))
        p,choices=pool(q,r,v,more)
        if not choices:total.update(no_program=1);continue
        n=len(p.inputs)
        view,_=contract(p,p.inputs,False)
        if not view or (k,invariant(n,view.allowed)) not in keys:
            total.update(guard=1);continue
        if k in seen:total.update(duplicate=1);continue
        seen.add(k)
        items=[]
        for w,(kind,j,area,slack) in choices.items():
            if slack<0 or area<=0:continue
            items.append((area,len(w.gates),sha(raw(portable(w))),w))
        items.sort()
        if not items or not 2<=items[0][1]<=10 or n>10:
            total.update(trivial=1);continue
        area,_,_,w=items[0]
        if len(set(w.gates))!=len(w.gates):total.update(repeated=1);continue
        total.update(used=1,priced=int(items[-1][0]>area),programs=len(items))
        yield Task(k,p,w,area,items[-1][0],tuple((v[-1],v[0]) for v in items))


def observation(q,group):
    primary,options,stat,t=group
    n=len(q.p.inputs)
    length=len(q.witness.gates)
    candidates=set(options)
    if primary:candidates.add(primary)
    forms={shape(z,n) for z in candidates}
    found=[cost for w,cost in q.alternatives if w in candidates]
    structural=[cost for w,cost in q.alternatives if shape(w,n) in forms]
    goal=shape(q.witness,n)
    order=[z for z in candidates if shape(z,n)==goal]
    stage=None
    # The last gate is tested for completion during expansion before
    # pruning. Only the preceding decisions have beam retention scores.
    for j in range(length-1):
        row=t[j].tolist()
        if row[8]:continue
        if not row[0]:reason='early_exit'
        elif not row[1]:reason='no_prefix'
        elif not row[3]:reason='no_child'
        elif row[4]>row[7]:reason='ranked_out'
        else:reason='tie_or_merge'
        stage=dict(depth=j+1,kind=reason,counts=row)
        break
    return dict(direct=q.witness in candidates,dag=bool(order),size=len(candidates),
            equal_cost=bool(found and min(found)==q.area),lost=stage,
            alternative=bool(found and min(found)>q.area),available=min(found) if found else None,
            same_dag_cost=bool(structural and min(structural)==q.area),
            expanded=stat[0],seen=stat[8],truncated=stat[8]>stat[7],
            trace=t[:length-1].tolist(),output=sha(raw(sorted(map(portable,candidates)))))


def summarize(row):
    total=Counter()
    for a in ('plain','oracle'):
        runs=row[a]
        total[a+'_dag']+=int(any(r['dag'] for r in runs))
        total[a+'_same_price']+=int(any(r['equal_cost'] for r in runs))
        total[a+'_retained']+=int(any(r['lost'] is None for r in runs))
        total[a+'_expanded']+=sum(r['expanded'] for r in runs)
    lost=not total['plain_dag']
    recover=bool(lost and total['oracle_dag'])
    total.update(n=1,priced=int(row['area']<row['maximum']),lost=int(lost),
            recovered=int(recover),lost_lower_cost=int(not total['plain_same_price'] and
            any(v['available'] is not None for v in row['plain'])))
    if lost:
        levels=[v['lost'] for v in row['plain']]
        if None in levels:total['lost_after_prefix']+=1
        else:
            r=max(levels,key=lambda v:v['depth'])
            total['root' if r['depth']==1 else 'later']+=1
            total[r['kind']]+=1
            if recover:
                total['recover_root' if r['depth']==1 else 'recover_later']+=1
    return total

def solved(tasks,actor,a):
    t=cpu()
    groups=defaultdict(list)
    for q in tasks:groups[len(q.p.inputs)].append(q)
    result=[]
    for n,rows in sorted(groups.items()):
        for j in range(0,len(rows),16):
            batch=rows[j:j+16]
            p=[x.p for x in batch]
            w=[x.witness for x in batch]
            score=prior(p,actor)
            item=[dict(key=x.key,area=x.area,maximum=x.maximum,target=portable(x.witness),
                    n=n,plain=[],oracle=[]) for x in batch]
            for mode in (0,1):
                for k,r in [('plain',0),('oracle',1000000)]:
                    outcomes=call(p,w,mode,score,root=16 if actor else 0,reward=r,
                                  width=a.width,audit=a.audit)
                    for x,v,q in zip(item,outcomes,batch,strict=True):
                        x[k].append(observation(q,v))
            result.extend(item)
    return result,cpu()-t


def run(a):
    freeze()
    t=cpu()
    d=a.root/'outcomes'
    source,orig=open_source(d/'out79.sqlite')
    added,addon=open_source(d/'peer83.sqlite')
    lessons,head=open_source(d/'lessons83.sqlite')
    check(orig['version']==origin() and addon['code']==peer() and
          head['prior']==sha(raw(orig)) and head['teacher']==sha(raw(addon)),
          'different source evidence')
    cohort=digest_db(lessons,1024)
    check(json.loads((STUDY/'outcomes/results/full87/job.json').read_bytes())['corpus']==cohort,'wrong training archive')
    allowed=training_keys(lessons)
    print('training',len(allowed),sha(raw(sorted(allowed))),round(cpu()-t,4),flush=True)
    actor=None
    if not a.fixed:
        actor=model(a.root/'liveness/common56/policy',cache=48)
        attach(actor,d/'full87')
    stamp=dict(teacher=cohort,solver=code(),width=a.width,order='first eligible fit sources',
               policy=actor.model.metadata if actor else None,stop=a.stop,audit=a.audit)
    db=sqlite3.connect(a.out)
    with db:
        db.executescript('''create table if not exists config(i integer primary key,body blob);
         create table if not exists batches(i integer primary key,digest text,body blob);''')
        db.execute('insert or ignore into config values(0,?)',(raw(stamp),))
        check(db.execute('select body from config where i=0').fetchone()[0]==raw(stamp),
              'different experiment')
    total=Counter()
    measure=Counter()
    seen=set()
    print('plan',sha(raw(stamp)),round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)
    for i in range(0,a.stop,8):
        if i//8%5==4:continue
        jobs=list(sources(read(source,i),read(added,i),allowed,seen,total))
        keys=sorted(v.key for v in jobs)
        previous=db.execute('select digest,body from batches where i=?',(i,)).fetchone()
        if previous is None:
            proposals,elapsed=solved(jobs,actor,a)
            payload=zlib.compress(raw(dict(rows=proposals,cpu=elapsed)))
            with db:db.execute('insert into batches values(?,?,?)',(i,sha(payload),payload))
        else:
            h,payload=previous
            check(sha(payload)==h,'bad checkpoint')
        batch=json.loads(zlib.decompress(payload))
        checked=sorted(row['key'] for row in batch['rows'])
        check(checked==keys,'changed sample')
        for record in batch['rows']:measure.update(summarize(record))
        print(i,dict(measure),round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)
    check(total['used']==measure['n'] and measure['n']>0,'empty audit')
    print('finished',dict(total),dict(measure),round(cpu()-t,4),flush=True)
    for q in (db,source,added,lessons):q.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--fixed',action='store_true')
    p.add_argument('--audit',action='store_true')
    p.add_argument('--width',type=int,default=64)
    p.add_argument('--stop',type=int,default=160)
    a=p.parse_args()
    check(1<=a.width<=64 and 0<a.stop<=1024 and a.stop%8==0,'selection')
    run(a)
