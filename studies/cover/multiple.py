"""Derive lessons in one shared graph using only original synthetic families.

Three independently authored implementations may have drastically different
hidden signals. A legal action is a complete Nangate cell with all its
pin assignments. Rollouts pay once for each reachable instance. Save
both a strong incumbent and the result of a much larger offline search.
"""
from actions import Network,INV,LIB_HASH,cpu,np,sys,HERE,itertools,check,digest
from lessons import arrays,decode,persist
from cost import Schedule
from splice import join,dependence,source_sets
import hashlib,json,sqlite3,zlib,time,resource,collections,argparse
from pathlib import Path

def choices(s,seed,walks=48):
    rng=np.random.default_rng(seed)
    anchors=s.a.anchors
    desc=[];record={}
    for a in anchors:
        area,plan=s.descend(np.array(a,dtype=np.int32),4)
        desc.append((area,plan))
    cheapest=min(desc,key=lambda p:p[0])
    best=cheapest
    # Independent, source-conditioned initial conditions. Optimize under
    # exact joint fanout before disturbing any implementation.
    flow=[]
    for cost,plan in desc:
        for w in (.4,.8,1.2):
            _,y,_,_=s.update(plan,2,power=w)
            v,y=s.descend(y)
            flow.append((v,y))
            if v<best[0]:best=(v,y)
    after_flow=best[0]
    initial=best[1]
    record.update(anchor=min(s.update(a)[0] for a in anchors),descend=cheapest[0],flow=after_flow)
    starts=desc+flow
    for i in range(walks):
        if i%6<4:z=best[1]
        else:z=starts[int(rng.integers(len(starts)))][1]
        p=np.float32(rng.standard_normal(s.a.count)*[.5,.8,1.3,2.,.7,.5][i%6])
        if i%7==0:
            bias=rng.standard_normal(2*s.a.n)
            pos=s.owner*2+(s.ops[:,0]^1)
            p+=np.float32(.8*bias[pos])
        _,candidate,_,_=s.update(z,1 if i%2 else -1,p)
        v,trial=s.descend(candidate,4,first=(-1 if i%2 else 1))
        if v<best[0]:best=(v,trial)
        if i in [0,3,7,15,31]:record['trial%d'%(i+1)]=best[0]
    check(best[0]==s.verify(best[1]),'multi-start replay')
    record.update(teacher=best[0])
    return cheapest[1],initial,best[1],record

def lesson(use,seed,walks):
    start=cpu()
    individuals=[Network(item['post']) for item in use]
    a,report=join(individuals)
    s=Schedule(a)
    setup=cpu()-start
    greedy,flow,best,stats=choices(s,seed,walks)
    elapsed=cpu()-start
    total,groups,mixed=dependence(a,best)
    check(total==stats['teacher'],'mixture cost')
    comparison=[Schedule(z).teacher(seed,walks=walks//len(use))[1] for z in individuals]
    stats.update(source=min(x.source for x in individuals),base=individuals[0].source,
                 solo=min(c['teacher'] for c in comparison),solo_flow=min(c['area_flow'] for c in comparison),
                 cells=s.a.count,classes=s.a.n,merged=report.get('merged',0),mixed=bool(mixed),
                 solver_calls=report.get('sat',0),unknown=report.get('unknown',0),
                 cut_cycles=report['lost'],setup_cpu=setup,teacher_cpu=elapsed-setup,solo_cpu=cpu()-start-elapsed)
    payload=arrays(seed=s.seed,greedy=greedy,flow=flow,goal=best,offset=s.offset,ops=s.ops,out=s.out,
                   anchors=np.asarray(a.anchors,np.int32),
                   gate=np.array([m.gate for ops in a.choices for m in ops],dtype='S16'))
    return payload,stats

def run(args):
    t0=time.monotonic();t=cpu()
    names=['actions.py','lessons.py','cost.py','reprice.cpp','multiple.py','splice.py']
    config=dict(algorithm={name:digest(HERE/name) for name in names},source='labels-multiple',
                library=LIB_HASH,seed=args.seed,max_seed=1200,walks=args.walks,cap=40,width=4)
    db=persist(args.output,config)
    with sqlite3.connect(args.roster.resolve().as_uri()+'?mode=ro',uri=True) as other:
        identity={i:(r,s,f) for i,r,s,f in other.execute("select seed,root,structure,fold from derived where fold!='duplicate'")}
    done=dict(db.execute('select seed,root from derived'))
    total=collections.defaultdict(collections.Counter)
    seen={};j=0
    for phase in ['train','validation']:
        for key,kind,use in source_sets(args.corpus,phase,1200,3,identity):
            root,sig,fold=identity[key]
            # Reject exact reuses of a source from an earlier parent, even when
            # the original roots were syntactically different.
            digests=[v['digest'] for v in use]
            if any(h in seen for h in digests):continue
            seen.update(dict.fromkeys(digests,key))
            if args.partition and fold!=args.partition:continue
            if key in done:
                check(done[key]==root,'mismatched seed')
                item=json.loads(db.execute('select measures from derived where seed=?',(key,)).fetchone()[0])
            else:
                start=cpu()
                data,item=lesson(use,args.seed+key,args.walks)
                db.execute('insert into derived values(?,?,?,?,?,?,?,?)',
                           (key,root,sig,fold,kind,json.dumps(item),cpu()-start,data))
                db.commit()
            j+=1
            total[fold].update(item);total[fold]['count']+=1
            if j<=3 or j%24==0:
                q=total[fold]
                print('derived',j,fold,kind,q['source'],q['solo'],q['flow'],q['teacher'],q['mixed'],
                      round(cpu()-t,2),round(time.monotonic()-t0,2),flush=True)
    db.close()
    print(json.dumps(dict(totals=total,cpu=cpu()-t,wall=time.monotonic()-t0,
              peak_kib=resource.getrusage(0).ru_maxrss,gpu_seconds=0),sort_keys=True))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for label in ['corpus','roster','output']:p.add_argument(label,type=Path)
    p.add_argument('--walks',type=int,default=48)
    p.add_argument('--seed',type=int,default=863)
    p.add_argument('--partition',choices=['train','validation','transfer'])
    run(p.parse_args())
