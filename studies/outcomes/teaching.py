"""A common training cohort for solver, price and counterexample ablations.

Start from frozen V3 rollouts and two broad conventional completions.
Sampling of decision states depends on the submitted programs, never on
their implementation results. Teacher success is established by replay.
For every observed continuation and every legal pair of literal inputs,
replace one ready gate, hold its consumers fixed and count failing rows
of the *joint* output relation. The two output bits are not independent.

Use only training parents. Exclude signatures in the public reserve and
in the earlier internal validation set. Keep the same source partition
for each descendant. Simulation and mapper CPU are accounted upstream.
"""
from peer import (Path,sys,sha,raw,check,cpu,resource,Counter,sqlite3,read,tools,task,json,
        freeze,argparse,solution,verify_word,payload_hash,origin,code as peer)
from proposals import (STUDY,BASE,checked_source,sample,frontier,Solution)
from routing_data import (read_index,compact,invariant,contract,Tree,weights,file_sha,torch)
import splices
from collections import defaultdict
import numpy as np
import zlib


def code():return sha(Path(__file__).read_bytes()+(peer()+splices.code()).encode())


def open_db(path,cfg):
    d=sqlite3.connect(path,timeout=120)
    with d:
        d.executescript("""
        create table if not exists settings(i integer primary key,stamp blob);
        create table if not exists records(i int, part int, n int, m int, digest text,
                  body blob,primary key(i,part,n));
        create table if not exists audit(i integer primary key,stamp blob);
        create index if not exists expert on records(part,n);
        """)
        d.execute('insert or ignore into settings values(0,?)',(raw(cfg),))
    check(d.execute('select stamp from settings where i=0').fetchone()[0]==raw(cfg),'changed experiment')
    return d


def open_source(path):
    d=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    return d,json.loads(d.execute('select stamp from settings where i=0').fetchone()[0])


def suffix(p,w,t,q):
    # Preserve all physical identifiers, including the two polarities
    # and negative literal convention for constant outputs.
    split=len(p.inputs)+t
    refs={u for op in w.gates[t:] for u in op[:2] if u<split}
    refs.update(u>>1 for u in w.roots if 0<=u<2*split)
    check(len(refs)==len(q.inputs),'prefix width')
    live=sorted(refs)+list(range(split,len(p.inputs)+len(w.gates)))
    ids={old:i for i,old in enumerate(live)}
    ops=tuple((ids[a],ids[b],k) for a,b,k in w.gates[t:])
    roots=tuple((2*ids[v>>1]+v%2) if v>=0 else v for v in w.roots)
    return Solution(ops,roots).verify(q)


def certify(q,w,expected):
    # Exhaustive direct interpreter for a deterministic subset of the
    # efficient cofactor labels. No gate pruning or repair is allowed.
    n=len(q.inputs)
    ready=[i for i,(a,b,k) in enumerate(w.gates) if b<n]
    for j,op in enumerate(splices.actions(n)):
        best=q.mask.bit_length()+1
        for pos in ready:
            z=Solution(w.gates[:pos]+(op,)+w.gates[pos+1:],w.roots)
            x,y=z.run(q)
            loss=sum((part&~allow).bit_count() for part,allow in
                   zip(splices.parts(x,y,q.mask),q.allowed,strict=True))
            best=min(best,loss)
        check(best==expected[j],'counterexample replay mismatch')


def pool(row,task_info,g,added):
    p=task(row['profile'])[1]
    by={}
    for source,choices,prices in [('v3',row['kept'],task_info['metrics']),
                                  ('beam',g['pool'],added['prices'])]:
        for j,r in enumerate(choices):
            z=solution(r['solution'])
            verify_word(p,z,row['profile'][2])
            key=r['graphs'][1] if source=='v3' else r['graph']
            area,slack=prices[key][:2] if key else (0.,2.)
            check(area>=0 and 0<=slack<=2.,'missing price')
            if z in by:
                check(by[z][2:]==(area,slack),'different price for same solution')
                continue
            by[z]=(source,j,area,slack)
    return p,by


def positions(row,info,g,added,banned,counts,depth,seen,audit=False):
    p,by=pool(row,info,g,added)
    origin=sha(raw(row['profile'][:2]))
    check(origin==g['key'],'changed question')
    counts.update(parents=1,solved=int(bool(by)),programs=len(by))
    if not by:return
    # Choose paths by source and submission order. The same set of
    # intermediate states is exposed in all cost and proof treatments.
    support=set()
    keys={}
    selected=set()
    for name in ('v3','beam'):
        rows=[w for w,d in by.items() if d[0]==name]
        selected.update(rows[:depth])
    available=defaultdict(list)
    for w,(kind,index,area,slack) in by.items():
        for t,q,left,ready in frontier(p,w):
            sig=sha(raw([q.inputs,q.allowed]))
            if w in selected:
                support.add(sig)
                keys.setdefault(sig,(t,q,left,ready))
            available[sig].append((w,t,ready,area,slack))
    for sig in sorted(support):
        if sig in seen:
            counts['dup']+=1
            continue
        t,q,left,ready=keys[sig]
        n=len(q.inputs)
        view,_=contract(q,q.inputs,False)
        check(view and 2<=n<=12,'state support')
        tag=invariant(n,view.allowed)
        if tag in banned:
            counts['guard']+=1
            continue
        seen.add(sig)
        offers=available[sig]
        best={}
        miss=None
        for w,j,actions,area,slack in offers:
            tail=suffix(p,w,j,q)
            v=splices.errors(q,tail)
            if audit:certify(q,tail,v)
            miss=v if miss is None else np.minimum(miss,v)
            for r in actions:
                check(v[r//4]==0,'demonstrated transition refuted')
                best[r]=min(best.get(r,(float('inf'),0)),(area,-slack))
        check(len(miss)==5*n*(n-1)//2 and int(miss.max())<=q.mask.bit_length(),'invalid refutation')
        goals=sorted(best)
        charge=[round(best[r][0],6) for r in goals]
        slack=[round(-best[r][1],7) for r in goals]
        example=[q.inputs,q.allowed,row['profile'][2],t,left,0,goals]
        counts.update(states=1,root=int(t==0),overlap=int(len(offers)>1),witnesses=len(offers),
                    distinct=int(len(set(charge))>1),choices=len(goals),alternatives=len(miss),
                    refuted=int(np.sum(miss>0)),direct=int(audit)*len(miss)*len(offers))
        # q carries correlated rows. A zero at splice level concerns a
        # gate only. The accompanying keep choices are still constrained.
        yield n,[example,charge,slack,miss.tolist(),origin,tag,sig]


def make(r,more,banned,tree,a):
    groups=defaultdict(list)
    counts=Counter()
    seen=set()
    for j,(s,w) in enumerate(zip(r['rows'],more['groups'],strict=True)):
        for n,v in positions(s,r,w,more,banned,counts,a.depth,seen,r['i']==0 and j<2):
            groups[n].append(v)
    result=defaultdict(list)
    for n,entries in sorted(groups.items()):
        for i in range(0,len(entries),96):
            sub=entries[i:i+96]
            ids=compact([x[0] for x in sub],tree)
            for k,v in zip(ids,sub,strict=True):
                result[int(k)//32,n].append([int(k),v])
    return result,dict(counts)


def commit(d,i,groups,detail):
    rows=[]
    for (part,n),v in sorted(groups.items()):
        data=zlib.compress(raw(v),4)
        rows.append((i,part,n,len(v),sha(data),data))
    detail['digest']=sha(raw([v[:-1] for v in rows]))
    with d:
        d.executemany('insert into records values(?,?,?,?,?,?)',rows)
        d.execute('insert into audit values(?,?)',(i,raw(detail)))


def run(a):
    freeze()
    t=cpu()
    archive,cfg=checked_source(a.archive)
    src,original=open_source(a.old)
    d,addon=open_source(a.add)
    index=BASE/'policy.safetensors'
    header,params=weights(index)
    check(original['version']==origin() and original['source']==cfg and
         addon['code']==peer() and addon['source']==sha(raw(original)) and
         original['model']['index']==file_sha(index),'incompatible archive')
    tree=Tree(params['routing'],header['parameters']['experts'])
    banned=read_index()
    for i,b in archive.execute('select i,stats from data where i>=1024 order by i'):
        banned.update(json.loads(b)['guard'])
    setup=dict(engine=code(),prior=sha(raw(original)),teacher=sha(raw(addon)),
               index=file_sha(index),depth=a.depth,excluded=sha(raw(sorted(banned))))
    dst=open_db(a.out,setup)
    print('start',sha(raw(setup)),round(cpu()-t,5),flush=True)
    total=Counter()
    check(1<=a.depth<=2 and 0<=a.start<a.end<=1024 and a.start%8==a.end%8==0,'training range')
    for i in range(a.start,a.end,8):
        r=read(src,i)
        more=read(d,i)
        if not more and a.partial:continue
        check(more and r and i==r['i']==more['i'] and payload_hash(r)==more['source'],'bad receipts')
        key=sha(raw([r['rows'],r['metrics'],more['groups'],more['prices']]))
        rec=dst.execute('select stamp from audit where i=?',(i,)).fetchone()
        if rec:
            rec=json.loads(rec[0])
            check(rec['key']==key,'changed trajectories')
        else:
            start=cpu()
            groups,summary=make(r,more,banned,tree,a)
            rec=dict(i=i,counts=summary,cpu=cpu()-start,key=key)
            commit(dst,i,groups,rec)
        total.update(rec['counts'])
        print(i,dict(total),round(cpu()-t,3),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('archive','old','add','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,end=1024,depth=1).items():
        p.add_argument('--'+k,default=v,type=int)
    p.add_argument('--partial',action='store_true')
    run(p.parse_args())
