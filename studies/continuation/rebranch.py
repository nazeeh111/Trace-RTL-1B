"""Intervene on the next gate AND the last uses, then finish one path.

A branch sees no cost labels or witness. The behavior after the first
action is fixed. Store the raw program before pruning and the nominal
library cost after exact phase assignment. Failures receive no area.
"""
from prior_bank import (Path,torch,np,check,sha,Counter,population,reader,load,encode,
                        code as bank_code,resource,sqlite3,zlib,argparse,json,time,
                        hashlib,defaultdict)
from policybeam import State,propose,lookup,step,after,map_all,replay
from write_audit import verify
from live import close,Solution,observe

CAP=10
CANDIDATES=8


def code():
    return sha(Path(__file__).read_bytes()+Path(verify.__code__.co_filename).read_bytes()+
               bank_code().encode())


def interventions(p,prior,compatible):
    """Allocate slots before observing either outcome or supervision."""
    n=len(p.inputs)
    actions=lookup(n)[1]
    z,shared,full=prior[:,:3].T
    k=prior[:,4:]
    scores=z[:,None]+k
    # Never infer compatibility from a log probability. Masking before
    # softmax shifts the sentinel by a gate-dependent normalizer.
    alive=compatible.astype(bool,copy=True)
    check(alive.shape==k.shape,'wrong compatibility matrix')
    existing={0,p.mask,*p.inputs,*(x^p.mask for x in p.inputs)}
    for j,(a,b,g) in enumerate(actions):
        if step(a,b,g,p.inputs,p.mask) in existing:alive[j]=False
    use=np.array([0,1,1,2],np.float32)
    def order(s):
        ids=np.flatnonzero(alive)
        return ids[np.argsort(-s.ravel()[ids],kind='stable')]
    base=order(scores)
    # Include the most competitive non-greedy action under the two
    # independent priors, and a deliberately different retention budget.
    alternatives=[base[:2],order(full[:,None]+k)[:2],order(shared[:,None]+k)[:1],
                  order(scores+2.5*use)[:1],order(scores-2.5*use)[:1],
                  order((full-shared)[:,None]+.25*scores)[:1],base]
    ordered=dict.fromkeys(int(j) for candidates in alternatives for j in candidates)
    return list(ordered)[:CANDIDATES]


def commit(p,index):
    n=len(p.inputs)
    u,h=divmod(index,4)
    a,b,g=lookup(n)[1][u]
    x=step(a,b,g,p.inputs,p.mask)
    kept=after(n,a,b,h)
    return State(kept+(n,),tuple(p.inputs[k] for k in kept)+(x,),((a,b,g),),0.)


def decode(p,s):
    roots=close(s.values,p)
    if roots is None:return
    def key(v):return v if v<0 else 2*s.ids[v>>1]+(v&1)
    return Solution(s.ops,tuple(map(key,roots)))


def branch(rows,scores,model):
    stats=Counter(rows=len(rows))
    pending=[]
    output=[]
    _,mask=observe([(p.inputs,p) for p,*_ in rows])
    for j,((p,*_),prior) in enumerate(zip(rows,scores,strict=True)):
        opts=interventions(p,prior,mask[j,:,:,0])
        output.append([[i,None,None] for i in opts])
        pending.extend((j,l,commit(p,i)) for l,i in enumerate(opts))
        stats['empty']+=int(not opts)
    stats['branches']=len(pending)
    finished=[]
    for t in range(1,CAP+1):
        groups=defaultdict(list)
        for j,l,s in pending:
            p=rows[j][0]
            check(len(s.ops)==t,'trajectory step')
            a=decode(p,s)
            if a is not None:
                z=a.verify(p).prune(len(p.inputs)).verify(p)
                check(z.run(p)==a.run(p),'invalid pruning')
                verify(p,z)
                finished.append((j,l,a,z))
                stats.update(solved=1,short=int(t<=7),pruned=t-len(z.gates))
            elif len(s.ids)>1 and t<CAP:
                groups[len(s.ids)].append((j,l,s))
        pending=[]
        for n,group in sorted(groups.items()):
            for i in range(0,len(group),192):
                block=group[i:i+192]
                z,h,legal=model.score([(s.values,rows[j][0]) for j,l,s in block])
                stats['queries']+=len(block)
                for b,(j,l,s) in enumerate(block):
                    proposals=propose(s,rows[j][0],CAP-t,z[b],h[b],legal[b],1,stats)
                    for nxt in proposals:pending.append((j,l,nxt))
        if not pending:break
    if finished:
        mapped=map_all([(len(rows[j][0].inputs),z) for j,l,a,z in finished])
        for (j,l,a,z),record in zip(finished,mapped,strict=True):
            u=replay(rows[j][0],z,record)
            output[j][l][1:]=[[a.gates,a.roots],u]
    for trial in output:
        if not trial:continue
        values=[z[2] for z in trial if z[2] is not None]
        if not values:continue
        q=min(values)
        current=trial[0][2]
        stats.update(any=1,rescue=int(current is None),ties=values.count(q),
                     lower=int(current is not None and current>q),
                     price_gap=0 if current is None else current-q,oracle=q)
        successful=[item for item in trial if item[2]==q]
        stats['necessarily_retained']+=int(all(item[0]%4 for item in successful))
    return output,dict(stats)


def audit(rows,scores,records):
    """Independently replay all saved programs and reprice the survivors."""
    entries=[]
    _,mask=observe([(p.inputs,p) for p,*_ in rows])
    for j,((p,*_),prior,trial) in enumerate(zip(rows,scores,records,strict=True)):
        check([z[0] for z in trial]==interventions(p,prior,mask[j,:,:,0]),'intervention changed')
        for idx,program,value in trial:
            check((program is None)==(value is None),'censored pair')
            if program is None:continue
            gates,roots=program
            a=Solution(tuple(map(tuple,gates)),tuple(roots)).verify(p)
            check(1<=len(gates)<=CAP and a.gates[:1]==commit(p,idx).ops,'first action')
            z=a.prune(len(p.inputs)).verify(p)
            verify(p,z)
            entries.append((p,z,value))
    if entries:
        prices=map_all([(len(p.inputs),z) for p,z,v in entries])
        for (p,z,v),rec in zip(entries,prices,strict=True):
            check(v==replay(p,z,rec),'price mismatch')


def main(a):
    t=time.process_time()
    wt=time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check(0<=a.lane<a.lanes,'worker number')
    groups,source=population(a.data,a.oracle,a.limit)
    model,meta=load('joint',a.joint)
    cfg=encode(dict(source=source,compact=meta,version=code()))
    db=sqlite3.connect(a.out,timeout=120)
    db.executescript('''
    pragma journal_mode=WAL;
    create table if not exists config(spec blob primary key);
    create table if not exists paths(width int,pos int,prior text,data blob,digest text,
                    metrics blob,cpu real,wall real,primary key(width,pos));
    ''')
    db.execute('insert or ignore into config values (?)',(cfg,))
    check(db.execute('select spec from config').fetchall()==[(cfg,)],'version')
    db.commit()
    total=Counter()
    digest=hashlib.sha256(cfg)
    cost=elapsed=0.
    for ix,(n,i,rows,scores,stamp) in enumerate(reader(a.bank,groups,source)):
        if ix%a.lanes!=a.lane:continue
        saved=db.execute('select * from paths where width=? and pos=?',(n,i)).fetchone()
        if saved is None:
            check(not a.audit,'missing block')
            tick=time.process_time()
            sec=time.monotonic()
            out,metrics=branch(rows,scores,model)
            blob=zlib.compress(encode(out),3)
            stats=encode(metrics)
            saved=(n,i,stamp,blob,sha(blob+stats),stats,time.process_time()-tick,time.monotonic()-sec)
            db.execute('insert into paths values (?,?,?,?,?,?,?,?)',saved)
            db.commit()
        _,_,previous,data,checksum,stats,seconds,real=saved
        check(previous==stamp and sha(data+stats)==checksum,'invalid trace')
        if a.audit:audit(rows,scores,json.loads(zlib.decompress(data)))
        digest.update(checksum.encode())
        total.update(json.loads(stats))
        cost+=seconds
        elapsed+=real
        print(ix,n,total['rows'],total['branches'],total['lower'],total['rescue'],round(cost,3),flush=True)
        if ix==a.until:return
    db.close()
    print('finished',digest.hexdigest(),dict(total),cost,elapsed,time.process_time()-t,
          time.monotonic()-wt,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('data','oracle','bank','joint','out'):parser.add_argument(key,type=Path)
    for key,v in dict(limit=61976,lanes=1,lane=0,until=-1).items():
        parser.add_argument('--'+key,type=int,default=v)
    parser.add_argument('--audit',action='store_true')
    main(parser.parse_args())
