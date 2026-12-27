"""Stream and check a complete ledger of first-action interventions.

The ledger fixes one domain per example, every action ID, every unpruned
instruction sequence, final output literals and repriced cell charge.
Failed continuations have neither an implementation nor a price.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'continuation'))
from feedback_bank import (torch,check,np,reader,encode,code as feedback,saved,Counter,
          population,json,hashlib,sha,sqlite3,zlib,argparse,time,validate)
from live import Solution,Problem,moves,observe
from write_audit import verify
from phase import map_all,replay,code as pricing
from rebranch import CAP,CANDIDATES,interventions
from package import sha as file_sha
import gzip


def export(destination,paths,blocks=0):
    data,oracle,cache,ledger=paths
    groups,spec=population(data,oracle,61976)
    db=sqlite3.connect('file:'+str(ledger.resolve())+'?mode=ro',uri=True)
    settings=json.loads(db.execute('select config from settings').fetchone()[0])
    check(settings['code']==feedback() and settings['source']==spec,'different training population')
    cost=wall=0.
    nstates=0
    temporary=destination.with_suffix('.partial')
    with temporary.open('wb') as target,gzip.GzipFile(fileobj=target,mode='wb',filename='',mtime=0,
                                                        compresslevel=5) as out:
        header=dict(version=1,source=settings,pricing=pricing(),prefix=blocks)
        out.write(encode(header)+b'\n')
        for j,(n,pos,rows,scores,tag) in enumerate(reader(cache,groups,spec)):
            if blocks and j>=blocks:break
            row=db.execute('select * from records where width=? and pos=?',(n,pos)).fetchone()
            check(row,'missing intervention block')
            _,_,stamp,f,c,body,metrics,h,u,v=saved(row)
            check(stamp==tag,'inference changed')
            records=validate(body,metrics,rows)
            _,ok=observe([(q.inputs,q) for q,*_ in rows])
            stored=np.frombuffer(zlib.decompress(c),'<i4').reshape(len(rows),CANDIDATES)
            entries=[]
            for idx,((p,val,d,target,key,root,parent,t),actions) in enumerate(zip(rows,records,strict=True)):
                ids=[a[0] for a in actions]
                check(ids==interventions(p,scores[idx],ok[idx,:,:,0]) and
                      ids==stored[idx][stored[idx]>=0].tolist(),'incorrect intervened actions')
                entries.append([key,root,parent,t,val,d,target,p.inputs,p.allowed,p.mask,actions])
            out.write(encode([n,pos,h,u,v,entries])+b'\n')
            cost+=u
            wall+=v
            nstates+=len(rows)
    db.close()
    check((blocks and nstates>0) or nstates==spec['n'],'coverage')
    temporary.replace(destination)
    print('ledger',file_sha(destination),nstates,cost,wall,flush=True)


def first(a,p,key):
    """Validate gate and *liveness*. Released wires cannot reappear."""
    n=len(p.inputs)
    op,h=divmod(key,4)
    check(0<=op<len(moves(n)) and 1<=len(a.gates)<=CAP,'first action or length')
    gate=moves(n)[op]
    check(gate==a.gates[0],'different first gate')
    x,y,k=gate
    drop={r for bit,r in enumerate((x,y)) if not (h>>bit)&1}
    reads={r>>1 for r in a.roots if r>=0}
    reads.update(s for i,j,_ in a.gates[1:] for s in (i,j))
    check(not drop.intersection(reads),'read after last use')
    return n-1+h.bit_count()


def summarize(rows):
    stats=Counter()
    work=[]
    problems=[]
    for key,root,parent,t,val,d,target,inputs,allowed,mask,records in rows:
        p=Problem(tuple(inputs),tuple(allowed),mask)
        problems.append((p.inputs,p))
    _,compat=observe(problems)
    for r,(entry,(_,p)) in enumerate(zip(rows,problems,strict=True)):
        key,root,parent,t,val,d,target,inputs,allowed,mask,records=entry
        ids=[v[0] for v in records]
        check(1<=len(records)<=CANDIDATES and len(set(ids))==len(ids),'menu')
        live=compat[r,:,:,0].reshape(-1)
        check(all(0<=a<len(live) and live[a]==1 for a in ids+target),'incompatible retirement')
        n=len(inputs)
        stats.update(states=1,root=int(t==0),actions=len(ids),listed_teacher=int(bool(set(ids)&set(target))))
        costs=[]
        for i,(k,raw,units) in enumerate(records):
            check((raw is None)==(units is None),'missing branch')
            if raw is None:
                stats['censored']+=1
                continue
            check(type(units) is int and 0<=units<255,'invalid price')
            gates,roots=raw
            a=Solution(tuple(map(tuple,gates)),tuple(roots))
            width=first(a,p,k)
            a.verify(p)
            z=a.prune(n).verify(p)
            check(z.run(p)==a.run(p),'terminal pruning')
            verify(p,z)
            costs.append((units,width,i,k,len(z.gates),len(a.gates)))
            work.append((p,z,units))
            stats.update(solved=1,pruned=int(len(a.gates)>len(z.gates)),executed=len(a.gates),
                         increasing=int(width>n))
        if not costs:continue
        q=min(costs)[0]
        winners=[x for x in costs if x[0]==q]
        stats.update(available=1,oracle_charge=q,
                     needs_retention=int(all(v[1]>=n for v in winners)),
                     needs_growth=int(all(v[1]>n for v in winners)),
                     unlisted_teacher=int(all(v[3] not in target for v in winners)),
                     longer=int(min(v[4] for v in winners)>min(v[4] for v in costs)))
        if costs[0][2]:
            stats['rescue']+=1
            continue
        baseline,width,*_=costs[0]
        stats.update(direct=1,lower=int(q<baseline),direct_charge=baseline,
                     oracle_gain=baseline-q,
                     needs_wider=int(all(v[1]>width for v in winners)),
                     needs_more_steps=int(all(v[5]>costs[0][5] for v in winners)))
    if work:
        prices=map_all([(len(p.inputs),a) for p,a,u in work])
        for rec,(p,a,u) in zip(prices,work,strict=True):
            check(replay(p,a,rec)==u,'incorrect phase cost')
    return stats


def validate_bundle(file,test=False):
    counts=[Counter(),Counter()]
    parents=[set(),set()]
    source=hashlib.sha256()
    digests=hashlib.sha256()
    by_width=Counter()
    keys=set()
    cost=wall=0.
    with gzip.open(file,'rb') as stream:
        header=json.loads(next(stream))
        meta=header['source']
        cfg=meta['source']
        check(header['pricing']==pricing() and meta['code']==feedback() and header['version']==1,'method')
        for j,line in enumerate(stream):
            n,pos,h,u,v,entries=json.loads(line)
            check(pos==by_width[n] and 1<=len(entries)<=512 and u>=0 and v>=0,'row order')
            digests.update(h.encode())
            cost+=u
            wall+=v
            by_width[n]+=len(entries)
            for key,root,parent,t,val,d,target,inputs,allowed,mask,records in entries:
                check(len(inputs)==n and key not in keys and
                      val==int(int(sha(('outer-partition-'+str(parent)).encode())[:8],16)%10==3),'split')
                keys.add(key)
                parents[val].add(parent)
            for q in range(2):
                rows=[e for e in entries if e[4]==q]
                if rows:counts[q].update(summarize(rows))
            if test and j==0:tamper(entries)
            if j%10==0:print('checked',j,len(keys),sum(c['solved'] for c in counts),flush=True)
    num=sum(r['states'] for r in counts)
    check(not parents[0].intersection(parents[1]) and num==len(keys),'overlap')
    if not header['prefix']:
        check(num==cfg['n'] and list(map(len,parents))==cfg['parents'],'missing states')
    else:check(j+1==header['prefix'],'missing blocks')
    return dict(counts=counts,by_width=dict(by_width),corpus=digests.hexdigest(),config=header,
                seconds=wall,cpu=cost,parents=list(map(len,parents)),sha=file_sha(file),
                version=sha(Path(__file__).read_bytes()))


def tamper(rows):
    import copy
    def change(k):
        e=copy.deepcopy(next(r for r in rows if any(x[1] is not None for x in r[-1])))
        action=next(x for x in e[-1] if x[1] is not None)
        if k=='cost':action[2]+=1
        elif k=='decision':action[0]=action[0]+20*len(e[7])**2
        elif k=='root':action[1][1][0]=999
        elif k=='censor':action[1]=None
        try:summarize([e])
        except (ValueError,ArithmeticError):return
        raise AssertionError('accepted edited row '+k)
    for mode in ('cost','decision','root','censor'):change(mode)
    p=Problem((10,12),(3,4,8,0),15)
    try:first(Solution(((0,1,0),),(0,4)),p,0)
    except ValueError:pass
    else:raise AssertionError('retired operand reused')


def main():
    tick=time.process_time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('ledger',type=Path)
    p.add_argument('results',type=Path)
    p.add_argument('--build',nargs=4,type=Path)
    p.add_argument('--blocks',type=int,default=0)
    p.add_argument('--test',action='store_true')
    a=p.parse_args()
    if a.build:export(a.ledger,a.build,a.blocks)
    result=validate_bundle(a.ledger,a.test)
    if a.build:a.results.write_bytes(encode(result)+b'\n')
    check(json.loads(a.results.read_bytes())==json.loads(encode(result)),'different results')
    print('passed',result['sha'],result['counts'],time.process_time()-tick)


if __name__=='__main__':main()
