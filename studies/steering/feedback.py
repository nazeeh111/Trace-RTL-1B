"""Train only from complete, proved remaps of training-side bus programs.

A trie node compares implementations with an identical committed prefix.
The successor target for each observed move is the best continuation
actually measured under it. These are empirical upper bounds. Unseen
branches get no invented price. Teacher regularization covers every move.
"""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import math
import random
from tablegen import restore as rebuild,read,raw,sha,check
from collect_bus import cfg,fetch,open_db,seeds
from rival import settings
from factors import expand,normalized,signature,np
from routing import emit,verify
from oracle import db_open,lookup,plans
from rival import controls


def code():
    return sha(Path(__file__).read_bytes()+signature().encode()+
        b''.join(Path(__file__).with_name(x).read_bytes() for x in ('collect_bus.py','rival.py','oracle.py')))


def database(path,config):
    db=open_db(path)
    check(db.execute('select content from setup where idx=0').fetchone()==(raw(config),),'cache mismatch')
    return db


def canonical(runs):
    return sha(raw({k:[v['plan'],v['graph'],v['mapped'],v['size'],v['depth']] for k,v in runs.items()}))


def implementations(t,record,table,extra=None,oracle=None):
    item=fetch(table,record)
    check(item is not None,'need measurement for '+record['hash'])
    result=item['impl'].copy()
    expected=seeds(t)
    if extra:
        item2=fetch(extra,record)
        check(item2 is not None,'need search result for '+record['hash'])
        check(not result.keys()&item2['impl'].keys(),'method collision')
        expected.update(controls(t,plans(lookup(oracle,record))))
        result.update(item2['impl'])
    check(raw(expected)==raw({k:v['plan'] for k,v in result.items()}),'policy mismatch')
    seen={}
    for k,r in result.items():
        a,s,h=r['mapped']
        check(0<a<1e7 and -100<s<=2 and len(h)==64 and r['size']>0 and r['depth']>0,'measurement')
        check(seen.setdefault(r['graph'],r['mapped'])==r['mapped'],'inconsistent remap')
    return result


def validate_graphs(t,entries):
    for key,r in entries.items():
        net=verify(t,emit(t,r['plan']))
        check(sha(net.binary())==r['graph'] and tuple(net.score())==(r['size'],r['depth']),'graph identity')


def objective(area,slack):
    # Timing-feasible estimates always precede misses. Penalize the
    # magnitude of negative slack within the infeasible group.
    return math.log1p(area/.266)+(20-slack if slack<0 else 0)


def deposit(rows,entries,groups,tally,root=True):
    """Expand once per observed state, not once per trajectory."""
    if len(rows)==1:
        check(all(not plan for plan,_ in entries),'schedule too long')
        return
    opts=expand(rows)
    support=defaultdict(list)
    for plan,op in entries:
        j=opts.moves.index(plan[0])
        support[j].append((plan[1:],op))
    n=len(rows).bit_length()-1
    # Reconstruct the actual additive price all the way to the terminal.
    prices=np.full((len(opts.moves),3),np.inf,np.float32)
    costs={}
    for j,records in support.items():
        if len(opts.children[j])==1:
            check(all(not p for p,d in records),'extra step')
            for p,d in records:costs[d[0]]=opts.x[j,0]
        else:
            below=deposit(opts.children[j],records,groups,tally,False)
            for k,v in below.items():costs[k]=opts.x[j,0]+v
        prices[j,0]=min(op[1] for p,op in records)
        prices[j,1]=math.log1p(min(float(costs[op[0]]) for p,op in records))
        prices[j,2]=min(op[2] for p,op in records)
    if len(support)>1:
        check(np.array_equal(np.isfinite(prices).sum(0),[len(support)]*3),'credit')
        # Scores in column zero are measured. Column one omits all
        # physical feedback. Column two retains the same permuted labels
        # at every node of a given trajectory.
        groups[n].append((opts.x,prices,float(root)))
        tally.update(contexts=1,roots=int(root),branches=len(support),opportunities=len(opts.moves))
        vals=prices[:,0]
        cost=prices[:,1]
        best=min(vals)
        cheap=vals[cost==min(cost)].min()
        tally['inverted']+=int(cheap>best+1e-6)
        tally['equal']+=int(np.ptp(vals[np.isfinite(vals)])<=1e-6)
    return costs


def load(book,source,part,count,extra=None,search=None,check_all=False):
    check(part in ('train','selection') and 0<count<=len(book['parts'][part]),'part or count')
    table=database(source,cfg(book))
    rivals=database(extra,settings(book)) if extra else None
    oracle=db_open(search,book) if extra else None
    digest=hashlib.sha256()
    groups=defaultdict(list)
    stats=Counter()
    for rec in book['parts'][part][:count]:
        t=rebuild(rec)
        entries=implementations(t,rec,table,rivals,oracle)
        if check_all:validate_graphs(t,entries)
        digest.update((rec['hash']+canonical(entries)).encode())
        unique={}
        for k,r in sorted(entries.items()):
            a,s,h=r['mapped']
            plan=tuple(map(tuple,r['plan']))
            unique[plan]=(k,objective(a,s))
        values=[score for k,score in unique.values()]
        random.Random('credit-v1/'+rec['hash']).shuffle(values)
        paths=[(p,(k,score,q)) for (p,(k,score)),q in zip(unique.items(),values,strict=True)]
        costs=deposit(t.data,paths,groups,stats)
        check(len(costs)==len(paths),'incomplete programs')
        stats.update(cases=1,programs=len(paths),late=sum(s>=20 for s in values))
    bank={}
    for k in sorted(groups):
        x,y,z=zip(*groups[k])
        bank[k]=(normalized(np.stack(x)),np.stack(y),np.asarray(z,np.float32))
    check(stats['roots']<=stats['cases'],'root count')
    for db in (table,rivals,oracle):
        if db:db.close()
    return bank,dict(version=code(),digest=digest.hexdigest(),part=part,extended=bool(extra),stats=dict(stats))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('source',type=Path)
    p.add_argument('--extra',type=Path)
    p.add_argument('--search',type=Path)
    p.add_argument('--part',default='train')
    p.add_argument('--count',type=int,required=True)
    a=p.parse_args()
    print(load(read(a.book),a.source,a.part,a.count,a.extra,a.search,True)[1])
