"""Construct matched gate comparisons by commuting independent DAG instructions.

Start at the exact search frontier including unused inputs. Visit states
with multiple compatible continuations without using their prices. At
each visit retain the full incidence of witnessed (gate, retirement) edges
on feasible programs. An edge may be compatible with both an excellent
and a poor outcome, even when the programs share no serial prefix.
"""
import bench  # establish the same import paths as the search
from action_data import checked,records,value
from teaching import (check,raw,sha,compact,invariant,contract,open_db,open_source,read_index,
    Tree,weights,file_sha,torch,Counter,defaultdict,freeze,BASE,task,splices,certify,
    json,Path,np,zlib,cpu,argparse,commit,resource)
from proposals import solution,graph,checked_source,verify_word
from circuits import Problem,Solution
from live import columns,moves,after,close
from contextlib import closing
from witness import shape
import experts,action_data

ARCHIVES={
 'fit':'119b85fc9e15a487dc1a6246ec6a65eeb2c09e0cf0032a7e5d4eaa65a1ae6cf3',
 'dev':'efad6988d5328775ade495a011001d59d0ff6a314850c65af8c3c9fa834051d6',
}


def code():
    return sha(Path(__file__).read_bytes()+(experts.code()+action_data.code()).encode())


def ready(n,w):
    uses=Counter(x>>1 for x in w.roots if x>=0)
    uses.update(x for op in w.gates for x in op[:2])
    result={}
    for t,(i,j,k) in enumerate(w.gates):
        if j>=n:continue
        h=int(uses[i]>1)+2*int(uses[j]>1)
        op=5*(i*(2*n-i-1)//2+j-i-1)+k
        check(moves(n)[op]==(i,j,k),'gate encoding')
        result.setdefault(4*op+h,t)
    return result


def first(q,w,edge,t):
    n=len(q.inputs)
    i,j,k=w.gates[t]
    h=edge%4
    live=after(n,i,j,h)
    y=columns(q.inputs,i,j,k,h,q.mask)
    remap={a:b for b,a in enumerate((*live,n+t))}
    ops=[]
    for r,(a,b,g) in enumerate(w.gates):
        if t==r:continue
        aa,bb=remap[a],remap[b]
        if aa>bb:
            aa,bb=bb,aa
            if g!=4:g=(g>>1)+2*(g&1)
        remap[r+n]=len(y)+len(ops)
        ops.append((aa,bb,g))
    roots=tuple(2*remap[v>>1]+v%2 if v>=0 else v for v in w.roots)
    u=Problem(y,q.allowed,q.mask)
    tail=Solution(tuple(ops),roots).verify(u)
    check(tail.run(u)==w.run(q),'noncommuting prefix')
    return u,tail


def programs(p,r,prices,stats):
    # The original plus one- and two-edit descendants. Only collapse
    # structurally identical solutions when the achieved price agrees.
    unique={}
    seq=[(r['program'],r['source'],0)]
    for a in r['actions']:
        seq.append((a['gate'],a['graph'],1))
        seq.extend((b['gate'],b['graph'],2) for b in a['children'])
    for item,key,depth in seq:
        w=solution(item)
        verify_word(p,w,p.inputs[:2])
        g=graph(len(p.inputs),w,4)
        check(key==(sha(g.binary()) if g is not None else None),'incorrect graph price link')
        area=value(prices,key)
        if area<0 or not w.gates:
            stats['late_or_empty']+=1
            continue
        k=shape(w,len(p.inputs)),area
        if k not in unique or depth<unique[k][2]:unique[k]=(w,area,depth)
    return list(unique.values())


def states(p,initial,width,depth):
    # Independent of all costs. Prioritize prefixes retaining the most
    # alternatives, then branches exposing the broadest support.
    layer=[(p,initial)]
    for t in range(depth+1):
        more={}
        for q,options in layer:
            n=len(q.inputs)
            if n>12 or n<2 or close(q.inputs,q) is not None:continue
            paths=[ready(n,w) for w,a,h in options]
            exposed=Counter(e for d in paths for e in d)
            check(all(paths),'empty legal continuation')
            if len(exposed)>1:
                yield t,q,options,paths
            if t==depth:continue
            for edge,m in sorted(exposed.items()):
                if m<2 or (n==12 and edge%4==3):continue
                choices=[]
                for (w,a,h),paths0 in zip(options,paths,strict=True):
                    if edge not in paths0:continue
                    u,z=first(q,w,edge,paths0[edge])
                    choices.append((z,a,h))
                check(len(choices)==m,'dropped edge')
                if close(u.inputs,u) is not None:continue
                check(all(z.gates for z,a,h in choices),'degenerate suffix')
                union=set(e for z,a,h in choices for e in ready(len(u.inputs),z))
                # Prefixes that merely reorder two independent gates can
                # reach identical columns. Do not double count such rows.
                key=(-m,-len(union),u.inputs)
                more.setdefault(key,(u,choices))
        layer=[more[k] for k in sorted(more)[:width]]
        if not layer:break


def cases(row,prices,banned,stats,a,audit):
    p=task((row['pins'],row['allowed']))[1]
    offers=programs(p,row,prices,stats)
    stats.update(questions=1,programs=len(offers))
    if len(offers)<2:return
    known=set()
    for t,q,opts,paths in states(p,offers,a.width,a.depth):
        n=len(q.inputs)
        sig=sha(raw([q.inputs,q.allowed]))
        if sig in known:continue
        known.add(sig)
        v,_=contract(q,q.inputs,False)
        check(v is not None,'empty represented subproblem')
        tag=invariant(n,v.allowed)
        if tag in banned:
            stats['guard']+=1
            continue
        incident=[]
        miss=None
        for (w,area,h),edges in zip(opts,paths,strict=True):
            loss=splices.errors(q,w)
            if audit:certify(q,w,loss)
            miss=loss if miss is None else np.minimum(miss,loss)
            check(all(loss[e//4]==0 for e in edges),'contradictory edge')
            incident.append([round(area,6),h,sorted(edges)])
        goals=sorted(set(e for d in paths for e in d))
        check(len(goals)>1 and miss.size==5*n*(n-1)//2,'vocabulary')
        example=[q.inputs,q.allowed,p.inputs[:2],t,min(len(w.gates) for w,_,_ in opts),0,goals]
        best=min(a for a,h,d in incident)
        good=set(e for a,h,d in incident if a==best for e in d)
        bad=set(e for a,h,d in incident if a>best for e in d)
        stats.update(states=1,root=int(t==0),audit=int(audit)*len(opts)*len(miss),
             distinct=int(bool(bad)),separable=int(bool(good-bad and bad-good)),
             choices=len(goals),ambiguous=len(good&bad),refuted=int(np.sum(miss>0)),
             operations=len(miss),depth2=int(all(h==2 for a,h,d in incident if a==best)))
        yield n,[example,incident,miss.tolist(),row['key'],tag,sig]


def setup(a):
    db,cfg=checked_source(a.archive)
    banned=read_index()
    with closing(db):
        for i,b in db.execute('select i,stats from data where i>=1024 order by i'):
            banned.update(json.loads(b)['guard'])
    idx=BASE/'policy.safetensors'
    header,weights0=weights(idx)
    tree=Tree(weights0['routing'],header['parameters']['experts'])
    check(1<=a.width<=8 and 0<=a.depth<=10,'expansion budget')
    config=dict(engine=code(),excluded=sha(raw(sorted(banned))),index=file_sha(idx),
             width=a.width,depth=a.depth,archives=ARCHIVES,limit=a.limit)
    return tree,banned,config


def make(a):
    freeze()
    start=cpu()
    tree,banned,config=setup(a)
    target=open_db(a.out,config)
    print('configuration',sha(raw(config)),len(banned),flush=True)
    counts=Counter()
    for fold,src in zip(('fit','dev'),(a.fit,a.dev),strict=True):
        data,h=checked(src,ARCHIVES[fold])
        check(h['fold']==fold and h['batch']==16,'source partition')
        with closing(data):
            items=iter(records(data,h,a.limit))
            size=a.limit or h['items']
            for j in range(0,size,16):
                i=j+(10000 if fold=='dev' else 0)
                rows=[next(items) for _ in range(min(16,size-j))]
                key=sha(raw([[r['key'],r,prices] for r,prices in rows]))
                done=target.execute('select stamp from audit where i=?',(i,)).fetchone()
                if done:
                    info=json.loads(done[0])
                    check(info['key']==key,'changed trace content')
                    counts.update(info['counts'])
                    continue
                group=defaultdict(list)
                stats=Counter()
                for k,(r,prices) in enumerate(rows):
                    for n,entry in cases(r,prices,banned,stats,a,j==k==0):
                        group[n].append(entry)
                parts=defaultdict(list)
                for n,es in sorted(group.items()):
                    for b in range(0,len(es),96):
                        block=es[b:b+96]
                        index=compact([z[0] for z in block],tree)
                        for expert,z in zip(index,block,strict=True):
                            parts[int(expert)//32,n].append([int(expert),z])
                commit(target,i,parts,dict(i=i,key=key,counts=stats))
                counts.update(stats)
                if j%128==0:print('step',fold,j,dict(counts),round(cpu()-start,3),flush=True)
            check(next(items,None) is None,'incomplete archive')
    target.close()
    print('complete',dict(counts),cpu()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','fit','dev','out'):cli.add_argument(name,type=Path)
    cli.add_argument('--limit',type=int,default=0)
    cli.add_argument('--width',type=int,default=3)
    cli.add_argument('--depth',type=int,default=6)
    make(cli.parse_args())
