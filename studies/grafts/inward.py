"""A word generator that starts at both ends of the repeated cell.

The readout model writes the last gate(s). Compute their joint inverse
image, retaining the scalar choices from the same branch for all four
input pairs. A second network works forward inside the residual, where
any two of three pins may be deferred to the exact interpolator in turn.
A pure analytic arm receives the same seed and same revision operator.
"""
from rebind import (Path,raw,sha,read,cpu,time,np,require,replace)
from rebind import (Demand,scalar,variable,parts,semantic,expense,terms,table,
      Counter,material,space,inspect,composition,library,reference,argparse,
      restore,resource,db_open,json,fetch,validate,outcome,zlib,stamp,gc,torch,
      Extended,code as ancestor)
from complete_pair import Ask,pack,controls,reduce_problem,basis,Generator
from commission import worker,all_codes,arm,processor,complete,verify,measure,sources,rtl
from archive import PATHS
from program import GATES,transitions
from symbols import flip
from dataclasses import dataclass


def code():return sha(Path(__file__).read_bytes()+ancestor().encode())


@dataclass(frozen=True)
class Residual(Demand):
    prefix:tuple
    initial:tuple

    def close(self,leaves):
        cols=list(leaves)
        full=basis(self.rel.m)[0]
        for item,bit in reversed(self.prefix):
            g=GATES[item]
            cols[g.out]=g.emit(cols+[variable(0),variable(1),scalar(bit)],full)
        return inspect(self.rel,self.law,space()[self.decoder],tuple(cols),self.phase)

    def legal(self,xs):
        return all((v>>((xs[0]>>j&1)+2*(xs[1]>>j&1)+4*(xs[2]>>j&1)))&1
                    for j,v in enumerate(self.rows))


def invert_path(task,j,path):
    row,_,allow=task.run([j],[path])
    if row[0,0]<0:return
    row=row[0]
    r=task.rel
    words=tuple(map(int,row[19::2]))
    phase=tuple(t&7 for t in words)
    ids=tuple(map(int,r.indices))
    rows=tuple((int(allow[0,i,phase[i]])>>(8*b))&255 for i in ids for b in range(4))
    prefix=[]
    matrix=transitions()[0]
    for t,cmd in enumerate(path):
        ctrl=pack((words[i]>>(3+t))&1 for i in ids)
        rows=tuple(int(matrix[cmd,(ctrl>>(i//4))&1,i&3,v]) for i,v in enumerate(rows))
        require(all(rows),'preimage empty')
        prefix.append((int(cmd),ctrl))
    leaves=tuple(task.lib.lower(tuple((int(row[18+2*i])>>(4*t))&15 for i in ids),
                                 r.m) for t in range(3))
    obj=Residual(r,task.encoding,j,2,phase,rows,tuple(prefix),leaves)
    require(obj.legal([table(x,r.m) for x in leaves]),'seed violates inverse image')
    require(obj.close(leaves)==task.lower(j,path,row),'prefix round trip')
    return obj


def ask(ctx,actions,cap=18,inputs=8,unroll=True):
    targets=[]
    for i,(k,j,cmd,score) in enumerate(actions):
        data=invert_path(ctx.tasks[k],j,PATHS[cmd] if unroll else ())
        if data:targets.append((i,data))
    queries={}
    instances=[]
    used=set()
    for order in ('responses','direct','inverse','table'):
        for pin in (2,0,1):
            for i,data in targets:
                d=replace(data,omitted=pin)
                wanted=d.obligations()
                pool=list(controls(d,wanted,order))
                p=reduce_problem(wanted,pool,inputs)
                if not p:continue
                q=Ask(d,*p,order,i)
                key=i,pin,q.atoms,q.id
                if key in used or (len(queries)==cap and q.id not in queries):continue
                instances.append(q)
                used.add(key)
                queries[q.id]=q.task
        if len(queries)>=cap:break
    return targets,queries,instances


def combinations(d,pair,lib):
    """Supply two leaves and synthesize the third under their *joint* constraints."""
    for t,meta in terms(d,pair,lib):
        v=list(pair)
        v.insert(d.omitted,t)
        yield tuple(v),meta


def relax(d,leaves,lib,steps=3):
    log=[]
    for _ in range(steps):
        choice=None
        cheapest=expense(leaves)
        for c in range(3):
            sub=replace(d,omitted=c)
            pair=tuple(k for i,k in enumerate(leaves) if i!=c)
            for out,stats in combinations(sub,pair,lib):
                v=expense(out)
                if v<cheapest:
                    choice=out,dict(stats,price=v,pin=c)
                    cheapest=v
        if choice is None:break
        leaves,note=choice
        log.append(note)
    return leaves,log


def nonlinear(xs):
    return {g for x in xs for g in parts(x) if g[0] in ('and','or','mux','xor')}


def menus(targets,instances,answers,lib):
    # A strict test of attribution. Count only generated nonlinear gates
    # absent from the corresponding exact seed, even if a generated literal
    # is useful. Also test the same relaxation without the learned pair.
    for i,d in targets:
        x=d.initial
        yield 'original',i,d,x,dict(retained=0)
        y,info=relax(d,x,lib)
        yield 'polish_seed',i,d,y,dict(retained=0,steps=info)
    used=set()
    for j,q in enumerate(instances):
        d=q.demand
        for k,c in enumerate(answers[q.id]['candidates']):
            pair=material(q.atoms,c,d.rel.m)
            key=q.origin,d.omitted,pair
            if key in used:continue
            used.add(key)
            solutions=list(combinations(d,pair,lib))
            if not solutions:continue
            x,info=min(solutions,key=lambda r:expense(r[0]))
            y,log=relax(d,x,lib)
            learned=nonlinear(pair)-nonlinear(d.initial)
            record=dict(request=q.id,instance=j,rank=k,code=sha(raw(c)),pin=d.omitted,cover=info,
                        generated=len(learned))
            for label,v,a in [('inside',x,[]),('refine',y,log)]:
                remaining=len(learned&nonlinear(v))
                note=dict(record,retained=remaining,steps=a)
                yield label,q.origin,d,v,note


def propose(targets,instances,answers,w,lib,tree):
    nominated={}
    stats=Counter()
    seen={}
    anchor=set()
    for name,i,d,t,meta in menus(targets,instances,answers,lib):
        key=(i,t)
        if key not in seen:
            b=d.close(t)
            seen[key]=b,composition(b,w),b.graph(w,tree).score()
        cell,price,nodes=seen[key]
        stats[name]+=1
        if name in ('original','polish_seed'):anchor.add(cell.cols)
        seq=[name]
        if name=='refine' and meta['retained'] and cell.cols not in anchor:
            seq.append('novel')
            stats['novel']+=1
        for k in seq:
            for tag,rank in ((k,price),(k+'_small',nodes)):
                if tag in nominated and nominated[tag][0]<=rank:continue
                note=dict(meta,command=i,law=d.law,decoder=d.decoder,cost=price,score=nodes,
                          identity=sha(raw([cell.cols,cell.initial,cell.enable,cell.terminal])))
                nominated[tag]=(rank,(cell,note))
    stats['mapped_options']=len(seen)
    return {k:v for k,(_,v) in nominated.items()},dict(stats)



def test(a):
    lib=library()
    db=read(a.book)
    rng=np.random.default_rng(935)
    z=Counter()
    begin=cpu()
    torch.set_num_threads(1)
    for i in range(a.start,a.end):
        rec=db['parts']['train'][i]
        u=restore(rec)
        w=rec['width']
        ctx=Extended.make(u,w,lib)
        actions=ctx.proposed('common',3159,6)
        for j in rng.choice(3,size=2,replace=False):
            task=ctx.tasks[int(j)]
            ids=task.eligible()
            for k in range(8):
                path=tuple(map(int,rng.integers(len(GATES),size=1+k%3)))
                v=invert_path(task,int(rng.choice(ids)),path)
                z['tests']+=1
                if v:z['feasible']+=1
        seeds,batch,qs=ask(ctx,actions)
        z.update(contexts=len(qs),queries=len(batch),seeds=len(seeds))
        for name,label,d,cols,record in menus(seeds,qs,{k:dict(candidates=[]) for k in batch},lib):
            g=d.close(cols)
            mgr,response=reference(u,w)
            require(mgr.load(g.graph(w,'bk'))==response,'whole-word BDD')
            z.update(proved=1)
        print(i,dict(z),round(cpu()-begin,4),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    for k,v in dict(start=1472,end=1488).items():p.add_argument('--'+k,type=int,default=v)
    test(p.parse_args())
