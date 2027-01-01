"""Construct a program directly from an unordered set of Boolean functions.

The network predicts neither a pre-enumerated circuit index nor a fixed
recipe. Its predicted functions become intermediate construction goals.
This compiler assigns them computations, polarity and topological order,
then solves both output pins together. A failed construction abstains.

An exact check recovers a legal circuit from the true set, with the
instruction sequence hidden. For noisy predictions a bounded beam projects
the set to attainable gates. A two-step branch can temporarily make no
progress at all if its next operation realizes a missing goal.
"""
from construction import (sha,raw,check,np,cpu,resource,Counter,defaultdict,freeze,Path,
            argparse,json,Problem,Solution,portable,task,signed)
from specification import options,candidates,residual,parts,step
from circuits import open_source,obtain,solution,hidden
from material import open_db,metadata,targets
from dataclasses import dataclass
import construction
import itertools
import heapq


def code():return sha(Path(__file__).read_bytes()+construction.code().encode())


@dataclass(frozen=True)
class Partial:
    x:tuple
    ops:tuple=()
    score:tuple=()

    def push(self,v,g,score=()):
        return Partial(self.x+(v,),self.ops+(g,),score)


def close_pair(p,node,limit=10,cap=12):
    """Both final outputs may use any signed operand or a fresh gate.

    A final gate that is also consumed must already be a hidden wire,
    or an alias of a known operand. Two fresh roots can therefore be
    computed in parallel. Cross-product checks use the joint relation.
    """
    m=p.mask
    a,b,c,d=p.allowed
    x=node.x
    def literal():
        for r,v in options(x,m):yield v,r,None
        for v,g in candidates(x,m):
            yield v,2*len(x),g
            yield v^m,2*len(x)+1,g
    left=[];right=[]
    for v,r,g in literal():
        # Necessary projection tests only. Never infer independence.
        if ((a|c)&~v)|((b|d)&v)==m:left.append((v,r,g))
        if ((a|b)&~v)|((c|d)&v)==m:right.append((v,r,g))
    if not left or not right:return []
    rows=[]
    for u,first,ga in left:
        loose,tight=residual(p.allowed,u)
        care=loose^tight
        for v,second,gb in right:
            if (v^tight)&care:continue
            gates=node.ops
            if ga:gates+=(ga,)
            if gb and ga!=gb:
                gates+=(gb,)
                if ga:second+=2
            w=Solution(gates,(first,second)).prune(len(p.inputs))
            if len(w.gates)>limit:continue
            w.verify(p)
            rows.append(w)
            if len(rows)==cap:return rows
    return rows


def exact_set(p,functions,limit=10):
    """No teacher edges, gates, phases, roots or instruction order available."""
    pool={signed(v,p.mask) for v in functions}
    pool.difference_update({0,*[signed(x,p.mask) for x in p.inputs]})
    if len(pool)>limit:return []
    node=Partial(p.inputs)
    while pool:
        found=None
        for v,g in candidates(node.x,p.mask):
            tag=signed(v,p.mask)
            if tag in pool:
                found=(v,g,tag)
                break
        if found is None:return []
        v,g,tag=found
        node=node.push(v,g)
        pool.remove(tag)
    return close_pair(p,node,limit)


def metric(v,c,m,target):
    d=v^target
    disagree=d.bit_count()+2*(d&c).bit_count()
    return min(disagree,m.bit_count()+2*c.bit_count()-disagree)


def objectives(p,plans):
    out={}
    m=p.mask
    for v,c,h in plans:
        check(0<=v<=m and 0<=c<=m and 0<=h<=1024,'invalid hint')
        tag=signed(v,m)
        base=min(metric(x,c,m,tag) for x in (0,*p.inputs))
        if base and h>0:out[tag]=max(out.get(tag,(0,0,0)),(h,c,base))
    return [(v,*item) for v,item in sorted(out.items())]


def potential(v,m,targets):
    return tuple(h*max(0,b-metric(v,c,m,target))//b for target,h,c,b in targets)


def progress(score,previous):
    improved=tuple(max(a,b) for a,b in zip(score,previous,strict=True))
    return sum(improved)-sum(previous),improved


def moves(p,node,reward,counts):
    m=p.mask
    for v,g in candidates(node.x,m):
        counts['edges']+=1
        yield v,g,*progress(reward(v),node.score)


def bridge(p,node,targets,counts):
    # An unstated intermediate can decompose a predicted signal. At
    # least one gate of the pair must be new. Only the second is a
    # target. Search on signed functions rather than integer identifiers.
    m=p.mask
    wanted={target for j,(target,h,c,b) in enumerate(targets) if node.score[j]<h}
    if not wanted:return
    j=len(node.x)
    for v,g in candidates(node.x,m):
        x=node.x+(v,)
        counts['bridge_roots']+=1
        for i,k in itertools.product(range(j),range(5)):
            counts['bridge_pairs']+=1
            y=step(i,j,k,x,m)
            if signed(y,m) in wanted:
                yield v,g,y,(i,j,k)


def projected(p,plans,*,width=3,horizon=9,bridges=True,cap=12):
    """Small bounded projection from noisy functions to a realizable DAG.

    Returns only fully interpreted circuits. The procedure never rules
    out a legal circuit on the basis of a model prediction.
    """
    check(1<=width<=64 and 1<=horizon<=10 and 1<=cap<=1024,'budget')
    levels=defaultdict(list)
    known=objectives(p,plans)
    levels[0]=[(0,0,(),Partial(p.inputs,(),(0,)*len(known)))]
    reward={}
    answers={}
    counts=Counter()
    m=p.mask
    def score(v):
        key=signed(v,m)
        if key not in reward:reward[key]=potential(key,m,known)
        return reward[key]
    def add(node):
        d=len(node.ops)
        cost=sum(3 if op[2]!=4 else 6 for op in node.ops)
        record=(-sum(node.score),cost,node.ops,node)
        levels[d].append(record)
    for d in range(horizon+1):
        if not levels[d]:continue
        seen=set()
        for _,_,_,node in sorted(levels.pop(d),key=lambda v:v[:3]):
            key=tuple(sorted(signed(x,m) for x in node.x))
            if key in seen:continue
            seen.add(key)
            counts['expanded']+=1
            for w in close_pair(p,node,10,cap):
                answers.setdefault(w,len(answers))
            if len(answers)>=cap:break
            if d<horizon and known:
                advanced=False
                for v,g,delta,q in moves(p,node,score,counts):
                    if delta>0:
                        advanced=True
                        add(node.push(v,g,q))
                if not advanced and bridges and d+2<=horizon:
                    for v,g,y,k in bridge(p,node,known,counts):
                        counts['bridges']+=1
                        first=progress(score(v),node.score)[1]
                        second=progress(score(y),first)[1]
                        add(node.push(v,g,first).push(y,k,second))
            if len(seen)>=width:break
        if len(answers)>=cap:break
    counts['scored']=len(reward)
    counts['completed']=len(answers)
    counts['goals']=len(known)
    return list(answers)[:cap],dict(counts)


def unit(a):
    freeze()
    t=cpu()
    total=Counter()
    db=open_db(a.input)
    cfg=metadata(db)
    for i in range(0,min(a.stop,cfg['stop']),8):
        group=obtain(db,i)
        check(group,'missing group')
        for row in group['rows']:
            key,root,stage,x,y,items=row
            if stage and not a.all:continue
            p=task([x,y])[1]
            for prog,labels,*_ in items:
                w=solution(prog)
                check(w.verify(p)==w and raw(hidden(p,w))==raw(labels),'hidden record')
                signals=[p.mask^v for v,c in reversed(labels)]
                choices=exact_set(p,signals)
                total.update(queries=1,distinct=len(set(choices)),found=int(bool(choices)))
                if not choices:raise ValueError('lossless roundtrip '+key)
                check(all(v.verify(p)==v and len(v.gates)<=10 for v in choices),'bad solution')
                total.update(equal=int(w in choices),
                             no_more=int(min(len(v.gates) for v in choices)<=len(w.gates)))
                if total['queries']%23==1:
                    plans=[(v,c,1024) for v,c in labels]
                    group,stats=projected(p,plans,width=2)
                    total.update(projected=1,completed=int(bool(group)),expansions=stats['expanded'])
                    check(all(z.verify(p)==z for z in group),'bad projection')
        print(i,dict(total),round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)
    check(total['queries'] and total['found']==total['queries'],'empty cohort')
    print('roundtrip',sha(raw(total)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--stop',type=int,default=40)
    parser.add_argument('--all',action='store_true')
    unit(parser.parse_args())
