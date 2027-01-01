"""Decode a sparse policy over circuit DAGs, merging commuted instructions.

Canonicalization preserves the input number, gate polarity, operation,
last uses and wire value. It does not merge arbitrary equal truth tables.
Model probabilities are accumulated only over schedules actually explored.
A maximum over the same schedules is a distinct search control.
"""
from credit import (BASE,Counter,defaultdict,check,raw,sha,cpu,Path,Problem,Solution,
        np,torch,freeze,file_sha,moves,after,columns,json,argparse)
from policybeam import State,finish,supports,propose
from proposals import model,accelerated
from delta_chain import attach,V4,PARENT
from continued import attach as continue_v4
from specification import step
import math,delta_chain,policybeam


def code():
    return sha(Path(__file__).read_bytes()+(delta_chain.code()+policybeam.code()).encode())


def decoder(parts,kind,*,v4=PARENT,update=None,expected=None,capacity=128,scale=1.,shift=False):
    check(kind in ('off','permuted','v3','v4','v5'),'model kind')
    writer=model(parts,kind if kind in ('off','permuted') else 'current',capacity)
    if kind=='v5':
        check(update is not None and expected,'no frozen child')
        return attach(writer,update,expected,v4,scale,shift)
    check(update is None and not expected and not shift and scale==1.,'unexpected child')
    if kind=='v4':continue_v4(writer,v4,expected=V4)
    return writer


def ordered(i,j,k):
    if i<j:return i,j,k
    check(i!=j,'self gate')
    return j,i,k if k==4 else 2*(k&1)+(k>>1)


def canonical(item,n):
    # Sort by topological level, then by renumbered signed operation.
    # A state with discarded operands is allowed to consume earlier
    # results indirectly. Label every computed gate, not only the live ones.
    remap=list(range(n))
    levels=[0]*n
    order=defaultdict(list)
    for old,(a,b,k) in enumerate(item.ops,n):
        level=1+max(levels[a],levels[b])
        levels.append(level)
        order[level].append((old,a,b,k))
        remap.append(-1)
    ops=[]
    for t in range(1,len(order)+1):
        todo=sorted((ordered(remap[a],remap[b],k),idx) for idx,a,b,k in order[t])
        for gate,old in todo:
            check(gate[0]>=0,'predecessor missing')
            remap[old]=n+len(ops)
            ops.append(gate)
    pairs=sorted((remap[i],x) for i,x in zip(item.ids,item.values,strict=True))
    ids=tuple(v[0] for v in pairs)
    values=tuple(v[1] for v in pairs)
    return State(ids,values,tuple(ops),item.score)


def audit(p,item):
    tape=list(p.inputs)
    for a,b,k in item.ops:
        check(0<=a<b<len(tape) and 0<=k<=4,'illegal gate')
        tape.append(step(a,b,k,tape,p.mask))
    check(tuple(tape[i] for i in item.ids)==item.values and
          tuple(sorted(set(item.ids)))==item.ids,'different live wires')
    reach=set(item.ids)
    for j in reversed(range(len(item.ops))):
        check(j+len(p.inputs) in reach,'dead intermediate')
        reach.update(item.ops[j][:2])
    check(canonical(item,len(p.inputs))==item,'not canonical')


def combine(old,new,mode):
    if old is None:return new
    if mode=='max':return max(old,new)
    check(mode=='mass','aggregation')
    return float(np.logaddexp(old,new))


def pack(states,child,p,mode,tally,verify):
    item=canonical(child,len(p.inputs))
    if verify:audit(p,item)
    key=item.ids,item.ops
    if key in states:
        score,values,count=states[key]
        check(values==item.values,'ambiguous canonicalization')
        tally.update(commutations=1)
        states[key]=combine(score,item.score,mode),values,count+1
    else:states[key]=item.score,item.values,1


def initial(requests,width,scope,stats):
    indices=defaultdict(list)
    for i,(p,k) in enumerate(requests):
        n=len(p.inputs)
        check(2<=n<=10 and 0<=k<=10 and 0<p.mask.bit_length()<=256,'question dimensions')
        indices[n].append(i)
    out=[[] for q in requests]
    for n,ids in indices.items():
        roots=[tuple(range(n))]
        slices=supports([(requests[i][0].inputs,requests[i][0]) for i in ids]) if scope!='all' else None
        for j,i in enumerate(ids):
            p,k=requests[i]
            proposals=list(roots if scope!='minimum' else [])
            if slices is not None:proposals.extend(slices[j])
            # Distinct interpretations of a common starting relation receive
            # an equal prior. Include the original supports in both treatments.
            use=list(dict.fromkeys(row for row in proposals if len(row)<=k+2))[:width]
            stats['starts']+=len(use)
            for row in use:
                out[i].append(State(row,tuple(p.inputs[r] for r in row),(),-math.log(len(use))))
    return out


def build(requests,actor,width=6,mode='mass',scope='all',extra=2,verify=False):
    check(1<=len(requests)<=512 and 1<=width<=24 and mode in ('mass','max') and
        scope in ('all','minimum','both') and 0<=extra<=10,'decoder budget')
    begin=cpu()
    stats=Counter(queries=len(requests))
    layer=initial(requests,width,scope,stats)
    labels=[{} for _ in requests]
    counters=[0]*len(requests)
    for t in range(1+max(k for p,k in requests)):
        groups=defaultdict(list)
        for j,(states,(p,limit)) in enumerate(zip(layer,requests,strict=True)):
            follow=[]
            for x in states:
                w=finish(p,x.ids,x.values,x.ops)
                if w is not None:
                    check(w==w.verify(p)==w.prune(len(p.inputs)) and len(w.gates)<=limit,'terminal')
                    labels[j][w]=combine(labels[j].get(w),x.score,mode)
                    stats['terminals']+=1
                elif len(x.ids)>=2:follow.append(x)
            if t>=limit or (labels[j] and t>=min(len(w.gates) for w in labels[j])+extra):continue
            for x in follow:groups[len(x.ids)].append((j,p,limit-t,x))
        if not groups:break
        pending=[{} for _ in requests]
        for n,rows in sorted(groups.items()):
            for k in range(0,len(rows),96):
                block=rows[k:k+96]
                with accelerated():
                    logits,use,legal=actor.score([(x.values,p) for j,p,limit,x in block])
                stats.update(frontiers=len(block),decisions=legal.size,batches=1)
                for r,(j,p,left,x) in enumerate(block):
                    counters[j]+=1
                    for child in propose(x,p,left,logits[r],use[r],legal[r],width,stats):
                        stats['attempts']+=1
                        pack(pending[j],child,p,mode,stats,verify)
        for j,options in enumerate(pending):
            ranking=sorted(options,key=lambda v:(-options[v][0],v))
            layer[j]=[]
            for ids,gates in ranking[:width]:
                score,values,count=options[ids,gates]
                layer[j].append(State(ids,values,gates,score))
                stats['combined']+=int(count>1)
    answers=[]
    for ledger in labels:
        order=sorted(ledger,key=lambda z:(-ledger[z],len(z.gates),z.gates,z.roots))
        check(sum(math.exp(q) for q in ledger.values())<=1.0001,'duplicated schedule mass')
        answers.append(order)
        stats.update(programs=len(order),solved=int(bool(order)))
    stats['cpu']=cpu()-begin
    return answers,counters,stats


def test():
    # All six schedule permutations of three independent operations
    # lead to the same signed operands, irrespective of the consumer order.
    from itertools import permutations
    from specification import axes
    n=6
    mask,x=axes(n)
    p=Problem(x,(mask,mask,mask,mask),mask)
    seen={}
    stats=Counter()
    for seq in permutations([(0,1,3),(2,3,4),(4,5,1)]):
        tape=list(x)
        actual=[]
        lookup={}
        for a,b,k in seq:
            lookup[a]=len(tape)
            tape.append(step(a,b,k,tape,mask))
            actual.append((a,b,k))
        a,b,k=ordered(lookup[0],lookup[4],1)
        tape.append(step(a,b,k,tape,mask))
        actual.append((a,b,k))
        ids=(lookup[2],9)
        pack(seen,State(ids,tuple(tape[i] for i in ids),tuple(actual),-math.log(6)),p,'mass',stats,True)
    check(len(seen)==1 and stats['commutations']==5 and abs(next(iter(seen.values()))[0])<1.e-9,
           'lost schedule')
    print('canonicalization',dict(stats))


if __name__=='__main__':test()
