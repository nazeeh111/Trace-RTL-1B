"""Implementation feedback on a window of observable logic.

All features are computed on the *unmapped* graph without access to ABC.
Signed area flow is an independent deterministic control. Re-evaluate
each internal inversion through its complete fanout cone, retaining
joint changes at reconvergence instead of assuming independent edges.
"""
from implementation import (Path,sha,Graph,check,np,query,records,materialize,
                           code as hardware_code,time,Counter,json)
from specification import axes
import sys
import math
import argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT/'cover'))
from actions import compile_choices,INV,UNIT


def code():
    return sha(Path(__file__).read_bytes()+(ROOT/'cover/actions.py').read_bytes()+hardware_code().encode())


def incidence(g):
    n=len(g.gates)
    edges=np.zeros(2*n,np.int32)
    out=np.zeros(2*n,np.int32)
    delay=[0]*n
    for k in g.out:
        check(2<=k<2*n,'constant observable')
        out[k]+=1
        edges[k]+=1
    for j in range(n-1,g.n,-1):
        for v in g.gates[j]:
            check(2<=v<2*j,'noncanonical AIG')
            edges[v]+=1
            delay[v>>1]=max(delay[v>>1],delay[j]+1)
    return edges,out,delay


def cover(g,fan,cycles=3):
    """Area-flow iterations and exact reference counting of chosen cells."""
    table=compile_choices(g)
    n=len(table)
    refs=[max(1,int(a)+int(b)) for a,b in zip(fan[::2],fan[1::2])]
    best=None
    for k in range(cycles):
        phi=[0.]*(2*n)
        options=[None]
        for j,choices in enumerate(table[1:],1):
            # For each polarity, minimize single-output cost. When both
            # are needed one inverter supplies the other phase.
            rows=[(mov.area+sum(phi[u]/refs[u>>1] for u in mov.pins),mov) for mov in choices]
            candidates=[]
            for p in (0,1):
                s,q=min((v+INV*(mv.phase!=p),mv) for v,mv in rows)
                phi[2*j+p]=s
                candidates.append(q)
            candidates.append(min(rows)[1])
            options.append(candidates)
        count=[0]*(2*n)
        for v in g.out:count[v]+=1
        cost=0
        selected={}
        for j in range(n-1,0,-1):
            a,b=count[2*j:2*j+2]
            if not a+b:continue
            choice=options[j][2 if a and b else int(bool(b))]
            inv=bool(count[2*j+1-choice.phase])
            cost+=choice.area+INV*inv
            selected[j]=choice,inv
            for v in choice.pins:count[v]+=1
        if best is None or cost<best[0]:best=cost,selected,count,phi
        refs=[.4*r+.6*max(1,count[i*2]+count[i*2+1]) for i,r in enumerate(refs)]
    return *best,table


def signals(g):
    mask,x=axes(g.n)
    states=[0,*x]
    def value(data,v):return data[v>>1]^(mask if v&1 else 0)
    for a,b in g.gates[g.n+1:]:states.append(value(states,a)&value(states,b))
    def flip(j):
        data=states.copy()
        data[j]^=mask
        for k in range(max(g.n,j)+1,len(data)):
            a,b=g.gates[k]
            data[k]=value(data,a)&value(data,b)
        seen=0
        bits=0
        sinks=0
        for v in g.out:
            d=states[v>>1]^data[v>>1]
            seen|=d
            bits+=d.bit_count()
            sinks+=int(bool(d))
        return seen,bits,sinks
    return mask,x,states,flip


def encode(g):
    check(2<=g.n<=12 and g.out and len(g.gates)<=256,'window size')
    fan,out,delay=incidence(g)
    total,selected,count,flow,table=cover(g,fan)
    mask,x,state,flip=signals(g)
    def density(z):return z/(1<<g.n)
    rows=[]
    edges=[]
    targets=[]
    original=[]
    cell_sum=0
    for j,v in enumerate(state[1:],1):
        hi=2*j
        a,b=fan[hi:hi+2]
        sinks=out[hi:hi+2]
        head=[j<=g.n,a>0,b>0,a>0 and b>0,a>1,b>1,*sinks,math.log1p(a),math.log1p(b),
              g.level[j]/5,delay[j]/5]
        if j>g.n:
            for lit in g.gates[j]:
                edges.append((lit>>1)-1)
                targets.append(j-1)
                original.append(lit&1)
        observe,bits,no=flip(j)
        influences=[density(2*(((v>>(1<<k))^v)&~col&mask).bit_count()) for k,col in enumerate(x)]
        # Total Boolean influence and exact internal observability.
        functional=[density(v.bit_count()),density(observe.bit_count()),
                    density((observe&v).bit_count()),density(bits),no/len(g.out),
                    sum(z>0 for z in influences)/g.n,sum(influences)/3,max(influences),
                    sum(z*z for z in influences)/3]
        moves=table[j]
        def hist(k,p):return sum(len(q.pins)==k and q.phase==p for q in moves)
        m,inv=selected.get(j,(None,False))
        units=(m.area+INV*inv) if m else 0
        cell_sum+=units
        cells=[math.log1p(len(moves)),*(math.log1p(hist(k,p)) for k in (2,3,4) for p in (0,1)),
               *(z/12 for z in flow[hi:hi+2]),*(math.log1p(z) for z in count[hi:hi+2]),
               m is not None,inv,int(m.phase) if m else 0,units/4,
               len(m.pins)/4 if m else 0]
        rows.append(head+functional+cells)
    check(total==cell_sum,'cover cost')
    return (np.asarray(rows,np.float32),np.asarray([edges,targets,original],np.int64),
            [total,*g.score()])


def test(path,examples):
    from actions import Network
    db,meta=query(path)
    seen=set()
    t=time.process_time()
    count=Counter()
    for key,(_,_,offers) in records(db,'dev'):
        ids={s[0] for s in offers}-seen
        for token,g in materialize(db,ids):
            x,e,(price,size,depth)=encode(g)
            check(x.shape==(len(g.gates)-1,37) and np.isfinite(x).all() and e.shape==(3,size*2),'shape')
            _,selected,*_=cover(g,incidence(g)[0])
            other=Network.__new__(Network)
            other.choices=compile_choices(g)
            other.roots=list(g.out)
            other.n=len(g.gates)
            plan=[0]*other.n
            for j,(q,inv) in selected.items():plan[j]=other.choices[j].index(q)
            result,refs=other.walk(plan)
            check(result==price,'independent charge')
            m,cols,state,flip=signals(g)
            # At inputs, explicit re-evaluation must match a permutation
            # of the truth table of each output.
            for k,col in enumerate(cols):
                pieces=[]
                for r in g.out:
                    v=state[r>>1]
                    pieces.append(v^(((v&~col)<<(1<<k))|((v&col)>>(1<<k))))
                mask=0
                for part in pieces:mask|=part
                check(flip(k+1)==(mask,sum(p.bit_count() for p in pieces),sum(bool(p) for p in pieces)),'derivative')
            count.update(graphs=1,cells=len(selected),nodes=len(x),outputs=len(g.out),flips=g.n)
            seen.add(token)
        if len(seen)>=examples:break
    print(json.dumps(dict(count=count,seconds=time.process_time()-t)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('database',type=Path)
    p.add_argument('--examples',type=int,default=400)
    a=p.parse_args()
    test(a.database,a.examples)
