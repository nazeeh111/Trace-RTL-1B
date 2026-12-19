"""Find multi-bit two-level switch regions in a complemented-edge graph.

Broadcast the four control products and independently encode the lane data.
The alternative uses no target-specific names. This is an analytic primitive
shared by the learned and non-learned search controls.
"""
from collections import Counter,defaultdict
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]/"agent"))
from graph import Graph

def mux(g,v):
    if v>>1<=g.n:return
    a,b=g.gates[v>>1]
    if not a&b&1 or min(a,b)>>1<=g.n:return
    left,right=g.gates[a>>1],g.gates[b>>1]
    for j,x in enumerate(left):
        for k,y in enumerate(right):
            if x^y!=1:continue
            u,w=left[1-j],right[1-k]
            if u^w==1:return
            low,high=w^1^(v&1),u^1^(v&1)
            if x&1:low,high=high,low
            return x&~1,low,high

def split(g,v,t):
    m=mux(g,v)
    if m and m[0]==t:return m[1:]
    if v>>1<=g.n:return v,v
    a,b=g.gates[v>>1]
    for x,y in [(a,b),(b,a)]:
        if x&~1==t:
            arms=[v&1,y^(v&1)]
            return tuple(arms[::-1] if x&1 else arms)
    return v,v

def groups(g,reverse=False,min_size=5):
    switches={}
    refs=Counter(x>>1 for x in g.out)
    freq=Counter()
    for j,(a,b) in enumerate(g.gates[g.n+1:],g.n+1):
        refs[a>>1]+=1;refs[b>>1]+=1
        m=mux(g,j*2)
        if m:switches[j]=m;freq[m[0]]+=1
    bank=defaultdict(list)
    for i,(s,x,y) in switches.items():
        if freq[s]<min_size:continue
        a,b=mux(g,x),mux(g,y)
        opts={u[0] for u in [a,b] if u and u[0]!=s and freq[u[0]]>=min_size}
        if len(opts)!=1:continue
        t=next(iter(opts))
        arm1=split(g,x,t)
        arm2=split(g,y,t)
        if arm1[0]==arm1[1] and x>1:continue
        if arm2[0]==arm2[1] and y>1:continue
        bank[s,t].append((i,x>>1,y>>1,arm1+arm2))
    selected=set()
    output={}
    def priority(pair):
        score=sum(g.level[i] for i,_,_,_ in bank[pair])/len(bank[pair])
        return (score if reverse else -score,-len(bank[pair]),pair)
    for st in sorted(bank,key=priority):
        items=[row for row in bank[st] if not set(row[:3])&selected]
        if len(items)<min_size:continue
        # Don't leave partially shared lower stages live unless most of
        # the previous fan-out is covered by this group.
        covered=Counter(j for i,x,y,_ in items for j in (x,y) if j>g.n)
        paid=sum(n for j,n in covered.items() if n==refs[j])
        if paid<len(items):continue
        for i,x,y,terms in items:
            selected.update(k for k in (i,x,y) if k>g.n)
            output[i]=(st,terms)
    return output

def lower(g,mode=1):
    rewrites=groups(g,mode%2==0)
    if not rewrites:return g,0
    dst=Graph(g.n)
    ids=[k*2 for k in range(g.n+1)]
    def lit(x):return ids[x>>1]^(x&1)
    table={}
    for i,(a,b) in enumerate(g.gates[g.n+1:],g.n+1):
        if i in rewrites:
            controls,terms=rewrites[i]
            if controls not in table:
                s,t=map(lit,controls)
                table[controls]=[dst.AND(u,v) for u in (s^1,s) for v in (t^1,t)]
            products=table[controls]
            if mode<=2:
                by_data=defaultdict(list)
                for x,en in zip(terms,products):by_data[lit(x)].append(en)
                val=dst.ANY(dst.AND(y,dst.ANY(ms)) for y,ms in by_data.items())
            else:
                arms=[dst.AND(lit(v),t) for v,t in zip(terms,products)]
                val=dst.OR(dst.OR(arms[0],arms[1]),dst.OR(arms[2],arms[3]))
        else:val=dst.AND(lit(a),lit(b))
        ids.append(val)
    dst.out=list(map(lit,g.out))
    return dst.prune(),len(rewrites)

if __name__=='__main__':
    from study import *
    from fusion import Fusion
    args=parser().parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    model=load_model(args.model) if args.model!='none' else None
    for top in args.tops:
        mod=json.loads((args.dev/(top+'.json')).read_text())['modules'][top]
        e=Fusion(mod,Plan(),model,beam=args.beam)
        e.plus=False
        start=cpu()
        g=e.run()
        for mode in range(1,5):
            h,applied=lower(g,mode)
            print(top,mode,applied,g.score(),h.score(),round(cpu()-start,3),flush=True)
            for k in args.abc:
                if not applied:continue
                z=abc(h,k)
                (args.out/f'{top}_{10*mode+k}.v').write_text(z.verilog(top,e.ports))
