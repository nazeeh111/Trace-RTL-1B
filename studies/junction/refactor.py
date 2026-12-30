"""Change internal logic in a programmed ALU with a sparse Boolean writer.

Remove two wires together. Substitute all FOUR joint assignments into the
fanout cone under every reachable opcode, state and pair of operand bits.
Record which assignments preserve the result and the observable state
transition. Projecting onto fewer inputs intersects these obligations.
Check the entire recurrence independently after splicing the solution.
"""
from operators import (sha,raw,require,gen,bind,dataclass,Path,sys,STUDY,Counter,cpu,
          local,Instantiated,torch,np,gates,Scan,factors,boot,read,restore,Moves,build,
          argparse,resource,Author,Policy,digest,fixed,certify,oracle,outcome,stamp)
from twoport import Program,Trace,AND,XOR,MUX,FIXED,FEES
from itertools import combinations
sys.path.insert(0,str(STUDY.parent/'forge/relation'))
from specification import Problem,Solution
from collections import defaultdict


def table(x,full,values,wire):
    def get(j):return values[j>>1]^(full if j&1 else 0)
    for v,(op,a,b,c) in enumerate(x.gates,FIXED+x.pins):
        if v in wire:ans=wire[v]
        elif op==AND:ans=get(a)&get(b)
        elif op==XOR:ans=get(a)^get(b)
        elif op==MUX:ans=(get(a)&get(c))|(~get(a)&get(b))
        else:raise ValueError('bad node')
        values.append(ans)
    return tuple(map(get,x.roots))


class Witness:
    def __init__(self,values,x,assign):
        self.assign=tuple(map(tuple,assign))
        self.values=values
        self.rule=x
        self.cell=Instantiated.checked(values,x,assign)
        full=self.full=(1<<(8*len(values)))-1
        self.inputs=[0]+[full//255*v for v in (170,204,240)]+[
            255*sum(((w>>j)&1)<<(8*i) for i,(w,s) in enumerate(assign)) for j in range(x.pins)]
        self.traces=self.inputs.copy()
        self.visible=table(x,full,self.traces,{})
        self.first=FIXED+x.pins
        require(len(self.traces)==self.first+len(x.gates),'malformed')
        active=nextstate=0
        for i,(op,(_,encoding)) in enumerate(zip(values,assign,strict=True)):
            loc=255 if op.transition or encoding==2 else (15<<(4*encoding))
            active|=loc<<(8*i)
            if op.transition or encoding!=2:nextstate|=loc<<(8*i)
        self.tex=(active,nextstate)

    def query(self,pair):
        allowed=[]
        for k in range(4):
            override={v:self.full*((k>>j)&1) for j,v in enumerate(pair)}
            ys=table(self.rule,self.full,self.inputs.copy(),override)
            valid=self.full
            for z,t,mask in zip(ys,self.visible,self.tex,strict=True):
                valid&=~((z^t)&mask)
            allowed.append(valid)
        require(allowed[0]|allowed[1]|allowed[2]|allowed[3]==self.full,'empty relation')
        return tuple(allowed)

    def fans(self,pair):
        """Only retained nodes independent of both proposed outputs are safe."""
        graph=self.rule
        n=self.first
        live=set(range(1,n))
        taint=set(pair)
        for j,(_,a,b,c) in enumerate(graph.gates,n):
            if any(k>>1 in taint for k in (a,b,c)):taint.add(j)
        def visit(v):
            if v<n or v in live or v in pair:return
            live.add(v)
            for wire in graph.gates[v-n][1:]:visit(wire>>1)
        for root in graph.roots:visit(root>>1)
        gone=set(range(n,n+len(graph.gates)))-live
        cost=sum(FEES[graph.gates[j-n][0]] for j in gone)
        origin=sorted(live-taint,key=lambda v:(v<n,v))
        seen={0,self.full}
        args=[]
        for j in origin:
            t=self.traces[j]
            if t not in seen:
                args.append(j)
                seen.update([t,t^self.full])
        return tuple(args),len(gone),int(cost)

    def materialize(self,pair,basis,solution):
        tracer=Trace()
        pins=[tracer.pin(i) for i in range(self.rule.pins)]
        known={i:v for i,v in enumerate([0,2,4,6,*pins])}
        def apply(v):
            if v in known:return known[v]
            require(v not in pair,'cyclic splice')
            op,a,b,c=self.rule.gates[v-self.first]
            known[v]=tracer.gate(op,lit(a),lit(b),lit(c))
            return known[v]
        def lit(k):return apply(k>>1)^(k&1)
        roots=solution.emit(tracer,[apply(v) for v in basis])
        known.update(zip(pair,roots,strict=True))
        result=tracer.finish(tuple(lit(k) for k in self.rule.roots))
        return Instantiated.checked(self.values,result,self.assign)


def project(traces,inputs,allowed,mask):
    """Intersect requirements in every proposed abstraction class."""
    groups=[mask]
    for i in inputs:
        col=traces[i]
        groups=[q for g in groups for q in (g&~col,g&col) if q]
    codes=[]
    for rows in groups:
        permit=sum(int(rows&~v==0)<<k for k,v in enumerate(allowed))
        if not permit:return None
        if permit!=15:codes.append((rows&-rows,permit))
    if not 1<=len(codes)<=256:return None
    cols=tuple(sum(int(bool(traces[i]&p))<<j for j,(p,_) in enumerate(codes)) for i in inputs)
    ok=tuple(sum(((v>>q)&1)<<j for j,(_,v) in enumerate(codes)) for q in range(4))
    return Problem(cols,ok,(1<<len(codes))-1)


@dataclass(frozen=True)
class Question:
    pair:tuple
    basis:tuple
    before:int
    charge:int
    rule:Problem

    @property
    def request(self):return (self.rule.inputs,self.rule.allowed,self.rule.mask)

    @property
    def id(self):return sha(raw(self.request))

def questions(witness,max_items=24,max_support=10):
    x=witness.rule
    n=witness.first
    work=[]
    for pair in combinations(range(n,n+len(x.gates)),2):
        columns,gone,cost=witness.fans(pair)
        if gone<3 or gone>13 or len(columns)<2:continue
        work.append((abs(gone-7),-cost,pair,columns,gone))
    seen=set()
    for _,price,pair,columns,gone in sorted(work):
        allowed=witness.query(pair)
        for order in [tuple(reversed(columns)),columns]:
            cur=list(columns)
            for v in order:
                if len(cur)<=3:break
                options=[x for x in cur if x!=v]
                if project(witness.traces,options,allowed,witness.full) is not None:cur=options
            if len(cur)>max_support:continue
            p=project(witness.traces,cur,allowed,witness.full)
            if not p:continue
            val=Question(pair,tuple(cur),gone,-price,p)
            if val.id in seen:continue
            seen.add(val.id)
            yield val
            if len(seen)>=max_items:return


def replay(witness,q,answer):
    rows=[]
    for j,record in enumerate(answer['candidates']):
        z=Solution(tuple(map(tuple,record['gates'])),tuple(record['roots'])).verify(q.rule)
        cell=witness.materialize(q.pair,q.basis,z)
        rows.append((cell,dict(query=q.id,pair=q.pair,frontier=q.basis,nodes_before=q.before,
             price_before=q.charge,slot=j,steps=len(z.gates),solution=record,
             correlation=not q.rule.cartesian(),word_cost=int(cell.rule.cost))))
    return rows
