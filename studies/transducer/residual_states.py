"""Convert acyclic cones to exact finite residuals, emitting outputs early.

A state names a residual tuple of *unemitted* observable functions. It
is an internal combinational code, not a register. Every entry is reached
by actual primary inputs; an unassigned binary code may be treated as
unreachable only after proving the encoder maps exclusively to assigned
codes for every valuation. There are no external don't cares.
"""
from pathlib import Path
import sys,time,math,itertools
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/'cascade'))
from partition import Graph,Universe,Counter,dataclass,sha,raw,require,code as diagram
from functools import lru_cache
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+diagram().encode())


@dataclass(frozen=True,slots=True)
class Stage:
    inputs:tuple
    count:int
    following:int
    destinations:tuple
    ports:tuple
    values:tuple

    @property
    def n(self):return len(self.inputs)
    @property
    def alphabet(self):return 1<<self.n
    @property
    def rows(self):return self.count<<self.n

    def validate(self):
        require(self.n>0 and self.count>0 and self.following>0 and
                len(self.values)==len(self.ports) and len(self.destinations)==self.rows and
                set(self.destinations)==set(range(self.following)) and
                all(0<=q<1<<self.rows for q in self.values),'invalid residual transition')
        return self

    def advance(self,state,token):
        i=state*self.alphabet+token
        return self.destinations[i],tuple((q>>i)&1 for q in self.values)

    def lift(self,mask):
        require(0<=mask<1<<self.following,'predicate out of range')
        return sum(((mask>>state)&1)<<i for i,state in enumerate(self.destinations))

    def symbol(self):
        return (self.count,self.n,self.destinations,self.values)

    def compose(self,right):
        require(self.following==right.count and self.n+right.n<=6,'invalid merge')
        cells=[]
        values=[0]*(len(self.values)+len(right.values))
        for state in range(self.count):
            for y in range(right.alphabet):
                for x in range(self.alphabet):
                    mid,early=self.advance(state,x)
                    nxt,late=right.advance(mid,y)
                    for j,v in enumerate(early+late):values[j]|=v<<len(cells)
                    cells.append(nxt)
        return Stage(self.inputs+right.inputs,self.count,right.following,tuple(cells),
                     self.ports+right.ports,tuple(values)).validate()


@dataclass(frozen=True,slots=True)
class Chain:
    pins:int
    outputs:int
    stages:tuple

    @property
    def width(self):return max(t.count for t in self.stages)
    @property
    def sizes(self):return tuple(t.count for t in self.stages)+(1,)
    @property
    def order(self):return sum((t.inputs for t in self.stages),())

    def validate(self):
        require(self.stages and self.stages[0].count==self.stages[-1].following==1 and
            sorted(self.order)==list(range(1,self.pins+1)) and
            all(a.following==b.count for a,b in zip(self.stages,self.stages[1:])) and
            sorted(sum((t.ports for t in self.stages),()))==list(range(self.outputs)),'chain')
        for t in self.stages:t.validate()
        return self

    def simulate(self,value):
        state=0
        result=0
        for t in self.stages:
            token=sum(((value>>(pin-1))&1)<<i for i,pin in enumerate(t.inputs))
            state,bits=t.advance(state,token)
            for port,v in zip(t.ports,bits,strict=True):result|=v<<port
        require(state==0,'terminal state')
        return result


def unfold(u,roots,groups,*,cap=12):
    require(1<=cap<=256 and all(1<=k<=4 for k in groups) and sum(groups)==u.n,'group bounds')
    boundaries=tuple(itertools.accumulate(groups))
    deadlines=[]
    for q in roots:
        width=u.dep[q>>1].bit_length()
        deadlines.append(next(j for j,b in enumerate(boundaries) if b>=width))
    states=[tuple(roots)]
    start=0
    chain=[]
    for j,finish in enumerate(boundaries):
        final=[i for i,r in enumerate(deadlines) if r==j]
        current=[i for i,r in enumerate(deadlines) if r>=j]
        early=[k for k,i in enumerate(current) if deadlines[i]==j]
        pending=[k for k,i in enumerate(current) if deadlines[i]>j]
        target={}
        children=[]
        emitted=[0]*len(final)
        def visit(q,x):
            while q>1:
                v,a,b=u.split(q)
                if v>=finish:break
                require(v>=start,'cofactor order')
                q=b if x>>(v-start)&1 else a
            return q
        for row in states:
            for x in range(1<<(finish-start)):
                nxt=tuple(visit(q,x) for q in row)
                key=tuple(nxt[i] for i in pending)
                for pin,i in enumerate(early):
                    require(nxt[i]<=1,'output needs an unread symbol')
                    emitted[pin]|=nxt[i]<<len(children)
                children.append(target.setdefault(key,len(target)))
                require(len(target)<=cap,'state cap')
        chain.append(Stage(u.order[start:finish],len(states),len(target),tuple(children),tuple(final),
                           tuple(emitted)).validate())
        states=list(target)
        start=finish
    return Chain(u.n,len(roots),tuple(chain)).validate()


def extract(g,blocks,cap=12,node_cap=120000):
    u=Universe(sum((tuple(q) for q in blocks),()),cap=node_cap)
    return unfold(u,u.load(g),tuple(map(len,blocks)),cap=cap)


def groupings(ports,cut=8):
    """Input orders from widths alone, with no opcode or signal lookup."""
    first=1
    buses=[]
    for port in ports.values():
        if port['direction']!='input':continue
        n=len(port['bits'])
        buses.append(tuple(range(first,first+n)))
        first+=n
    controls=[p for bus in buses if len(bus)<cut for p in bus]
    words=[bus for bus in buses if len(bus)>=cut]
    seen=set()
    def add(groups):
        blocks=tuple(groups)
        if blocks not in seen:
            seen.add(blocks)
            yield blocks
    for high in (False,True):
        control=[(k,) for k in (controls[::-1] if high else controls)]
        wide=[v[::-1] if high else v for v in words]
        packed=[]
        for i in range(max(map(len,words),default=0)):
            step=[w[i] for w in wide if len(w)>i]
            packed.extend(tuple(step[j:j+2]) for j in range(0,len(step),2))
        for rows in (control+packed,packed+control):
            yield from add(rows)
            yield from add([(x,) for block in rows for x in block])
        yield from add([(x,) for bus in buses for x in (bus[::-1] if high else bus)])


def regions(g,blocks):
    """A bounded alternative to using the entire top as one transducer.

    Expose common output supports on the same raw interface. The enclosing
    graph and any untargeted outputs must be retained by the caller.
    """
    d=[0]+[1<<i for i in range(g.n)]
    for a,b in g.gates[g.n+1:]:d.append(d[a>>1]|d[b>>1])
    buckets=defaultdict(list)
    for i,q in enumerate(g.out):buckets[d[q>>1]].append(i)
    for support,positions in buckets.items():
        if support.bit_count()<4:continue
        yield tuple(positions)
    if len(g.out)>1:yield tuple(range(len(g.out)))


def digest(chain):
    return sha(raw([[s.inputs,s.ports,s.symbol()] for s in chain.stages]))

