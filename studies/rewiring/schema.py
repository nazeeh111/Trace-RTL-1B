"""A programmable circuit shared by all instructions and all bits.

A and B are bit inputs. Every scalar port receives a binary function of
the whole control word, shared over data lanes. The three outputs must
jointly implement an allowed transition and readout for each opcode.
We can change the scalar functions and state numbering after *every*
structural intervention, even on distant branches of the graph.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'latent'))
from algebra import (code as parent,library,read,restore,arm,gate_seeds,GATES,contract,
                raw,sha,require,composition,cpu,time,argparse,np,Counter,lru_cache,json,
                reference,outcome,resource,random,stamp,fetch,zlib,db_open,static,
                Relation,Task,generate,CODES,action,itertools)
from symbols import basis,scalar,variable,flip,op,semantic
from dataclasses import dataclass

# Node order is 0, A, B, broadcast pins, then non-input nodes.
# Literal 2*v+1 negates node v. A complemented edge is free in the
# exploration metric, never in the final timing and area measurements.
AND,XOR,MUX=range(3)
FEES=(3,6,7)
DELAY=(1,2,2)


def code():return sha(Path(__file__).read_bytes()+parent().encode())


@dataclass(frozen=True,slots=True)
class Network:
    q:int
    rows:tuple
    outs:tuple

    def __post_init__(self):
        require(0<=self.q<=64 and len(self.rows)<96,'dimensions')
        n=3+self.q
        for k,a,b,c in self.rows:
            require(0<=k<3 and 0<=min(a,b,c) and max(a,b,c)<2*n and (k==MUX or not c),'fanin')
            n+=1
        require(len(self.outs)==3 and 0<=min(self.outs) and max(self.outs)<2*n,'taps')

    def state(self):return self.q,self.rows,self.outs

    def price(self):return sum(FEES[k] for k,a,b,c in self.rows)

    def timing(self):
        d=[0]*(self.q+3)
        for k,a,b,c in self.rows:d.append(DELAY[k]+max(d[v>>1] for v in (a,b,c)))
        return tuple(d[k>>1] for k in self.outs)

    def elaborate(self,m,settings):
        require(len(settings)==self.q,'control width')
        mask=basis(m)[0]
        wires=[scalar(0),variable(0),variable(1)]+[scalar(u) for u in settings]
        def get(v):return flip(wires[v>>1],mask) if v&1 else wires[v>>1]
        for k,a,b,c in self.rows:
            z=op(('and','xor','mux')[k],mask,get(a),get(b),get(c) if k==MUX else None)
            wires.append(z)
        return tuple(get(v) for v in self.outs)


def transform(cols,m):
    mask=basis(m)[0]
    free={}
    tab={}
    rows=[]
    def visit(t):
        if t[0]=='x':return 2+2*t[1]
        if t[0]=='s':
            u=t[1]
            if u in (0,mask):return int(u>0)
            inv=u&1
            v=u^(mask if inv else 0)
            # Pin identity is a structural restriction. Its old truth
            # vector is retained only to replay the starting programs.
            return (6+2*free.setdefault(v,len(free)))^inv
        if t[0]=='n':return visit(t[1])^1
        a,b,*c=[visit(v) for v in t[1:]]
        k=t[0]
        if k=='mux':
            w,=c
            if a&1:b,w,a=w,b,a^1
            inv=b&1
            token=(MUX,a,b^inv,w^inv)
        elif k=='xor':
            inv=(a^b)&1
            token=(XOR,*sorted([a&~1,b&~1]),0)
        else:
            require(k in ('and','or'),'illegal gate')
            inv=int(k=='or')
            token=(AND,*sorted([a^inv,b^inv]),0)
        # Reserve temporary ids 80 and above to collect pins in DFS order.
        if token not in tab:
            tab[token]=160+2*len(rows)
            rows.append(token)
        return tab[token]^inv
    taps=tuple(map(visit,cols))
    def fix(v):return v if v<160 else v-160+6+2*len(free)
    net=Network(len(free),tuple((k,fix(a),fix(b),fix(c)) for k,a,b,c in rows),tuple(map(fix,taps)))
    return net,tuple(free)


def rebuild(block,m):
    net,pins=transform(block.cols,m)
    check=net.elaborate(m,pins)
    require(all(semantic(a,2,m)==semantic(b,2,m) for a,b in zip(block.cols,check,strict=True)),
            'conversion changed function')
    return net,pins


def starts(row,lib,k,limit=5):
    words=restore(row)
    task=contract(words,arm(row),k,lib)
    seq=[()]+[(i,) for i in range(len(GATES))]
    initial=gate_seeds(task,seq,row['width'],limit)
    require(initial,'no initial decomposition')
    block,record=min(initial,key=lambda p:p[1]['proxy'])
    net,pins=rebuild(block,task.rel.m)
    return task,block,record,net,pins


def test(a):
    lib=library()
    train=read(a.book)['parts']['train']
    t=cpu()
    for k in a.codes:
        summary=Counter()
        sizes=Counter()
        phase=Counter()
        for i in range(a.begin,a.end):
            row=train[i]
            task,block,record,net,pins=starts(row,lib,k)
            summary[net.q]+=1
            sizes[len(net.rows)]+=1
            phase[net.price()]+=1
        print(k,sorted(summary.items()),'gates',sorted(sizes.items()),'price',min(phase),max(phase),
               round(cpu()-t,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('book',type=Path)
    p.add_argument('--codes',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--begin',type=int,default=0)
    p.add_argument('--end',type=int,default=128)
    test(p.parse_args())
