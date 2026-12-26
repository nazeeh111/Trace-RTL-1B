"""Reconstruct a signed, joint cell synthesis problem from a gate-level DAG.

A free input or one newly synthesized library cell supplies the chosen
polarity. Multiple consumers may share the complementary output through
one inverter. Price the inverter exactly once when any consumer needs it.
"""
from pathlib import Path
import sys,itertools,re,math,json,hashlib,zlib,sqlite3,collections
from functools import lru_cache
from typing import NamedTuple
HERE=Path(__file__).resolve().parent
FORGE=HERE.parents[1]/'forge'
for sub in ('','agent','credit'):
    sys.path.insert(0,str(FORGE/sub))
from ledger import Graph,areas,cell,LIB_HASH,emit
from collect import cpu
import numpy as np

UNIT=266 # thousandths of square micrometre on the pinned Nangate45 library
def check(ok,why):
    if not ok:raise ValueError(why)

def cost(name):
    area=areas()[name]*1000
    q=round(area/UNIT)
    check(q>0 and abs(q*UNIT-area)<1.e-4,'nonintegral library price')
    return q

INV=cost('INV_X1')
class Move(NamedTuple):
    gate:str
    phase:int
    pins:tuple
    area:int

def pins(n):
    mask=(1<<(1<<n))-1
    return {i:mask//((1<<(1<<i))+1)<<(1<<i) for i in range(n)}

@lru_cache(None)
def library(width=4):
    classes=collections.defaultdict(dict)
    for name in sorted(areas()):
        if not name.endswith('_X1'):continue
        tag=name[:-3]
        if not re.fullmatch('(?:[AO][AO]I[1-4]+|N?(AND|OR)[234]|X(N)?OR2|MUX2)',tag):continue
        n=(sum(int(x) for x in tag[3:]) if tag[2]=='I' else 3 if tag=='MUX2' else int(tag[-1]))
        if n>width:continue
        for perm in itertools.permutations(range(n)):
            for phase in itertools.product((0,1),repeat=n):
                g=Graph(n)
                z=cell(g,name,[2*(i+1)+phase[i] for i in perm])
                mask,_,result=g.tables([z])
                check(mask==(1<<(1<<n))-1,'uncovered library input')
                k=(n,result[0]);value=(cost(name),name,perm)
                if phase not in classes[k] or value<classes[k][phase]:classes[k][phase]=value
    return {k:tuple((s,*v) for s,v in sorted(rows.items())) for k,rows in classes.items()}

def truth(g,i,leaves):
    n=len(leaves);mask=(1<<(1<<n))-1
    values=dict(zip(leaves,pins(n).values()))
    values[0]=0
    def read(a):
        k=a>>1
        if k not in values:
            x,y=g.gates[k]
            values[k]=read(x)&read(y)
        return values[k]^(mask if a&1 else 0)
    return read(2*i),mask

def compile_choices(g,cap=40,width=4):
    matcher=library(width)
    cuts=[((),)]
    choices=[[]]
    for i in range(1,len(g.gates)):
        if i<=g.n:
            cuts.append(((i,),));choices.append([Move('input',0,(),0)])
            continue
        a,b=g.gates[i]
        unions={tuple(sorted(set(x).union(y))) for x in cuts[a>>1] for y in cuts[b>>1]}
        # Order small boundaries first. Always retain the single-level cut.
        ranked=sorted((x for x in unions if 2<=len(x)<=width),
                      key=lambda x:(len(x),-sum(x),x))
        direct=tuple(sorted((a>>1,b>>1)))
        check(direct in ranked,'invalid AND graph')
        valid=[direct]+[x for x in ranked if x!=direct][:cap-1]
        cuts.append(((i,),*valid))
        moves=[]
        for leaves in valid:
            f,mask=truth(g,i,leaves)
            for p in [0,1]:
                for signs,q,name,perm in matcher.get((len(leaves),f^(mask*p)),()):
                    args=tuple(2*leaves[j]+signs[j] for j in perm)
                    moves.append(Move(name,p,args,q))
        check(moves,'missing production')
        choices.append(sorted(moves,key=lambda r:(r.area,r.gate,r.phase,r.pins)))
    return choices

class Network:
    def __init__(self,net,*,cap=40,width=4):
        self.input,self.output,records=net
        g=Graph(len(self.input))
        g.out,order,signals,defs=emit(g,net)
        self.g=g
        self.roots=tuple(g.out)
        self.source=sum(cost(row[0]) for row in records)
        self.choices=compile_choices(g,cap,width)
        # Retain original large supergates that may exceed the cut width.
        self.seed=[None]*len(g.gates)
        for k in order:
            lit=signals[k]
            name,edges=defs[k]
            args=tuple(signals[v] for v in edges)
            i=lit>>1
            if i<=g.n or any(x<2 or x>>1>=i for x in args) or len(args)<2:continue
            m=Move(name,lit&1,args,cost(name))
            if m not in self.choices[i]:self.choices[i].append(m)
            self.seed[i]=self.choices[i].index(m)
        self.n=len(g.gates)
        self.count=sum(map(len,self.choices))
        self.seed=[k if k is not None else 0 for k in self.seed]

    def walk(self,select,emit_net=False):
        """Return exact cover cost, per-literal references and signed choices."""
        count=[0]*(2*self.n)
        for x in self.roots:count[x]+=1
        active=[];total=0
        for i in range(self.n-1,0,-1):
            base=i*2
            if not (count[base] or count[base+1]):continue
            mov=self.choices[i][select[i]]
            add_inv=bool(count[base+1-mov.phase])
            total+=mov.area+INV*add_inv
            if emit_net:active.append((base+mov.phase,mov,add_inv))
            for x in mov.pins:count[x]+=1
        if not emit_net:return total,count
        table={0:'0',1:'1',**{2*(j+1):v for j,v in enumerate(self.input)}}
        rows=[];nxt=max([1,*self.input])+1
        for lit,m,flip in reversed(active):
            if m.gate!='input':
                table[lit]=nxt;nxt+=1
                rows.append([m.gate,*[table[x] for x in m.pins],table[lit]])
            if flip:
                table[lit^1]=nxt;nxt+=1
                rows.append(['INV_X1',table[lit],table[lit^1]])
        check(total==sum(cost(row[0]) for row in rows),'area disagreement')
        return total,count,[self.input,[table[x] for x in self.roots],rows]

def examples(db,partition,stop=1200,first=True):
    with sqlite3.connect(Path(db).resolve().as_uri()+'?mode=ro',uri=True) as conn:
        select='select seed,root,record from cases where split=? and seed<? order by seed'
        for seed,key,raw in conn.execute(select,(partition,stop)):
            record=json.loads(zlib.decompress(raw))
            check(record['seed']==seed and record['root']==key and record['split']==partition,'incorrect split')
            for trial in record['scores']:
                if first and trial['v']!=0:continue
                yield (seed,trial['v']),record['kind'],key,trial['post']

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

if __name__=='__main__':
    t=cpu()
    for key,kind,_,net in itertools.islice(examples(sys.argv[1],'train'),12):
        a=Network(net)
        x,_,test=a.walk(a.seed,True)
        print(key,kind,a.n,a.count,x,a.source,round(cpu()-t,3),flush=True)
        check(x<=a.source,'more expensive reconstruction')
