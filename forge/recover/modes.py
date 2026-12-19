"""Derive a shared control program by cofactoring a bank of observed output functions."""
import math,random
from logic import *

def controls(g,n=7,variant=0):
    uses=Counter(abs(j) for i in g.nodes for j in g.nodes[i][1])
    weight=Counter()
    for t,(k,xs) in g.nodes.items():
        if k=='mux':
            w=g.support[abs(xs[2])]
            if w.bit_count()<=18:weight[w]+=3.5
        if uses[t]>=2:
            w=g.support[t]
            if w.bit_count()<=14:weight[w]+=uses[t]**1.13
    offset=0
    for key,p in g.ports.items():
        if p['direction']!='input':continue
        s=len(p['bits'])
        if s<=8:
            z=((1<<s)-1)<<offset
            weight[z]+=(4 if variant==1 else 1.5)*sum(math.sqrt(uses[i+2]) for i in range(offset,offset+s))
        offset+=s
    for i in range(2,g.first):
        if uses[i]>1:weight[g.support[i]]+=(1.5 if variant==2 else .3)*uses[i]
    bits=set()
    for z in weight:
        while z:
            low=z&-z;bits.add(low);z-=low
    taken=0;chosen=[]
    while len(chosen)<n and bits:
        def score(i):
            return sum(c/(max(1,(z&~taken).bit_count())**(1.5 if variant==0 else .85)) for z,c in weight.items() if z&i)
        v=max(sorted(bits),key=score)
        if score(v)<2:break
        taken|=v;bits.remove(v);chosen.append(v.bit_length()+1)
    return chosen

def cofactor(g,keys,cap=35000):
    # with fixed control atoms, evaluate all remaining data expressions symbolically
    data=Logic(g.top,g.ports)
    active=0
    for j in keys:active|=g.support[j]
    per={i:i for i in range(1,g.first)}
    todo=[]
    for i in g.live():
        k,xs=g.nodes[i]
        if g.support[i]&active:todo.append((i,k,xs))
        else:per[i]=data.make(k,*[pos(per,j) for j in xs])
    rows=[]
    for mask in range(1<<len(keys)):
        for i,j in enumerate(keys):per[j]=-1 if mask>>i&1 else 1
        for i,k,xs in todo:per[i]=data.make(k,*[pos(per,j) for j in xs])
        if len(data.nodes)>cap:raise ValueError('cofactor budget')
        rows.append(tuple(pos(per,y) for y in g.targets))
    return data,rows

def reduce_tree(g,tag,items):
    items=list(dict.fromkeys(items))
    if not items:return 1 if tag=='or' else -1
    while len(items)>1:
        nexts=[]
        for i in range(1,len(items),2):
            a,b=items[i-1:i+1]
            nexts.append(-g.make('and',-a,-b) if tag=='or' else g.make(tag,a,b))
        items=nexts+items[2*len(nexts):]
    return items[0]

class Predicate:
    """Shared, reduced control functions with complemented edges."""
    def __init__(self,g,keys,style='split'):
        self.g=g;self.keys=keys;self.style=style
        self.n=len(keys)
        self.mask=(1<<(1<<len(keys)))-1
        self.vals=[(self.mask//((1<<(1<<i))+1))<<(1<<i) for i in range(self.n)]
        self.known={0:1,self.mask:-1}
        for k,x in zip(keys,self.vals):
            self.known[x]=k;self.known[self.mask^x]=-k
    def support(self,f):
        return [i for i,z in enumerate(self.vals) if (f^(f<<(1<<i)))&z]
    def split(self,f,i):
        x=self.vals[i];d=1<<i
        a=f&~x;b=f&x
        return a|(a<<d),b|(b>>d)
    def gates(self,f):
        if f in self.known:return self.known[f]
        if f.bit_count()>(self.mask.bit_count()//2):return -self.gates(self.mask^f)
        viable=self.support(f)
        def price(i):
            u,v=self.split(f,i)
            return (sum((1+len(self.support(z))) for z in {u,v} if z not in self.known),int(u!=v^self.mask),i)
        if self.style=='split':
            k=min(viable,key=price)
        elif self.style=='last':k=viable[-1]
        else:k=viable[0]
        a,b=self.split(f,k)
        j=self.g.make('mux',self.gates(a),self.gates(b),self.keys[k])
        self.known[f]=j;self.known[self.mask^f]=-j
        return j

def decision(g,outputs,keys,reverse=False):
    cache={}
    def tree(row,d):
        if len(set(row))==1:return row[0]
        tag=(row,d)
        if tag in cache:return cache[tag]
        if reverse:
            left,right,key=row[:len(row)//2],row[len(row)//2:],keys[-1-d]
        else:left,right,key=row[::2],row[1::2],keys[d]
        u=tree(left,d+1)
        y=u if left==right else g.make('mux',u,tree(right,d+1),key)
        cache[tag]=y
        return y
    return [tree(row,0) for row in outputs]

def products(outputs):
    tables=[]
    for row in outputs:
        f=defaultdict(int)
        for i,y in enumerate(row):f[y]|=1<<i
        tables.append(dict(f))
    return tables

def factor_sums(g,rows,policy='counts'):
    """Share partial unions between data paths while respecting fanout."""
    cells=[set(row)-{1} for row in rows]
    while True:
        score=Counter()
        for row in cells:
            if len(row)>24:continue
            for i in row:
                for j in row:
                    if i<j:score[i,j]+=1
        if not score:break
        if policy=='counts':k=max(sorted(score),key=lambda p:score[p])
        else:k=max(sorted(score),key=lambda p:(score[p],-max(g.level[abs(x)] for x in p)))
        if score[k]<2:break
        z=-g.make('and',-k[0],-k[1])
        for row in cells:
            if k[0] in row and k[1] in row:
                row.difference_update(k)
                row.add(z)
    return [reduce_tree(g,'or',sorted(row)) for row in cells]

def synthesize(data,rows,keys,style='split',factor=False):
    g=Logic(data.top,data.ports)
    g.nodes=data.nodes.copy();g.cache=data.cache.copy()
    g.level=data.level.copy();g.support=data.support.copy()
    cols=list(zip(*rows))
    if style in ('tree','reverse'):
        g.targets=decision(g,cols,keys,style=='reverse')
        return g.rewrite({})
    table=products(cols)
    pred=Predicate(g,keys,style)
    count=Counter(b for f in table for b in f.values())
    sums=[]
    for f in table:
        if len(f)==1:
            sums.append([next(iter(f))]);continue
        if len(f)==2:
            a,b=sorted(f,key=lambda v:(count[f[v]],v))
            sums.append([g.make('mux',a,b,pred.gates(f[b]))])
            continue
        if len(f)>24:raise ValueError('dense selector')
        terms=[]
        for node,p in sorted(f.items(),key=lambda z:(-count[z[1]],z[1])):
            if node!=1:terms.append(g.make('and',node,pred.gates(p)))
        sums.append(terms)
    g.targets=factor_sums(g,sums) if factor else [reduce_tree(g,'or',terms) for terms in sums]
    return g.rewrite({})

def encode_options(g,widths=(3,5,7),styles=('split','reverse','tree'),variants=(0,2)):
    seen=set();inputs=set()
    for v in variants:
        pivots=controls(g,max(widths),v)
        for n in widths:
            keys=pivots[:n]
            if len(keys)<1 or tuple(keys) in inputs:continue
            inputs.add(tuple(keys))
            try:data,rows=cofactor(g,keys,cap=max(5000,len(g.nodes)*6))
            except ValueError:continue
            for style in styles:
                try:net=synthesize(data,rows,keys,style=style,factor=style=='split')
                except ValueError:continue
                sig=(tuple(net.nodes.values()),tuple(net.targets))
                if sig in seen:continue
                seen.add(sig)
                yield (v,n,style,keys),net

if __name__=='__main__':
    import sys,tempfile,time
    dev,out=map(Path,sys.argv[1:3]);out.mkdir(exist_ok=True)
    for top in sys.argv[3:]:
        begin=time.process_time()
        with tempfile.TemporaryDirectory() as td:g=compile_graph(dev/(top+'.v'),top,Path(td))
        nets=sorted(((net.cost(),k,net) for k,net in encode_options(g)),key=lambda x:x[0])
        print(top,round(time.process_time()-begin,2),g.cost(),len(nets),[(a,k) for a,k,_ in nets[:2]],flush=True)
        for i,(_,_,net) in enumerate(nets[:2]):(out/f'{top}_{i}.v').write_text(net.emit())
