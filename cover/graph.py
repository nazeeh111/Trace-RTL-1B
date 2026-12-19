import ctypes as ct, re, os, itertools, functools
from pathlib import Path
import numpy as np

@functools.cache
def cells():
    from hashlib import sha256
    lib=Path(os.environ['LIB']).read_bytes()
    if sha256(lib).hexdigest()!='8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1':raise ValueError('library')
    db={}
    for c in re.split(r'  cell \(',lib.decode())[1:]:
        name=c.split(')')[0]
        if not re.fullmatch(r'(?:N?AND[234]|N?OR[234]|[AO][AO]I(?:21|22|211)|X?N?OR2|MUX2|INV)_X1',name):continue
        pins=re.findall(r'\bpin \((.*?)\)',c)
        fn=re.search(r'function\s+: "(.*?)"',c)[1].replace('!','~')
        area=round(float(re.search(r'area\s+: ([\d.]+)',c)[1])/.266)
        db[name]=pins,fn,area
    return db

def var(i,n):
    return sum((j>>i&1)<<j for j in range(1<<n))

@functools.cache
def library():
    table={}
    for name,(pins,fn,area) in cells().items():
        n=len(pins)-1
        code=compile(fn,'cell','eval')
        for order in itertools.permutations(range(n)):
            for phase in itertools.product((0,1),repeat=n):
                truth=eval(code,{'__builtins__':{}},dict(zip(pins,[var(i,n)^-phase[i] for i in order])))&((1<<(1<<n))-1)
                table.setdefault((n,truth),{}).setdefault((name,phase),order)
    return table

@functools.cache
def expand(truth,ix,n):
    return sum(((truth>>sum(((j>>i)&1)<<k for k,i in enumerate(ix)))&1)<<j for j in range(1<<n))

class Graph:
    def __init__(self,path):
        lines=iter(Path(path).read_text().splitlines())
        fmt,N,I,L,O,A=next(lines).split()
        N,I,L,O,A=map(int,(N,I,L,O,A))
        if fmt!='aag' or L or N!=I+A:raise ValueError('combinational AAG required')
        self.inputs=[int(next(lines)) for _ in range(I)]
        self.out=np.array([int(next(lines)) for _ in range(O)],np.int32)
        self.first=first=2*I+2
        alias=list(range(2*N+2))
        memo={}
        for _ in range(A):
            t,a,b=map(int,next(lines).split())
            a,b=sorted((alias[a],alias[b]))
            r=0 if a==0 or a^1==b else b if a==1 or a==b else memo.setdefault((a,b),first+2*len(memo))
            alias[t],alias[t+1]=r,r^1
        self.out=np.array([alias[x] for x in self.out],np.int32)
        n=self.n=first+2*len(memo)
        self.opts=[[] for _ in range(n)]
        cuts={i:{(i,):2} for i in range(1,N+1)}
        fan=np.zeros(n)
        depth=np.zeros(n)
        siblings=np.zeros(n)
        edges=[]
        for (a,b),t in memo.items():
            fan[a]+=1;fan[b]+=1
            edges.append((a,b))
            depth[t:t+2]=max(depth[a],depth[b])+1
            cs=cuts[t//2]
            for x,v in cuts[a//2].items():
                for y,u in cuts[b//2].items():
                    z=tuple(sorted(set(x).union(y)))
                    k=len(z)
                    if k>4 or z in cs:continue
                    tt=(expand(v,tuple(map(z.index,x)),k)^-(a&1))&(expand(u,tuple(map(z.index,y)),k)^-(b&1))&((1<<(1<<k))-1)
                    cs[z]=tt
                    for p in (0,1):
                        for (name,phase),order in library().get((k,tt^(((1<<(1<<k))-1)*p)),{}).items():
                            self.opts[t+p].append((name,tuple(2*z[i]+phase[i] for i in order)))
        self.symbols={}
        for l in lines:
            if l=='c':break
            key,s=l.split(' ',1)
            self.symbols[key]=s
        for x in self.out:fan[x]+=1
        for a,b in edges:
            siblings[a]+=fan[b]+fan[b^1];siblings[b]+=fan[a]+fan[a^1]
        rows=[];self.tags=[];starts=[];features=[]
        for t,opts in enumerate(self.opts):
            starts.append(len(rows))
            if t>=first or t%2==1 and t>=3:opts.append(('INV_X1',(t^1,)))
            for name,x in opts:
                rows.append([cells()[name][2],*x]+[0]*(4-len(x)))
                self.tags.append((name,x))
            f=max(1,fan[t]+fan[t^1])
            features.append([f,1,fan[t]/f,fan[t^1]/f,t%2,t<first,np.log(f),min(depth[t]/10,2),np.log1p(siblings[t]/f),np.log1p(len(opts))])
        self.arr=[np.array(starts+[len(rows)],np.int32),np.array(rows,np.int32),np.array(features,float)]
    def solve(self,w,rounds=2):
        pick=np.full(self.n,-1,np.int32)
        w=np.ascontiguousarray(w,dtype=float)
        if w.shape!=(132,):raise ValueError('weights')
        ptr=lambda a:ct.c_void_p(a.ctypes.data)
        area=solver()(self.n,self.first,*map(ptr,self.arr),len(self.out),ptr(self.out),ptr(w),ptr(pick),rounds)
        return area,{i:self.tags[k] for i,k in enumerate(pick) if k>=0}

@functools.cache
def solver():
    fn=ct.CDLL(str(Path(__file__).with_name('core.so'))).solve
    fn.restype=ct.c_double
    return fn
