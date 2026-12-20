"""Boolean matching under the pinned Nangate library and a signed cut cover.

Construct the table locally from the checked Liberty plus the same gate truth
semantics as the correspondence verifier. The analytic mapper ignores larger
cuts, pin timing and wiring. Its outputs are only inputs to the neural network.
"""
from pathlib import Path
from functools import lru_cache
import sys,itertools,re,ctypes as ct
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
for k in ('credit','agent','recover'):
    if str(ROOT/k) not in sys.path:sys.path.append(str(ROOT/k))
from ledger import LIB_HASH,cell,areas,sha,Graph
from representation import describe,join

def classes():
    for name,value in sorted(areas().items()):
        if not name.endswith('_X1'):continue
        tag=name[:-3]
        if re.fullmatch('N?(AND|OR)[234]',tag):size,kind=int(tag[-1]),2 if tag.startswith('N') else 3
        elif re.fullmatch('[AO][AO]I[1-4]+',tag):size,kind=sum(map(int,tag[3:])),4
        elif tag in ('XOR2','XNOR2'):size,kind=2,5
        elif tag=='MUX2':size,kind=3,6
        else:continue
        if 2<=size<=4:yield name,size,kind,round(1000*value)

@lru_cache(None)
def table():
    choices={}
    for name,count,typ,cost in classes():
        for perm in itertools.permutations(range(count)):
            for phase in range(1<<count):
                g=Graph(count)
                z=cell(g,name,[2*(i+1)+((phase>>i)&1) for i in perm])
                mask,_,out=g.tables([z])
                if mask!=(1<<(1<<count))-1:raise ArithmeticError('library support')
                key=(count-1)*65536+out[0]
                row=choices.setdefault(key,{})
                row[phase]=min(row.get(phase,(10**9,99)),(cost,typ))
    entries=[]
    offset=np.zeros(4*65536+1,dtype=np.int32)
    for key,row in sorted(choices.items()):
        for phase,(cost,typ) in sorted(row.items()):entries.append([phase,typ,cost])
        offset[key+1]=len(row)
    np.cumsum(offset,out=offset)
    kernel=ct.CDLL(str(Path(__file__).resolve().with_name('cover.so')))
    kernel.cover.argtypes=[ct.c_int]*3+[ct.c_void_p]*4+[ct.c_int,ct.c_float,ct.c_float,ct.c_int,ct.c_void_p,ct.c_void_p]
    kernel.cover.restype=ct.c_int
    return kernel,offset,np.asarray(entries,dtype=np.int32),areas()['INV_X1']

def coverage(g,penalty=.05,turns=3):
    native,idx,lib,inv=table()
    count=len(g.gates)
    pairs=np.zeros((count,2),dtype=np.int32)
    if count>g.n+1:pairs[g.n+1:]=g.gates[g.n+1:]
    out=np.ascontiguousarray(g.out,dtype=np.int32)
    obs=np.zeros((count,2,16),np.float32)
    selected=np.zeros((count,2,4),np.int32)
    if out.ndim!=1 or native.cover(count,g.n,len(out),pairs.ctypes.data,out.ctypes.data,
            idx.ctypes.data,lib.ctypes.data,len(lib),inv,penalty,turns,obs.ctypes.data,selected.ctypes.data)!=1:
        raise ValueError('ineligible network')
    return obs,selected

def annotation(g):
    x=describe(g)
    return x,*coverage(g)

def merge(items):
    import torch
    raw,obs,selected=zip(*items)
    sizes=[len(s) for s in obs]
    data=join(raw)
    start=np.cumsum([0]+sizes[:-1])
    pins=np.concatenate(selected).reshape(-1,4)
    shift=np.repeat(start*2,np.asarray(sizes)*2)
    index=pins+shift[:,None]
    return (*data,torch.from_numpy(np.concatenate(obs).reshape(-1,16)),
            torch.from_numpy(index),torch.from_numpy((pins!=0).astype(np.float32)))

class Analytic:
    def __call__(self,g):
        ref,_=coverage(g)
        charges=ref[:,:,0].sum(1)
        return float(charges.sum()),None,charges
    def batch(self,graphs):return [self(g) for g in graphs]

def check():
    import random,time
    rng=random.Random(204301)
    t=time.process_time()
    lookup={}
    for name,n,typ,cost in classes():
        lookup.setdefault((n,typ,cost),[]).append(name)
    checked=0
    for count in (4,5,8,9):
        for ex in range(25):
            g=Graph(count)
            for u in range(68):
                a,b,c=rng.sample(range(1,len(g.gates)),3)
                flip=lambda v:2*v+rng.randrange(2)
                if u%6:g.AND(flip(a),flip(b))
                elif u%12:g.MUX(flip(a),flip(b),flip(c))
                else:g.XOR(flip(a),flip(b))
            g.out=[2*x+rng.randrange(2) for x in range(len(g.gates)-8,len(g.gates))]
            g=g.prune()
            fe,pins=coverage(g)
            values=[0]
            m=(1<<(1<<g.n))-1
            for i in range(g.n):
                v=1<<(1<<i)
                values.append(m//(v+1)*v)
            def val(i):return values[i>>1]^(m if i&1 else 0)
            for a,b in g.gates[g.n+1:]:values.append(val(a)&val(b))
            fe=fe.reshape(-1,16);pins=pins.reshape(-1,4)
            used=set(g.out);todo=list(g.out)
            while todo:
                u=todo.pop()
                for v in pins[u].tolist():
                    if v and v not in used:todo.append(v);used.add(v)
            for u in range(2,len(pins)):
                if bool(fe[u,1])!=(u in used):raise ArithmeticError('inconsistent demand')
                cols=[v for v in pins[u].tolist() if v]
                if not cols:
                    if u%2 or u>>1>g.n:raise ArithmeticError('missing driver')
                    continue
                cost=round(float(fe[u,2])*1000)
                typ=int(fe[u,8:14].argmax())+1
                if typ==1:
                    if cols!=[u^1] or cost!=round(1000*areas()['INV_X1']):raise ArithmeticError('inverter')
                    continue
                names=lookup[len(cols),typ,cost]
                if not all(0<(p>>1)<(u>>1) for p in cols):raise ArithmeticError('not a cut')
                # Evaluate each gate in all legal pin orders on the full
                # graph truth vectors, independently from C++ cut extension.
                good=False
                for name in names:
                    ref=Graph(len(cols))
                    z=cell(ref,name,[2*(i+1) for i in range(len(cols))])
                    for order in itertools.permutations(cols):
                        vals=[0]+[val(p) for p in order]
                        def read(x):return vals[x>>1]^(m if x&1 else 0)
                        for a,b in ref.gates[len(cols)+1:]:vals.append(read(a)&read(b))
                        if val(u)==read(z):good=True;break
                    if good:break
                if not good:raise ArithmeticError('incorrect semantic cover')
                checked+=1
    print('signed virtual mappings',checked,'CPU',round(time.process_time()-t,4))
if __name__=='__main__':check()
