"""Assign physical gate polarities to a proposed binary program.

The reference implementation and witness checker enumerate actual cell
truth tables independently of the native De Morgan search. Prices apply
only inside this local grammar, never to a final technology-mapped design.
"""
from cell_labels import (HERE,check,prices,independent,sha,version as cost_version,
                         axes,Problem,step)
from specification import Solution
from functools import lru_cache
from pathlib import Path
import ctypes as C
import numpy as np
import random
import time
import json


def code():return sha(Path(__file__).read_bytes()+(HERE/'phase.cpp').read_bytes()+cost_version().encode())


@lru_cache(None)
def native():
    dll=C.CDLL(str(HERE/'_phase.so'))
    data=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    dll.phases.argtypes=[C.c_int,data,data,data]
    dll.phases.restype=C.c_int
    return dll


def map_all(batch):
    b=len(batch)
    check(1<=b<=262144,'phase batch size')
    src=np.zeros((b,34),np.int32)
    out=np.zeros((b,12),np.int32)
    for i,(n,a) in enumerate(batch):
        values=[n,len(a.gates),*a.roots,*(v for gate in a.gates for v in gate)]
        check(len(a.roots)==2 and len(values)==4+3*len(a.gates) and len(values)<=34
              and all(isinstance(v,int) and -2<=v<64 for v in values),'phase program format')
        src[i,:len(values)]=values
    lib=prices()
    check(lib.shape==(7,) and native().phases(b,src,lib,out)==1,'phase assignment')
    return out


def replay(p,a,record):
    """Check every emitted cell, polarity and use of an inverter."""
    wires=list(p.inputs)
    m=p.mask
    expected,mask,*ops=map(int,record)
    need=0
    phases=0
    price=0
    lib=prices()
    def read(code):
        nonlocal need
        if code<0:return m if code&1 else 0
        i=code>>1
        if ((phases>>i)^code)&1:
            need|=1<<i
            return wires[i]^m
        return wires[i]
    logic=list(p.inputs)
    for (i,j,k),value in zip(a.gates,ops[:len(a.gates)],strict=True):
        gate=value>>3
        inputs=(value>>1)&3
        phase=value&1
        x=read(2*i+(inputs&1))
        y=read(2*j+(inputs>>1))
        check(1<=gate<=6,'unknown operator')
        output=(x&y,m^(x&y),x|y,m^(x|y),x^y,m^x^y)[gate-1]
        phases|=phase<<len(wires)
        wires.append(output)
        logic.append(step(i,j,k,logic,m))
        check(output^(m*phase)==logic[-1],'cell mismatch')
        price+=int(lib[gate])
    check(tuple(map(read,a.roots))==a.run(p) and need==mask,'phase mismatch')
    check(price+mask.bit_count()*int(lib[0])==expected,'incorrect assignment price')
    a.verify(p)
    return expected


def test():
    start=time.process_time()
    rng=random.Random(5117)
    batch=[]
    for d in range(11):
        for i in range(80 if d<4 else 16 if d==4 else 150):
            n=rng.randint(2,8)
            gates=[]
            for j in range(d):
                u,v=sorted(rng.sample(range(n+j),2))
                gates.append((u,v,rng.randrange(5)))
            roots=tuple(rng.randrange(-2,2*(n+d)) for _ in range(2))
            a=Solution(tuple(gates),roots)
            batch.append((n,a))
    result=map_all(batch)
    checked=0
    for (n,a),row in zip(batch,result,strict=True):
        m,x=axes(n)
        p=Problem(x,(m,m,m,m),m)
        value=replay(p,a,row)
        if len(a.gates)<=4:
            check(value==independent(n,a.gates,a.roots),'price disagreement')
            checked+=1
    for q in [Solution(((0,2,0),),(2,3)),Solution((),(2,6)),Solution(((0,1,5),),(2,3))]:
        try:map_all([(2,q)])
        except ValueError:continue
        raise AssertionError('malformed program accepted')
    print(json.dumps(dict(replayed=len(batch),compared=checked,cpu=time.process_time()-start)))


if __name__=='__main__':test()
