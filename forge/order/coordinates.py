"""Change coordinates of a Boolean cut before building a shared diagram.

Let y_i = x_i XOR p(x_without_i). Other wires are unchanged. This map is
its own inverse. Every signed two-literal product is allowed, plus a wire
or no change. We pay for p and the XOR even if the final AIG shares them.
The teacher optimizes *one* reversible substitution and the subsequent
variable order, under an additive proxy. No cell areas enter its labels.
"""
from cofactors import ROOT,HERE,key,np,axes,construct,FIELDS,ctypes,lru_cache
from pathlib import Path
from itertools import combinations

def signature():return key(Path(__file__),HERE/'coordinates.cpp')

@lru_cache(None)
def library():
    f=ctypes.CDLL(str(HERE/'libcoordinates.so')).coordinates
    f.argtypes=[ctypes.c_int]*4+[np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS'),
                                  np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')]
    f.restype=ctypes.c_int
    return f

@lru_cache(None)
def actions(n):
    if not 3<=n<=9:raise ValueError('width')
    out=[(-1,-1,-1,0)]
    for i in range(n):
        for j in range(n):
            if i!=j:out.append((i,j,-1,0))
    for i in range(n):
        for j,k in combinations([l for l in range(n) if i!=l],2):
            for sign in range(4):out.append((i,j,k,sign))
    return tuple(out)

@lru_cache(None)
def permutations(n):
    ids=np.arange(1<<n,dtype=np.int32)
    i,j,k,p=np.array(actions(n),np.int32).T[:,:,None]
    bit=lambda a:(ids>>np.maximum(0,a))&1
    gate=np.where(j<0,0,np.where(k<0,bit(j),(bit(j)^(p&1))&(bit(k)^(p>>1))))
    coords=ids^(gate<<np.maximum(i,0))
    if not np.all(np.take_along_axis(coords,coords,axis=1)==ids):raise ArithmeticError('not reversible')
    return coords,np.where(i<0,0,np.where(k<0,6,10)).ravel().astype(np.int32)

def transport(n,roots,subset=None):
    if not 1<=len(roots)<=96 or any(x<0 or x.bit_length()>1<<n for x in roots):
        raise ValueError('truth table')
    order,fee=permutations(n)
    if subset is not None:
        ids=np.asarray(subset)
        if ids.ndim!=1 or len(ids)==0 or not np.issubdtype(ids.dtype,np.integer) or (
            ids.min()<0 or ids.max()>=len(order)):raise ValueError('action subset')
        order=order[ids];fee=fee[ids]
    size=(1<<n)//8
    raw=np.frombuffer(b''.join(int(x).to_bytes(size,'little') for x in roots),np.uint8).reshape(len(roots),size)
    src=np.unpackbits(raw,axis=1,bitorder='little')
    data=np.empty((len(order),len(roots),size),np.uint8)
    for start in range(0,len(order),64):
        values=src[:,order[start:start+64]].transpose(1,0,2)
        data[start:start+64]=np.packbits(values,axis=-1,bitorder='little')
    return data,fee

def evaluate(n,roots,*,full=False,subset=None):
    raw,fee=transport(n,roots,subset)
    out=np.empty((len(raw),FIELDS*n+n+1),np.int32)
    if library()(n,len(roots),len(raw),int(full),raw,out):raise ArithmeticError('coordinates')
    desc=out[:,:FIELDS*n].reshape(len(raw),n,FIELDS)
    return desc,out[:,FIELDS*n]+fee,out[:,FIELDS*n+1:]

def converted(n,roots,action):
    raw,fee=transport(n,roots,[action])
    return tuple(int.from_bytes(row,'little') for row in raw[0]),int(fee[0])

def diagram(g,pins,roots,action,order):
    n=len(pins)
    transformed,fee=converted(n,roots,action)
    i,j,k,p=actions(n)[action]
    wires=list(pins)
    if i!=-1:
        d=wires[j]
        if k!=-1:d=g.AND(d^(p&1),wires[k]^(p>>1))
        wires[i]=g.XOR(wires[i],d)
    return construct(g,wires,transformed,order)
