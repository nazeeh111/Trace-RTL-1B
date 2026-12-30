"""Recombine suffixes using the entire residual Boolean relation as the key.

Only the input order and phases and output order and phases may change.
A lookup can miss. A hit must provide a complete truth table witness and
every composed implementation must pass an independent check on the
original domain. No sampled signatures grant permission to splice.
"""
from pathlib import Path
import ctypes as C
from functools import lru_cache
import hashlib
import random
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'expert'))
from phase import (Solution,Problem,axes,step,check,map_all,replay,code as pricing,sha)


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'symmetry.cpp').read_bytes()+pricing().encode())


@lru_cache(None)
def library():
    dll=C.CDLL(str(HERE/'_symmetry.so'))
    dll.standard.argtypes=[C.c_int,C.c_char_p,C.c_void_p]
    dll.standard.restype=C.c_int
    return dll


def project(p,wires):
    n=len(wires)
    check(1<=n<=8 and p.mask.bit_length()<=256 and all(0<=v<=p.mask and not v&~p.mask for v in wires),
          'domain')
    src=b''.join(x.to_bytes(32,'little') for x in (*wires,*p.allowed,p.mask))
    output=C.create_string_buffer(n+1+(1<<n))
    if not library().standard(n,src,output):return None
    raw=output.raw
    return raw[n+1:],raw[1:n+1],raw[0]


@lru_cache(1024)
def restore(table):
    n=len(table).bit_length()-1
    check(1<=n<=8 and len(table)==1<<n and all(0<v<16 for v in table),'projected signatures')
    mask,x=axes(n)
    return Problem(x,tuple(sum(((v>>b)&1)<<i for i,v in enumerate(table)) for b in range(4)),mask)


def trace(p,a):
    """Yield cut, minimal set of prior wires, canonical input literals and relation."""
    n=len(p.inputs)
    values=list(p.inputs)
    for i,j,k in a.gates:values.append(step(i,j,k,values,p.mask))
    used={x>>1 for x in a.roots if x>=0}
    for m in reversed(range(len(a.gates))):
        i,j,k=a.gates[m]
        check(n+m in used,'dead instruction')
        used.remove(n+m)
        used.update((i,j))
        if 2<=len(used)<=8:
            inputs=sorted(used)
            found=project(p,tuple(values[i] for i in inputs))
            check(found is not None,'empty joint fiber')
            table,order,t=found
            yield m,table,tuple(2*inputs[v>>1]+(v&1) for v in order),t


def translate(suffix,roots,lookup,start,source):
    """The bit at lookup[v] denotes source v in the destination coordinates."""
    gates=[]
    for j,(a,b,k) in enumerate(suffix):
        x,y=lookup[a],lookup[b]
        check(0<=x and 0<=y and x>>1!=y>>1,'unknown or tied operand')
        if k==4:
            sign=(x^y)&1
        else:
            k^=(x&1)|((y&1)<<1)
            sign=0
        i,l=x>>1,y>>1
        if i>l:
            i,l=l,i
            if k!=4:k=(k>>1)|((k&1)<<1)
        gates.append((i,l,k))
        lookup[source+j]=2*(start+j)+sign
    return tuple(gates),tuple((lookup[r>>1]^(r&1)) if r>=0 else r for r in roots)


def export(a,n,m,lits,t):
    # Original outputs to canonical outputs.
    index={x>>1:2*i+(x&1) for i,x in enumerate(lits)}
    gates,y=translate(a.gates[m:],a.roots,index,len(lits),n+m)
    if t&4:y=y[::-1]
    roots=(y[0]^(t&1),y[1]^((t>>1)&1))
    return Solution(gates,roots)


def compose(prefix,n,lits,t,suffix):
    index=dict(enumerate(lits))
    gates,y=translate(suffix.gates,suffix.roots,index,n+len(prefix),len(lits))
    roots=(y[0]^(t&1),y[1]^((t>>1)&1))
    if t&4:roots=roots[::-1]
    return Solution(prefix+gates,roots).prune(n)


def independent(p,inputs,view,t):
    """Scalar ground truth, computed without the native grouping routine."""
    n=len(view)
    rows=bytearray([15]*(1<<n))
    for i in range(p.mask.bit_length()):
        if not p.mask>>i&1:continue
        x=sum((((inputs[q>>1]>>i)^q)&1)<<j for j,q in enumerate(view))
        a=0
        for code,v in enumerate(p.allowed):
            if (v>>i)&1:
                bit=((code&1)<<1|code>>1) if t&4 else code
                a|=1<<(bit^(t&3))
        rows[x]&=a
    return bytes(rows)


def test():
    rng=random.Random(377)
    states=0
    conflicts=0
    joins=0
    for b in range(1,9):
        mask,axes0=axes(b)
        for j in range(100):
            n=rng.randint(2,8)
            length=rng.randint(1,9)
            raw=tuple(rng.getrandbits(1<<b) for _ in range(n))
            ops=[]
            for u in range(length):
                a,c=sorted(rng.sample(range(n+u),2))
                ops.append((a,c,rng.randrange(5)))
            form=Solution(tuple(ops),(2*(n+length-1)+rng.randrange(2),rng.randrange(-2,2*(n+length)))).prune(n)
            x,y=form.run(Problem(raw,(mask,0,0,0),mask))
            ok=(mask^(x|y),x&~y,y&~x,x&y)
            allowed=tuple(q|rng.getrandbits(1<<b)&rng.getrandbits(1<<b) for q in ok)
            p=Problem(raw,allowed,mask)
            form.verify(p)
            for m,table,lits,t in trace(p,form):
                suffix=export(form,n,m,lits,t)
                suffix.verify(restore(table))
                check(compose(form.gates[:m],n,lits,t,suffix)==form,'round trip')
                values=list(p.inputs)
                for z in form.gates[:m]:values.append(step(*z,values,p.mask))
                check(independent(p,values,lits,t)==table,'projection')
                states+=1
                # Test a different input order, phase and output order
                # even when standardization chooses no symmetry.
                view=list(lits)
                rng.shuffle(view)
                view=[item^rng.randrange(2) for item in view]
                ori=rng.randrange(8)
                truth=independent(p,values,view,ori)
                sol=export(form,n,m,view,ori).verify(restore(truth))
                check(compose(form.gates[:m],n,view,ori,sol)==form,'signed round trip')
                joins+=1
            projected=project(p,(0,))
            if not all(independent(p,(0,),(0,),0)):
                check(projected is None,'missed conflict')
                conflicts+=1
    check(conflicts>50 and states==joins and states>800,'coverage')
    print('verified',states,'frontiers',joins,'signed permutations',conflicts,'projection conflicts')


if __name__=='__main__':test()
