"""Technology-independent Boolean DAG. Literal 0 is false, inversion flips bit 0."""
from __future__ import annotations
from collections import Counter
from functools import reduce
from heapq import heappush, heappop, heapify
from io import BytesIO
import re


def chunks(seq, n):
    return [seq[i:i+n] for i in range(0,len(seq),n)]


def balanced(seq, func, zero=0):
    seq=list(seq)
    while len(seq)>1:
        seq=[func(a,b) for a,b in zip(seq[::2],seq[1::2])]+([seq[-1]] if len(seq)%2 else [])
    return seq[0] if seq else zero


def pack(n):
    assert n>=0
    result=bytearray()
    while n>127:
        result.append((n&127)|128)
        n>>=7
    result.append(n)
    return result


def unpack(f):
    x=0
    for i in range(5):
        v=f.read(1)[0]
        x|=(v&127)<<(7*i)
        if not v&128:return x
    raise ValueError('bad AIGER delta')


class Graph:
    def __init__(self,n):
        self.n=n
        self.gates=[None]*(n+1)
        self.level=[0]*(n+1)
        self.hash={}
        self.out=[]
        self.wide={}
        self.must={}

    def add(self,a,b):
        lit=len(self.gates)*2
        if lit>=400000:raise ValueError('too large')
        self.gates.append((a,b))
        self.level.append(1+max(self.level[a>>1],self.level[b>>1]))
        return lit

    def AND(self,a,b):
        if a>b:a,b=b,a
        if a==0 or a==b^1:return 0
        if a==1 or a==b:return b
        key=(a,b)
        hit=self.hash.get(key)
        if hit is not None:return hit
        lit=self.add(a,b)
        self.hash[key]=lit
        return lit

    def OR(self,a,b):
        return self.AND(a^1,b^1)^1

    def XOR(self,a,b):
        phase=(a^b)&1
        a&=~1
        b&=~1
        return self.AND(self.OR(a,b),self.AND(a,b)^1)^phase

    def MUX(self,s,a,b):
        if a==b:return a
        if a==b^1:return self.XOR(a,s)
        return self.OR(self.AND(s^1,a),self.AND(s,b))

    def ALL(self,xs):
        return balanced(sorted(set(xs)),self.AND,1)

    def ANY(self,xs):
        return self.ALL(x^1 for x in xs)^1

    def parity(self,xs):
        return balanced(xs,self.XOR)

    def support(self,v):
        v>>=1
        if v in self.wide:return self.wide[v]
        if v==0:return frozenset()
        if v<=self.n:return frozenset((v,))
        x,y=self.gates[v]
        a,b=self.support(x),self.support(y)
        roots=a|b if a is not None and b is not None else None
        self.wide[v]=roots if roots is not None and len(roots)<=14 else None
        return self.wide[v]

    def tables(self,vals):
        roots=set()
        for v in vals:
            supp=self.support(v)
            if supp is None:return None
            roots.update(supp)
        if len(roots)>14:return None
        limit=1<<len(roots)
        mask=(1<<limit)-1
        tbl={0:0}
        for i,k in enumerate(sorted(roots)):
            m=(1<<(1<<i))
            tbl[k]=mask//(m+1)*m
        def get(v):
            k=v>>1
            if k not in tbl:
                a,b=self.gates[k]
                tbl[k]=get(a)&get(b)
            return tbl[k]^(mask if v&1 else 0)
        return mask,[(v*2,tbl[v]) for v in sorted(roots)],[get(v) for v in vals]

    def mandatory(self,v):
        # Simple implications survive even on wide decode buses.
        if v in self.must:return self.must[v]
        if v>>1<=self.n:return frozenset((v,))
        a,b=self.gates[v>>1]
        if v&1:
            literals=self.mandatory(a^1)&self.mandatory(b^1)
        else:
            literals=self.mandatory(a)|self.mandatory(b)
        if len(literals)>128:literals=frozenset()
        self.must[v]=literals
        return literals

    def separates(self,low,high):
        high_set=self.mandatory(high)
        return next((v^1 for v in sorted(self.mandatory(low)) if v^1 in high_set),None)

    def disjoint(self,vals):
        tt=self.tables(vals)
        if tt is None:
            if len(vals)>64:return False
            return all(self.separates(a,b) is not None for i,a in enumerate(vals) for b in vals[i+1:])
        union=0
        for x in tt[2]:
            if union&x:return False
            union|=x
        return True

    def separator(self,low,high,default):
        # Find a separator between disjoint care sets. Project first
        # onto a literal, then onto pairs of literals. Values outside
        # low | high do not affect any observable output.
        tt=self.tables([low,high])
        if tt is None:
            alt=self.separates(low,high)
            return default if alt is None else alt
        mask,roots,(a,b)=tt
        if a&b:return default
        if not a:return 1
        if not b:return 0
        bits=[(v^s,x^(mask if s else 0)) for v,x in roots for s in [0,1]]
        for v,x in bits:
            if not x&a and not (mask^x)&b:return v
        if self.level[default>>1]<=1:return default
        for i,(v,x) in enumerate(bits):
            for u,y in bits[i+1:]:
                z=x&y
                if not z&a and not (mask^z)&b:return self.AND(v,u)
                if not z&b and not (mask^z)&a:return self.AND(v,u)^1
                if not ((x^y)&a) and not ((mask^x^y)&b):return self.XOR(v,u)
        return default

    def prune(self):
        used=set(x>>1 for x in self.out)
        for k in range(len(self.gates)-1,self.n,-1):
            if k in used:
                a,b=self.gates[k]
                used.add(a>>1)
                used.add(b>>1)
        new=Graph(self.n)
        ids=list(range(self.n+1))
        def tr(v):return (ids[v>>1]<<1)^(v&1)
        for k,pair in enumerate(self.gates[self.n+1:],self.n+1):
            if k in used:
                a,b=pair
                ids.append(new.add(tr(a),tr(b))>>1)
            else:ids.append(None)
        new.out=[tr(x) for x in self.out]
        return new

    def binary(self):
        o=BytesIO()
        m=len(self.gates)-1
        o.write(f'aig {m} {self.n} 0 {len(self.out)} {m-self.n}\n'.encode())
        for x in self.out:o.write(f'{x}\n'.encode())
        for k,g in enumerate(self.gates[self.n+1:],self.n+1):
            a,b=sorted(g)
            o.write(pack(k*2-b))
            o.write(pack(b-a))
        for kind,n in [('i',self.n),('o',len(self.out))]:
            for k in range(n):o.write(f'{kind}{k} {kind}_{k}\n'.encode())
        return o.getvalue()+b'c\n'

    @classmethod
    def load(cls,raw,n_in,n_out):
        f=BytesIO(raw)
        head=f.readline().split()
        assert len(head)==6 and head[0]==b'aig'
        m,n,l,q,a=map(int,head[1:])
        assert l==0 and m==n+a and (n,q)==(n_in,n_out)
        g=cls(n)
        g.out=[int(f.readline()) for _ in range(q)]
        for k in range(n+1,m+1):
            hi=k*2-unpack(f)
            lo=hi-unpack(f)
            if not 0<=lo<=hi<k*2:raise ValueError('bad AIGER')
            g.add(lo,hi)
        expected={f'{kind}{k} {kind}_{k}' for kind,n in [('i',n),('o',q)] for k in range(n)}
        names=set()
        for line in f:
            if line==b'c\n':break
            names.add(line.decode().strip())
        if names!=expected:raise ValueError('ABC changed port order')
        return g

    def score(self):
        count=len(self.gates)-self.n-1
        return count, max(self.level[x>>1] for x in self.out)

    def verilog(self,top,ports,recover=True):
        def esc(x):
            return x if re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9_$]*',x) else '\\'+x+' '
        label='__opt'
        while any(name.startswith(label) for name in ports):label+='_'
        lines=['module '+esc(top)+'('+', '.join(map(esc,ports))+');']
        names=["1'b0"]
        sinks=[]
        for key,p in ports.items():
            name=esc(key)
            size=len(p['bits'])
            lo=p.get('offset',0)
            hi=lo+size-1
            if p.get('upto'):lo,hi=hi,lo
            scalar=size==1 and 'offset' not in p and not p.get('upto')
            dims='' if scalar else f'[{hi}:{lo}] '
            signed='signed ' if p.get('signed') else ''
            lines.append(p['direction']+' '+signed+dims+name+';')
            order=range(lo,hi+(1 if hi>=lo else -1),1 if hi>=lo else -1)
            vec=[name if scalar else f'{name}[{i}]' for i in order]
            if p['direction']=='input':names.extend(vec)
            elif p['direction']=='output':sinks.extend(vec)
            else:raise ValueError('bidirectional')
        assert len(names)==self.n+1 and len(sinks)==len(self.out)
        def expr(x):
            if x in (0,1):return "1'b"+str(x)
            return ('~' if x&1 else '')+names[x>>1]
        used=set(x>>1 for x in self.out)
        operations={}
        def parse(a,b):
            if recover and a&b&1 and min(a,b)>>1>self.n:
                left=self.gates[a>>1]
                right=self.gates[b>>1]
                for j,x in enumerate(left):
                    for k,y in enumerate(right):
                        if x!=y^1:continue
                        u,v=left[1-j],right[1-k]
                        if u==v^1:return '^',[x,u]
                        return '?',[x,u^1,v^1]
            return '&',[a,b]
        for k in range(len(self.gates)-1,self.n,-1):
            if k not in used:continue
            op,ins=parse(*self.gates[k])
            operations[k]=op,ins
            used.update(x>>1 for x in ins)
        for k in range(self.n+1,len(self.gates)):
            name=f'{label}{k}'
            names.append(name)
            if k not in used:continue
            op,ins=operations[k]
            terms=list(map(expr,ins))
            value=(' '.join([terms[0],'?',terms[1],':',terms[2]])) if op=='?' else (' '+op+' ').join(terms)
            lines.append(f'wire {name} = {value};')
        for y,v in zip(sinks,self.out):
            lines.append(f'assign {y} = {expr(v)};')
        return '\n'.join(lines+['endmodule',''])
