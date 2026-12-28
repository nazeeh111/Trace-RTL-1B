"""Factor a three-wire ALU contract through a two-bit learned alphabet.

A four-symbol alphabet assigns a carry transition and a readout to each
symbol. Two programmable expressions H(A,B) and K(A,B/H) select a symbol
for every opcode and input pair. The alphabet is shared over all modes.
Both the symbol assignment and the initial-state interpretation may vary
with the opcode. No input row is dropped.
"""
import sys,itertools
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'fabric'))
from mesh import (restore,Relation,library,arm,static,sha,raw,require,cpu,time,resource,random,
       Counter,reference,read,np,stamp,Task,generate,outcome,fetch,db_open,zlib,json,argparse,
       costs,low,apply,variable,lru_cache,C,composition,semantic,code as grammar)
from basis import Block
from symbols import parts,flip,op,basis
from workloads import invert,Rule



def code():return sha(Path(__file__).read_bytes()+(HERE/'codebook.cpp').read_bytes()+grammar().encode())


@lru_cache(None)
def backend():
    f=C.CDLL(str(HERE/'_codebook.so')).codes
    f.argtypes=[C.c_int]*4+[C.c_void_p]*6
    f.restype=C.c_int
    return f


def objectives(rel):
    """For each of two state codings, give the exact legal P,V,Z rows."""
    masks=np.zeros((rel.n,2,4),np.uint16)
    for j,r in enumerate(rel.rules):
        use=rel.style=='steady' or r.emit>>4!=r.emit&15
        active=not r.flag or rel.style=='blank'
        for f in (0,1):
            for l in range(4):
                for x in range(8):
                    p,v,z=x&1,x>>1&1,x>>2
                    for q in ((0,1) if r.transition else (r.origin,)):
                        before=q^f
                        y=active and (z^(use and before))
                        after=before if p else v
                        if y!=((r.emit>>(l+4*q))&1):break
                        if not r.transition and not use:continue
                        want=(r.transition>>(l+4*q)&1) if r.transition else q
                        if after!=(want^f):break
                    else:masks[j,f,l]|=1<<x
    return masks


def shared(cols):
    return sum({'mux':7,'xor':6,'or':3,'and':3}.get(t[0],0)
               for t in set().union(*(set(parts(c)) for c in cols)))


@lru_cache(None)
def decoders(lib):
    # Each role r is (transfer, readout), where the three transfer
    # values mean force 0, copy the carry, and force 1 respectively.
    # Quotient independent polarity choices, but keep order because the
    # second node may read the first. Minimize the decode choice of V on P.
    words=[]
    bills=[]
    for roles in itertools.product(range(6),repeat=4):
        when=tuple(t//2 for t in roles)
        if len(set(when))<3:continue
        if min(tuple(roles[i^k] for i in range(4)) for k in range(4))!=roles:continue
        p=sum(1<<j for j,a in enumerate(when) if a==1)
        z=sum(1<<j for j,a in enumerate(roles) if a&1)
        l=sum(1<<j for j,a in enumerate(when) if a==2)
        choices=[(shared([lib.lower((f,),0) for f in (p,v,z)]),v)
                 for v in range(16) if v&~p==l]
        bill,v=min(choices)
        words.append((p,v,z))
        bills.append(bill)
    return np.array(words,np.uint16),np.array(bills,np.int32)


@lru_cache(None)
def frontier(lib):
    masks,price=costs(lib)
    active=[]
    for j,z in enumerate(masks):
        if np.any(((masks&z)==z)&(masks!=z)&(price<=price[j])):continue
        active.append(j)
    return tuple(np.ascontiguousarray(t[active],np.uint16) for t in (masks,price))


class Alphabet:
    def __init__(self,rel,lib):
        self.rel=rel
        self.lib=lib
        self.bank,self.price=frontier(lib)
        self.lex,self.decoder_price=decoders(lib)
        self.masks=objectives(rel)

    def solve(self,keep=1):
        n=self.rel.n
        r=len(self.lex)
        require(0<keep<=32 and 0<n<=1024 and self.masks.shape==(n,2,4),'bounds')
        count=keep*r*3
        plan=np.empty((count,5),np.int32)
        table=np.empty((count,n),np.int32)
        arrays=(self.bank,self.price,self.lex,self.masks,plan,table)
        require(all(x.flags.c_contiguous for x in arrays),'noncontiguous')
        total=backend()(n,r,len(self.bank),keep,*(v.ctypes.data for v in arrays))
        require(0<=total<=count,'compiled search')
        bill=plan[:total,4]+self.decoder_price[plan[:total,0]]
        return bill,plan[:total],table[:total]

    def lower(self,recipe,witness):
        b,t,i,k,charge=map(int,recipe)
        require(self.price[i]+self.price[k]==charge,'unexpected cap cost')
        data=tuple(int(x) for x in witness)
        m=self.rel.m
        a,v=variable(0),variable(1)
        def node(q,key,x,y):
            labels=tuple((data[j]>>q)&15 for j in self.rel.indices)
            require(all(int(self.bank[key])>>z&1 for z in labels),'outside support')
            return self.lib.lower(labels,m,(x,y))
        left=node(0,i,a,v)
        right=node(4,k,*((a,v),(a,left),(v,left))[t])
        cols=tuple(self.lib.lower((int(f),)*(1<<m),m,(left,right)) for f in self.lex[b])
        # Run an independent forward simulation of every rule, including
        # both carry inputs on arithmetic and terminal instructions.
        choice=tuple((x>>8)<<4 for x in data)
        block=self.rel.check(cols,choice)
        for j,f in enumerate(self.lex[b]):
            first=semantic(left,2,m)
            second=semantic(right,2,m)
            require(semantic(cols[j],2,m)==tuple(apply(int(f),x,y) for x,y in zip(first,second)),
                    'decode mismatch')
        return block

    def proposals(self,w,keep,limit):
        bill,plan,table=self.solve(keep)
        order=bill.argsort(kind='stable')
        unique=set()
        for i in order:
            b=self.lower(plan[i],table[i])
            q=(b.cols,b.initial,b.terminal,b.gate,b.enable)
            if q in unique:continue
            unique.add(q)
            yield b,dict(bill=int(bill[i]),design=plan[i].tolist(),witness=table[i].tolist(),
                charged=shared(b.cols),score=composition(b,w))
            if len(unique)==limit:break


def run(a):
    lib=library()
    print('library',len(lib.bank),len(frontier(lib)[0]),'codes',len(decoders(lib)[0]),flush=True)
    book=read(a.book)
    bins=Counter()
    wall=time.monotonic()
    for j in range(a.start,a.end):
        t=cpu()
        r=book['parts']['train'][j]
        rel=Relation(restore(r),a.style if a.style!='shuffle' else arm(r))
        ref,fixed=static(rel,lib)
        net=Alphabet(rel,lib)
        start=cpu()
        bill,plan,table=net.solve(a.keep)
        build=cpu()-start
        w=r['width']
        original=composition(fixed,w)
        values=list(net.proposals(w,a.keep,a.limit))
        pool={}
        for block in [fixed]+[b for b,x in values if a.verify]:
            g=block.graph(w,'bk')
            pool[sha(g.binary())]=g
        if a.verify:
            checker,y=reference(rel.values,w)
            for g in pool.values():require(checker.load(g)==y,'end to end')
        result=Counter(n=1,possible=bool(values),solutions=len(plan),options=len(values),
                       feasible=build,proof=len(pool) if a.verify else 0)
        if values:
            champion=min(values,key=lambda pair:pair[1]['score'])
            best=champion[1]
            node=best['score'][0]
            result.update(better=node<original[0],worse=node>original[0],priced=bill.min()<ref,
                        gain=100*(1-node/original[0]),first=100*(1-values[0][1]['score'][0]/original[0]))
        result.update(cpu=cpu()-t)
        bins.update(result)
        if j-a.start<6 or (j+1-a.start)%128==0:
            print(j,rel.style,len(plan),ref,original[0],[(x['design'],x['bill'],x['score'][0])
                    for b,x in values[:1]],round(build,5),flush=True)
    print(dict(bins),round(time.monotonic()-wall,2),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('--style',default='shuffle',choices=['steady','blank','free','shuffle'])
    p.add_argument('--verify',action='store_true')
    for k,d in dict(start=0,end=32,keep=1,limit=6).items():p.add_argument('--'+k,type=int,default=d)
    run(p.parse_args())
