"""Explore the inverse images of whole carry-and-readout machines."""
from decoder import Tree,space,canonical,support,PORTS,SHIFTS,C,Path,dataclass,lru_cache,code as decoder
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'latent'))
from algebra import (sha,raw,require,cpu,np,carries,execute,action,CODES,LABELS,lut,semantic,Block,
        Relation,Task,library,read,restore,invert,arm,contract,base,gate_seeds,resource,
        argparse,itertools,Counter,random,reference,json,db_open,fetch,time,outcome,zlib,stamp,
        composition,code as algebra)
from program import op,scalar,variable,basis,GATES,arrays,transitions
import ctypes as ct


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'expand.cpp').read_bytes()+
           (decoder()+algebra()).encode())


@lru_cache(1)
def native():
    lib=ct.CDLL(str(HERE/'_expand.so'))
    for m,n,k in [('filter',2,4),('decode',5,12)]:
        f=getattr(lib,m)
        f.argtypes=[ct.c_int]*n+[ct.c_void_p]*k
        f.restype=ct.c_int
    return lib


@lru_cache(1)
def words():
    require(sys.byteorder=='little','unsupported byte order')
    buf=b''.join(x.word.to_bytes(16,'little') for x in space())
    return np.frombuffer(buf,np.uint32).reshape(-1,4)


def pointers(*xs):
    require(all(t.flags.c_contiguous for t in xs),'strided inputs')
    return [t.ctypes.data for t in xs]


@dataclass(frozen=True,slots=True)
class Machine(Block):
    encoding:int
    decoder:Tree

    def wires(self,ctrl,inputs,tree):
        a,b=inputs
        g=ctrl.g
        p,v,z=ctrl.column(self.cols,inputs)
        start=ctrl.signal(self.initial)
        state=carries(g,start,p[:-1],v[:-1],tree,self.encoding)
        side=ctrl.signal(self.enable)
        ys=[self.decoder.lower(g,(x,y,c,i,j,k,side))
            for x,y,c,i,j,k in zip(a,b,state,p,v,z,strict=True)]
        return ys,p,v,state

    def render(self,ctrl,words,tree,policy=None,extra=None):
        require(not policy,'mixed cells not supported')
        g=ctrl.g
        a,b=words
        ys,p,v,state=self.wires(ctrl,words,tree)
        if extra is not None:
            clip=ctrl.choose(extra)
            ys=[g.AND(clip,y) for y in ys]
        if any(t is not None for t in self.terminal):
            pin=(a[-1],b[-1],state[-1])
            last=ctrl.choose(lut(g,t,pin) if t is not None else 0 for t in self.terminal)
            ys[0]=g.OR(ys[0],last)
        return ys


def inspect(rel,k,tree,cols,branches):
    # This check does not call the C++ projector or product solver.
    # The truth interpreter and induction over the set of reachable
    # physical states must establish the result for arbitrary width.
    p,v,z=[semantic(e,2,rel.m) for e in cols]
    hot=tree.word
    init=[]
    end=[]
    enable=[]
    for j,t in enumerate(rel.values):
        kind=branches[rel.indices[j]]
        state,side=kind%3,kind//3
        require(0<=kind<6 and not (t.transition and state==2),'state')
        start=(t.origin^state) if t.transition else state&1
        init.append(start)
        end.append((invert(t).end if state else t.end) if t.flag else None)
        enable.append(side)
        for physical in (0,1) if t.transition or state==2 else (start,):
            math=physical^state if t.transition else t.origin
            for row in range(4):
                index=sum(((x[j]>>row)&1)<<i for i,x in enumerate((p,v,z)))
                emit=(hot>>(index+8*(row+4*physical+8*side)))&1
                after=action(CODES[k][index&3],physical)
                ref=t.emit>>(row+4*math)&1
                require(emit==ref and not (t.flag and emit),'wrong output')
                if t.transition:
                    require(after^state==(t.transition>>(row+4*math)&1),'incorrect transition')
                elif state!=2:require(after==start,'not invariant')
                if t.flag:require((end[-1]>>(row+4*physical)&1)==(t.end>>(row+4*math)&1),'terminal')
    return Machine(tuple(cols),'coupled',tuple(init),tuple(end),(1,)*len(init),tuple(enable),
                   tuple(branches),k,tree)


class Program:
    def __init__(self,values,k,lib):
        rel=Relation(values,'free')
        self.rel=rel
        n=rel.n
        require(1<=n<=96 and 0<=k<len(CODES) and all((0<=t.emit<256 and 0<=t.transition<256
                  and (t.transition or (not t.flag and t.emit%17==0))) for t in rel.rules),'input rules')
        self.lib=lib
        task=Task(rel,lib)
        self.bank,self.price=task.bank,task.price
        self.encoding=k
        self.alphabet=np.array(CODES[k],np.int32)
        self.rules=np.array([(t.transition,t.emit) for t in rel.rules],np.int32)

    def eligible(self):
        table=words()
        indices=np.empty(len(table),np.int32)
        n=native().filter(self.rel.n,len(table),*pointers(self.rules,self.alphabet,table,indices))
        require(0<=n<=len(indices),'readout count')
        return indices[:n].copy()

    def run(self,ids,paths=None):
        size=len(ids)
        n=self.rel.n
        ids=np.array(ids,np.int32)
        require(0<size<=160000 and ids.shape==(size,) and np.min(ids)>=0 and np.max(ids)<len(space()),
                   'candidate identities')
        truth=words()[ids]
        seq=np.empty((size,0),np.int32) if paths is None else arrays(paths)
        require(seq.dtype==np.int32 and seq.ndim==2 and seq.shape[0]==size and seq.shape[1]<=12,'length')
        rows=np.zeros((size,18+2*n),np.int32)
        meta=np.zeros((size,16),np.float32)
        pv=np.zeros((size,n,6),np.uint32)
        lib=native()
        data=(*pointers(self.rules,self.alphabet,truth,self.bank,self.price,*transitions(),seq,rows,meta,pv),)
        m=lib.decode(n,size,len(self.bank),len(GATES),seq.shape[1],*data)
        require(m>=0 and int((rows[:,0]>=0).sum())==m,'readout solver '+str(m))
        return rows,meta,pv

    def lower(self,index,path,row):
        path=tuple(map(int,path))
        require(0<=row[0]==sum(row[6:9])+sum(GATES[k].cost for k in path)
                and 0<=row[2]<=row[1]==min(row[12:18]),'decomposition')
        m=self.rel.m
        terms=list(map(int,row[18::2]))
        choices=list(map(int,row[19::2]))
        full=basis(m)[0]
        cols=[]
        for j in range(3):
            digits=tuple((terms[i]>>(4*j))&15 for i in self.rel.indices)
            require(all(int(row[3+j])>>v&1 for v in digits),'bad leaf')
            cols.append(self.lib.lower(digits,m))
        for pos in reversed(range(len(path))):
            gate=GATES[path[pos]]
            word=sum(((choices[i]>>(3+pos))&1)<<j for j,i in enumerate(self.rel.indices))
            cols[gate.out]=gate.emit(cols+[variable(0),variable(1),scalar(word)],full)
        return inspect(self.rel,self.encoding,space()[index],tuple(cols),tuple(v&7 for v in choices))


def sample(a):
    t=cpu()
    lib=library()
    bank=read(a.book)
    rng=random.Random(882)
    print('grammar',len(space()),words().shape,round(cpu()-t,3),flush=True)
    for i in range(a.start,a.end):
        row=bank['parts']['train'][i]
        data=restore(row)
        w=row['width']
        for k in a.codes:
            p=Program(data,k,lib)
            u,y=reference(data,w)
            start=cpu()
            pool=p.eligible()
            ids=pool[:a.count] if a.count else pool
            pre=cpu()
            arr,meta,z=p.run(ids)
            solver=cpu()
            fees=np.array([space()[j].cost for j in ids])
            require((arr[:,0]>=0).all(),'missed feasible relation')
            usable=arr[:,0]+fees
            best=usable.argsort(kind='stable')[:a.verify]
            paths=[(rng.randrange(len(GATES)),) for _ in range(28)]+[
               tuple(rng.randrange(len(GATES)) for _ in range(2)) for j in range(28)]
            select=[int(ids[rng.randrange(len(ids))]) for _ in paths]
            alt,_,_=p.run(select,paths)
            checks=0
            fixed=p.run([ids[j] for j in best])[0]
            require((fixed==arr[best]).all(),'batch dependence')
            for id_,path,r in [(ids[j],(),arr[j]) for j in best]+list(zip(select,paths,alt,strict=True)):
                if r[0]<0:continue
                b=p.lower(id_,path,r)
                graph=b.graph(w,'bk')
                if len(u.nodes)>200000:
                    del u
                    u,y=reference(data,w)
                require(u.load(graph)==y,'original mismatch')
                checks+=1
            print(i,k,w,p.rel.n,len(pool),len(ids),len(set(x.tobytes() for x in z)),
                int(usable.min()),checks,round(pre-start,4),round(solver-pre,4),
                round(cpu()-start,4),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('--codes',type=int,nargs='+',default=[2,0,3])
    for k,v in dict(start=0,end=3,count=0,verify=6).items():p.add_argument('--'+k,type=int,default=v)
    sample(p.parse_args())
