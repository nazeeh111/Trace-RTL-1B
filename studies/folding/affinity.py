"""Price a simultaneous choice of all cofactor connections.

A switch is shared by every lane that requests a literal pair, including
its complement. Competitors in the same row or column cannot be selected
together. These features depend only on the table to be implemented.
"""
from fold import (raw,sha,check,Path,ROOT,lru_cache,code as decoder,np,view,
                  assign,Table,DP,realize,summary,restore,read,Counter,time,json)
import math

F=23


def code():return sha(Path(__file__).read_bytes()+decoder().encode())


class Puzzle:
    def __init__(self,t,pivot,change=0):
        self.t=t
        self.p=pivot
        self.change=change
        a,b=view(t.data,pivot,change)
        self.left=a
        self.right=b
        m,n=a.shape
        self.n=n
        check(n<=96 and m<=256 and t.inputs<16384,'matching problem')
        # Code zero denotes a forward connection. A row in the following
        # tensor represents every way to match a particular lane.
        ua=a.T[:,None,:]
        vb=b.T[None,:,:]
        sign=ua&1
        z=((ua>>1)<<16)|(vb^sign)
        ids,self.i=np.unique(np.where(ua==vb,-1,z),return_inverse=True)
        self.index=self.i.reshape(n*n,m)
        self.codes=ids
        self.free=ids<0

    def action(self,perm):return self.p,self.change,list(map(int,perm))

    def bits(self,perm):
        return self.index[np.arange(self.n)*self.n+perm]

    def price(self,perm):
        q=self.bits(perm)
        return int((~self.free[np.unique(q)]).sum()+(perm!=np.arange(self.n)).sum())

    def edges(self):
        n=self.n
        r=n*n
        index=self.index
        width=index.shape[1]
        pos=np.arange(r)
        marker=pos[:,None]*len(self.codes)+index
        terms,counts=np.unique(marker,return_counts=True)
        edge,code=np.divmod(terms,len(self.codes))
        i,j=edge//n,edge%n
        activated=(~self.free[code]).astype(np.float32)
        size=len(self.codes)
        # Maximum reuse by compatible lane pairs alone. Matching conflicts
        # at distance two remain visible to subsequent network layers.
        def grouped(by):
            sorted_keys,inv,num=np.unique(by,return_inverse=True,return_counts=True)
            return num[inv]
        copies=grouped(code)
        a=grouped(i*size+code)
        b=grouped(j*size+code)
        reuse=copies+1-a-b
        check((reuse>=0).all(),'negative reuse')
        remap=np.flatnonzero(activated)
        return edge[remap],code[remap],counts[remap],reuse[remap],size

    def features(self):
        n=self.n
        m=len(self.left)
        edge,code,count,reuse,size=self.edges()
        d=np.zeros((n*n,F),np.float32)
        def agg(x):return np.bincount(edge,weights=x,minlength=n*n)
        d[:,0]=np.eye(n).ravel()
        d[:,1]=np.log2(m)/7
        d[:,2]=np.log2(n)/6
        d[:,3]=self.change!=0
        d[:,4]=agg(count)/m
        d[:,5]=agg(np.ones(len(edge)))/m
        d[:,6]=agg(1/(reuse+1))/m
        d[:,7]=agg(reuse==0)/m
        d[:,8]=agg(reuse>=2)/m
        d[:,9]=agg(reuse>=n)/m
        d[:,10]=agg(count/(1+reuse))/m
        d[:,11]=agg(np.log1p(reuse))/m
        d[:,12]=agg(np.square(count/m))
        tags=self.codes[code]
        u,v=tags>>16,tags&65535
        d[:,13]=agg(count*((u==0)|(v<2)))/m
        d[:,14]=agg(count*(u==(v>>1)))/m
        d[:,15]=agg(count*(v&1))/m
        d[:,16]=agg(count*(count>1))/m
        d[:,17]=agg((u!=0)&(v>=2))/m
        # Per-control continuity along the remaining coordinates.
        for side,x in enumerate([self.left,self.right]):
            distinct=np.array([len(np.unique(column)) for column in x.T])/m
            d[:,18+side]=(np.repeat if not side else np.tile)(distinct,n)
        if m>1:
            changed=np.zeros(n*n,np.float32)
            partial=np.zeros_like(changed)
            agree=np.zeros_like(changed)
            for bit in range(m.bit_length()-1):
                target=np.arange(m)^(1<<bit)
                changed+=np.mean(self.index!=self.index[:,target],axis=1)
                # For a forwarded wire use its actual data literal as
                # the identity of the residual signal.
                forward=self.free[self.index]
                free_change=(self.left!=self.left[target]).T.repeat(n,axis=0)
                partial+=np.mean(free_change&forward[:,target]&forward,axis=1)
                left=self.left!=self.left[target]
                right=self.right!=self.right[target]
                agree+=np.mean(left[:, :,None]==right[:,None,:],axis=0).reshape(-1)
            d[:,20]=changed/(m.bit_length()-1)
            d[:,21]=partial/(m.bit_length()-1)
            d[:,22]=agree/(m.bit_length()-1)
        return d.reshape(n,n,F),edge,code,count,reuse,size

    def cost(self,w):
        # Iterated reweighted matching. A chosen edge should not pay
        # again for its neighbors' connections. Score all ties identically.
        n=self.n
        edge,code,freq,overlap,size=self.edges()
        eye=np.arange(n)
        penalty=(1.-np.eye(n)).ravel()
        degree=np.bincount(code,minlength=size)
        uniform=np.ones(len(code))
        candidates=[eye]
        for t in (0.,.5,1.):
            weight=uniform/(overlap+1)**t
            for step in range(w):
                price=np.bincount(edge,weights=weight,minlength=n*n)+penalty
                perm=assign(-price.reshape(n,n))
                if any(np.array_equal(perm,q) for q in candidates):break
                candidates.append(perm)
                hit=(perm[edge//n]==(edge%n))
                used=np.bincount(code,weights=hit,minlength=size)[code]
                weight=np.where(used>hit,1/(1+used-hit),1.)
        costs=np.array([self.price(x) for x in candidates])
        return candidates[int(costs.argmin())],len(candidates)


def solve(t,pivot,change,method):
    puzzle=Puzzle(t,pivot,change)
    n=puzzle.n
    if method=='identity':p=np.arange(n)
    elif method=='mirror':p=np.arange(n)[::-1]
    elif method=='rotate':p=np.roll(np.arange(n),n//2)
    elif method=='reweight':p=puzzle.cost(6)[0]
    else:raise ValueError('method')
    return puzzle.action(p)


def test():
    from fold import create
    for family in ('sign','bundle','swap','stride','triangular'):
        done=0
        for i in range(24):
            t=create(family,i)
            if t is None:continue
            pivot=t.selectors-1
            q=Puzzle(t,pivot)
            x,e,c,f,r,s=q.features()
            check(np.isfinite(x).all(),'features')
            best,v=q.cost(3)
            check(q.price(best)<=q.price(np.arange(q.n)),'no incumbent')
            # Compute the opened terms independently.
            used=set()
            for l,h in zip(q.left,q.right,strict=True):
                for a,b in zip(l,h[best],strict=True):
                    if a!=b:used.add(min((a,b),(a^1,b^1)))
            check(len(used)+sum(i!=j for i,j in enumerate(best))==q.price(best),'pricing')
            p=q.action(best)
            g,info=realize(t,[p])
            done+=1
            if done>=3:break
        print('checked',family,done)


if __name__=='__main__':test()
