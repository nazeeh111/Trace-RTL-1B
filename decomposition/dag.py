"""Learn local AIG rollout advantage using joint child-cut statistics."""
from synthesis import *

def fresh(n):
    t=Truth(n)
    k=n//2;m=(1<<k)-1
    def pair(i):return i&m,i>>k
    def combine(fn):
        return t.make(lambda i:fn(*pair(i)))
    out={}
    for j in range(k):
        out[f'distance_{j}']=combine(lambda a,b:abs(a-b)>>j)
        out[f'clip_{j}']=combine(lambda a,b:min(m,a+b)>>j)
        out[f'avg_{j}']=combine(lambda a,b:((a+b+1)>>1)>>j)
        out[f'scale_{j}']=combine(lambda a,b:(a*(1<<k)//max(b,1))>>j)
        out[f'mod_{j}']=combine(lambda a,b:(a%max(b,1))>>j)
    for j in range(n.bit_length()):
        out[f'transitions_{j}']=t.make(lambda i:((i^(i>>1)).bit_count())>>j)
        out[f'run_{j}']=t.make(lambda i: max(map(len,f'{i:0{n}b}'.split('0')))>>j)
        out[f'onehot_{j}']=t.make(lambda i:abs(i.bit_count()-k)>>j)
    for j in range(1,n-1):
        out[f'range_{j}']=t.make(lambda i:j<=i.bit_count()<=j+1)
        out[f'weighted_{j}']=t.make(lambda i:sum(1+a%3 for a in range(n) if i>>a&1)>=j+1)
    used={t.invariant(y) for _,y in held(n)}
    cases=[]
    for name,y in out.items():
        if len(list(t.cofs(y)))!=n:continue
        inv=t.invariant(y)
        if inv not in used:
            cases.append((name,y));used.add(inv)
    return cases

class Roll:
    def __init__(self,t,model=None,mode='influence'):
        self.t=t;self.mode=mode;self.model=model
        self.expanded=0
        self.g=Graph(t)
        self.memo={v:(i*2,frozenset()) for v,i in t.term.items()}
        self.store={0:([0.]*25,0)}
    def info(self,y):
        t=self.t
        if y not in self.store:
            mask=sum(1<<i for i,*_ in t.cofs(y))
            self.store[y]=(t.features(y),mask)
        return self.store[y]
    def vec(self,action):
        c,a,b,i,op=action
        t=self.t
        a,b=t.canon(a),t.canon(b)
        A,sa=self.info(a);B,sb=self.info(b)
        if A[0]<B[0]:A,B=B,A;sa,sb=sb,sa;a,b=b,a
        o=(sa&sb).bit_count()
        d=(a^b).bit_count()/t.N
        D=self.info(a^b)[0]
        def sim(z):return (z&-z).bit_length()-1
        shared=0
        if o:
            for j in range(t.n):
                if not (sa&sb)>>j&1:continue
                bit=1<<j
                if (((a^b)^((a^b)>>bit))&(t.M^t.x[j]))==0:shared+=1
        return [c,o,shared,min(d,1-d),sa==sb,c==3 and op=='mux',c==4,*A,*B,*D]
    def candidates(self,y):
        acts=list(self.t.actions(y))
        self.expanded+=len(acts)
        return acts
    def score(self,opt):
        c,a,b,i,op=opt
        def v(a):
            f=self.info(self.t.canon(a))[0]
            return max(f[0]-1,0)*max(f[9],1.)
        return c+v(a)+v(b)
    def expand(self,act):
        c,a,b,i,op=act
        p,P=self.rec(a);q,Q=self.rec(b)
        g=self.g
        result=g.build(op,i,p,q)
        # Walk local structure, retaining only nodes reachable from this candidate.
        S=set(P|Q)
        def get(local):
            z=local>>1
            if z<=self.t.n or z in S:return
            S.add(z)
            for u in self.reverse[z]:get(u)
        if hasattr(self,'reverse'):
            while self.cursor<len(g.vals):
                self.reverse[self.cursor]=self.edges[self.cursor-self.t.n-1]
                self.cursor+=1
        else:
            self.reverse={}; self.edges=[];self.cursor=self.t.n+1
        get(result)
        return result,frozenset(S)
    def setup(self):
        self.reverse={};self.edges=[];self.cursor=self.t.n+1
        edges=self.edges
        class Log(dict):
            def __setitem__(self,k,v):
                edges.append(k)
                return super().__setitem__(k,v)
        self.g.nodes=Log()
        return self
    def rec(self,f):
        y=self.t.canon(f)
        if y not in self.memo:
            opts=self.candidates(y)
            if self.mode=='influence':act=min(opts,key=self.score)
            elif self.mode=='dag':
                X=np.array([self.vec(o) for o in opts])
                X-=X.mean(axis=0)
                z=predict(self.model,X)
                act=opts[int(np.argmin(np.round(z,6)))]
            else:raise KeyError(self.mode)
            vv=self.expand(act)
            assert self.g.val(vv[0])==y
            self.memo[y]=vv
        v,V=self.memo[y]
        return v^(f&1),V
    def getlabels(self,y):
        y=self.t.canon(y)
        opts=self.candidates(y)
        X=np.array([self.vec(a) for a in opts])
        labels=np.array([len(self.expand(a)[1]) for a in opts])
        return X-X.mean(0),labels/labels.mean()

def data(N):
    rng=random.Random(932)
    chunks=[]
    start=time.monotonic()
    roots=[]
    for n in (5,6,7,8):
        t=Truth(n)
        used={t.invariant(y) for _,y in held(n)+fresh(n)}
        count=0; ys=set()
        while count<N:
            y=t.sample(rng)
            if y in ys or len(list(t.cofs(y)))!=n or t.invariant(y) in used:continue
            ys.add(y)
            R=Roll(t).setup();X,Y=R.getlabels(y)
            chunks.append(np.column_stack([Y,X]))
            roots.append((n,hex(y)))
            count+=1
            if count%100==0:print(n,count,round(time.monotonic()-start,2),flush=True)
        np.savez('dag-dataset.npz',x=np.vstack(chunks))
        Path('dag-roots.json').write_text(json.dumps(roots))
if __name__=='__main__':data(int(sys.argv[1]))
