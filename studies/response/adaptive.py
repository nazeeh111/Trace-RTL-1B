"""Choose an implementation with correlated timing and size uncertainty.

Area and delay have independent normalized log residuals. Solve the small
Gaussian conditioning problem exactly after a verified feedback event.
A two-step acquisition can prefer a probe that would never be chosen
for one-step benefit alone. Its continuation is an approximation to the
full three-decision problem. No free call to a synthesis tool is made.
"""
from process_model import (np,torch,require,Path,sha,raw,code as process,pack,
    SCALES,HEAD,Counter,Example,compare,dataclass,math,summarize,tensors)
from itertools import product
from statistics import NormalDist


def code():return sha(Path(__file__).read_bytes()+process().encode())


def positive(x):return np.maximum(1.e-10,x)


def cdf(x):
    # Vectorized normal CDF using the A&S 26.2.17 approximation.
    x=np.asarray(x,dtype=np.float64)
    t=1./(1.+.2316419*np.abs(x))
    p=t*(.319381530+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))))
    r=p*np.exp(-.5*x*x)/math.sqrt(2.*math.pi)
    return np.where(x>=0.,1.-r,r)


def improvement(mean,sd,ceiling):
    """E[(ceiling - exp(X))_+ 1(exp(Y)<=2)] for every probe."""
    sa,st=np.maximum(sd,1.e-5)
    a,t=mean
    z=(np.log(ceiling)-a)/sa
    gain=ceiling*cdf(z)-np.exp(a+.5*sa*sa)*cdf(z-sa)
    return np.maximum(gain,0.)*cdf((math.log(2.)-t)/st)


@dataclass
class Forecast:
    center:np.ndarray
    cov:np.ndarray

    def spread(self):return np.sqrt(positive(self.cov.diagonal(axis1=1,axis2=2)))

    @classmethod
    def make(cls,model,example,head):
        with torch.no_grad():
            features,_=pack([example])
            u,k=model(*features)
        j=2*HEAD.index(head)
        scale=np.asarray(SCALES)
        return cls(u[0,j:j+2].numpy().astype(np.float64)*scale[:,None],
                   k[0,j:j+2].numpy().astype(np.float64)*scale[:,None,None]**2)

    def check(self):
        n=self.center.shape[1]
        require(self.center.shape==(2,n) and self.cov.shape==(2,n,n) and
                np.isfinite(self.center).all() and np.isfinite(self.cov).all() and
                np.allclose(self.cov,self.cov.transpose(0,2,1)),'invalid covariance')
        np.linalg.cholesky(self.cov)
        return self

    def pair(self):
        a=np.exp(self.center)
        return np.stack([a[0],a[1],self.spread()[1]*a[1]],axis=1)

    def scale(self):
        # A surrogate reference is only used for proposing alternatives.
        # Actual retention always checks the submitted design.
        return float(1.12*np.exp(np.median(self.center[0])))

    def conditional(self,index,measurement):
        if not len(index):return self
        require(len(set(index))==len(index)==len(measurement)<=2,'feedback size')
        y=np.asarray(measurement,dtype=np.float64).T
        require(y.shape==(2,len(index)) and np.isfinite(y).all() and (y>0).all(),'measurement')
        err=np.log(y)-self.center[:,index]
        rows=self.cov[:,index]
        lookup=np.linalg.solve(rows[:,:,index],rows)
        update=(err[:,None,:]@lookup)[:,0]
        v=self.cov-rows.transpose(0,2,1)@lookup
        centers=self.center+update
        require(np.isfinite(v).all() and np.min(v.diagonal(axis1=1,axis2=2))>-.00001 and
                np.allclose(centers[:,index],np.log(y),atol=.000001),'unstable conditioning')
        return Forecast(centers,(v+v.transpose(0,2,1))*.5)

    def active(self,seen,ceiling,two):
        n=self.center.shape[1]
        allow=sorted(set(range(n))-set(seen))
        require(allow,'exhausted')
        mean=self.center[:,allow]
        sd=self.spread()[:,allow]
        gain=improvement(mean,sd,ceiling)
        greedy=sorted(range(len(allow)),key=lambda j:(-gain[j],mean[1,j],j))[0]
        k=greedy
        value=gain.copy()
        if two and len(allow)>1:
            # Enumerate the possible first implementations. For each
            # Gaussian innovation estimate the best subsequent decision.
            # Each (first,second) pair has the exact conditional variance.
            cov=self.cov[:,allow,:][:,:,allow]
            slope=cov/sd[:,:,None]
            std=np.sqrt(positive(sd[:,None,:]**2-slope**2))
            value=gain.copy()
            feasible=cdf((math.log(2.)-mean[1])/sd[1])
            for u,weight,feasible_now in quadrature(feasible):
                area=np.exp(mean[0]+u[0]*sd[0])
                best=np.minimum(ceiling,area) if feasible_now else np.full_like(area,ceiling)
                mu=mean[:,None,:]+slope*u[:,:,None]
                offer=improvement(mu,std,best[:,None])
                np.fill_diagonal(offer,0.)
                value+=weight*offer.max(1)
            k=sorted(range(len(allow)),key=lambda j:(-value[j],-gain[j],mean[1,j],j))[0]
        return allow[k],dict(greedy=allow[greedy],acquisition=float(value[k]),
                immediate=float(gain[k]),sacrifice=float(gain[greedy]-gain[k]),
                ceiling=float(ceiling),alternatives=len(allow))


def quadrature(feasible):
    # Integrate the immediate gain analytically. Split the timing
    # integral for the continuation at its decision boundary so an
    # infinitesimal slack change cannot flip the whole central node.
    a,wa=np.polynomial.hermite.hermgauss(5)
    t,wt=np.polynomial.legendre.leggauss(4)
    normal=NormalDist()
    n=len(feasible)
    for passed,lower,width in [(True,0.,feasible),(False,feasible,1.-feasible)]:
        for z,r in zip(t,wt,strict=True):
            prob=np.clip(lower+.5*(1.+z)*width,1.e-14,1.-1.e-14)
            y=np.asarray([normal.inv_cdf(float(p)) for p in prob])
            for x,w in zip(a,wa,strict=True):
                samples=np.stack((np.full(n,math.sqrt(2.)*x),y))
                yield samples,w*r*.5*width/math.sqrt(math.pi),passed


def nominate(net,past,method='adaptive',slots=3):
    """past contains (index, optional tuple of verified area and delay).

    Static programs never condition or update the ceiling. Marginal
    feedback updates the best-known utility but no other belief.
    """
    require(method in ('adaptive','greedy','open','marginal','static','nocredit'),'policy')
    evidence=[(j,x) for j,x in past if x is not None]
    seen=[j for j,x in past]
    require(len(set(seen))==len(seen)<slots and all(0<=j<net.center.shape[1] for j in seen),
           'illegal sequence')
    base=net.scale()
    if method in ('open','static'):evidence=[]
    ceiling=min([base]+[v[0] for _,v in evidence if v[1]<=2.])
    q=net
    if evidence and method not in ('marginal','nocredit'):
        ids,meas=zip(*evidence)
        q=net.conditional(list(ids),list(meas))
    two=len(past)<slots-1 and method not in ('greedy','static','marginal')
    k,meta=q.active(seen,ceiling,two)
    return k,q,dict(meta,observations=len(evidence),lookahead=two,policy=method)


def infer(teacher,graphs,net,k,head='rtl'):
    v=tensors(summarize(teacher,graphs,k))
    scores=torch.from_numpy(compare(graphs))
    blank=torch.full_like(v[2],-1.)
    item=Example([sha(g.binary()) for g in graphs],None,blank,v,scores,None)
    return Forecast.make(net,item,head).check()


def test():
    rng=np.random.default_rng(74614)
    xx=np.linspace(-9.,9.,10000)
    ref=np.array([.5*math.erfc(-x/math.sqrt(2.)) for x in xx])
    require(np.max(np.abs(cdf(xx)-ref))<8.e-8,'cdf')
    require(np.max(abs(sum(t for _,t,_ in quadrature(np.linspace(0.,1.,37)))-1.))<1.e-11,'weights')
    n=0
    events=Counter()
    for w in [3,5,13,29]:
        for trial in range(24):
            t=rng.normal(size=(2,w,6))
            mean=rng.normal([6.2,.65],[.04,.09],size=(w,2)).T
            k=(t@t.transpose(0,2,1)+np.eye(w))*.0008
            model=Forecast(mean,k).check()
            past=[]
            y=np.exp(mean+rng.normal(size=(2,w))*.08)
            for j in range(3):
                i,q,record=nominate(model,past)
                require(i not in [m for m,z in past],'repeated suggestion')
                events.update(choices=1,sacrifices=record['sacrifice']>1.e-6)
                # Cross-check with sequential rank-one conditioning.
                r=model
                for h,o in past:r=r.conditional([h],[o])
                require(np.allclose(q.center,r.center) and np.allclose(q.cov,r.cov),'sequential update')
                past.append((i,y[:,i]))
                n+=1
    require(events['sacrifices']>0,'degenerate experiment')
    print('conditional',n,dict(events),flush=True)


if __name__=='__main__':test()
