"""Choose a portfolio under a hard three-report cap.

For a predicted delay and area distribution, integrate the probability
of clearing timing and beating each of 96 area thresholds. A second and
third circuit can improve thresholds the previous choices are expected
to miss. If actual feedback is available, condition the standardized
errors on those reports, using the same fixed covariance rule for both
learned and classical methods. No timing report is used for free.
"""
from surrogate import (Path,sha,raw,require,cpu,np,torch,math,feature,attach,
    Panel,SIZE,GLOBAL,AIG,FIELD,scale,clean,Counter,signature)
from joint_error import Joint,restore,geometry,code as learning
from dataclasses import dataclass


def code():return sha(Path(__file__).read_bytes()+learning().encode())


def cdf(x):
    return torch.special.ndtr(torch.from_numpy(x)).numpy()


QUADRATURE=np.polynomial.legendre.leggauss(10)


def both(x,y,rho):
    """Bivariate normal CDF via Plackett's formula and angle substitution."""
    a,b=cdf(x),cdf(y)
    profile=np.zeros_like(a)
    angle=.5*np.arcsin(rho.clip(-.99999,.99999))
    for node,weight in zip(*QUADRATURE,strict=True):
        r=np.sin(angle*(1.+node))
        # x² - 2ρxy + y² = (x-ρy)² + (1-ρ²)y²
        profile+=weight*np.exp(-.5*(((x-r*y)**2)/(1.-r**2)+y**2))
    return np.clip(a*b+profile*angle/(2.*math.pi),np.maximum(0.,a+b-1.),np.minimum(a,b))


def overlap(data):
    """A common positive semidefinite matrix, fixed across all estimators."""
    x=clean(data).astype(np.float64)
    z=(x-x.mean(0))/x.std(0).clip(.001)
    z=np.clip(z,-3.,3.)
    gram=z@z.T/z.shape[1]
    r=gram.diagonal()
    dist=np.maximum(0.,r[:,None]+r[None]-2*gram)
    return .13+.56*np.exp(-1.5*dist)+.31*np.eye(len(x))


@dataclass
class Forecast:
    mean:np.ndarray
    std:np.ndarray

    def check(self):
        require(self.std.shape==self.mean.shape and self.mean.shape[1]==2 and
                np.isfinite(self.mean).all() and np.isfinite(self.std).all() and
                (self.std>0).all(),'invalid forecast')
        return self

    def conditional(self,kernel,reports):
        if not reports:return self
        ids=[j for j,v in reports if v is not None]
        require(len(set(ids))==len(ids)<=2,'conditioning budget')
        if not ids:return self
        observations=np.array([v for j,v in reports if v is not None])
        require(np.isfinite(observations).all() and (observations>0).all(),'invalid observations')
        r=(np.log(observations)-self.mean[ids])/self.std[ids]
        rows=kernel[ids,:]
        coefficients=np.linalg.solve(rows[:,ids],rows)
        gain=coefficients.T@r.clip(-3.5,3.5)
        factor=np.sqrt((1.-(coefficients*rows).sum(0)).clip(.05))
        return Forecast(self.mean+self.std*gain,self.std*factor[:,None]).check()

    def chance(self,x,y):
        return cdf(x)*cdf(y)

    def improvement(self,past,adaptive):
        # Scores approximate integrals in linear area units. The ceiling
        # is a search parameter and conveys no baseline implementation.
        mu,sd=self.mean,self.std
        p=cdf((math.log(2.)-mu[:,1])/sd[:,1])
        cap=1.065*float(np.exp(np.median(mu[:,0])))
        if adaptive:
            cap=min([cap]+[v[0] for i,v in past if v is not None and v[1]<=2.])
        grid=cap*(.4+.6*(np.arange(96)+.5)/96.)
        x=(np.log(grid)[None]-mu[:,:1])/sd[:,:1]
        y=(math.log(2.)-mu[:,1:])/sd[:,1:]
        joint=self.chance(x,y)
        if past and not adaptive:
            prior=[i for i,v in past]
            joint=joint*np.prod(1-joint[prior],axis=0)[None]
        gain=joint.mean(1)*(.6*cap)
        return gain,p

    def choose(self,kernel,past,allowed,adaptive=True):
        k=self.conditional(kernel,past) if adaptive else self
        gain,p=k.improvement(past,adaptive)
        used=[j for j,v in past]
        if used and not adaptive:
            near=kernel[used].max(0)
            gain*=1.-.10*np.maximum(near-.3,0.)
        available=[j for j in allowed if j not in used]
        require(available,'no candidates left')
        # A very small gain can underflow at a low observed cap.
        decision=min(available,key=lambda j:(-round(gain[j],10),-p[j],k.mean[j,0],j))
        return decision,dict(gain=float(gain[decision]),feasible=float(p[decision]),
                    point=np.exp(k.mean[decision]).tolist(),sd=k.std[decision].tolist())


@dataclass
class LearnedForecast(Forecast):
    covariance:np.ndarray

    def chance(self,x,y):
        corr=self.covariance[::2,1::2].diagonal()/self.std.prod(1)
        return both(x,y,corr[:,None])

    def conditional(self,kernel,reports):
        kept=[(i,v) for i,v in reports if v is not None]
        if not kept:return self
        ids=[i for i,v in kept]
        require(len(set(ids))==len(ids)<=2,'conditioning budget')
        observations=np.array([v for i,v in kept])
        require(np.isfinite(observations).all() and (observations>0).all(),'invalid observations')
        error=np.log(observations)-self.mean[ids]
        residual=(error/self.std[ids]).clip(-3.5,3.5)*self.std[ids]
        locations=[2*i+j for i in ids for j in (0,1)]
        rows=self.covariance[locations,:]
        weight=np.linalg.solve(rows[:,locations],rows)
        shift=(residual.ravel()@weight).reshape(self.mean.shape)
        cov=self.covariance-rows.T@weight
        floor=.05*self.std.ravel()**2
        cov[np.diag_indices_from(cov)]=np.maximum(cov.diagonal(),floor)
        sd=np.sqrt(cov.diagonal()).reshape(self.std.shape)
        return LearnedForecast(self.mean+shift,sd,cov).check()


def prior(data,style):
    if style=='size':
        y=scale(data)
        std=(.080,.17)
    elif style=='cover':
        v=data[:,AIG:GLOBAL].reshape(len(data),-1,FIELD)
        y=np.column_stack((v[:,1,0],v[:,2,1]))
        std=(.090,.18)
    elif style=='blend':
        a=prior(data,'cover')
        b=prior(data,'size')
        y=np.exp(.35*a.mean+.65*b.mean)
        std=(.070,.16)
    else:
        raise ValueError('unknown control')
    return Forecast(np.log(y.astype(np.float64)),np.tile(std,(len(y),1))).check()


def committee(models,data):
    x=torch.from_numpy(attach(data)).float()
    if any(isinstance(model,Joint) for model in models):
        require(all(isinstance(model,Joint) for model in models),'joint ensemble')
        avg,cov=geometry(models,x)
        sd=np.sqrt(cov.diagonal()).reshape(avg.shape)
        return LearnedForecast(avg,sd,cov).check()
    with torch.no_grad():
        responses=[model(x) for model in models]
        forecasts,spreads=[torch.stack(q).double() for q in zip(*responses,strict=True)]
        mu=forecasts.mean(0)
        sig=(spreads.square().mean(0)+forecasts.var(0,unbiased=False)).sqrt()
        return Forecast(mu.numpy(),sig.numpy()).check()


def nominations(forecast,kernel,allowed,budget=3):
    past=[]
    for _ in range(budget):
        i,_=forecast.choose(kernel,past,allowed,False)
        past.append((i,None))
    return [i for i,v in past]


def reported(v):
    if 'area' not in v:return None
    return float(v['area']),round(2-float(v['slack']),7)


def advisors(args):
    nets={}
    signatures={}
    for label,file in args:
        name=label.strip()
        require(name and name not in ('size','cover','blend','prior','small','hardware','fixed','per_width'),
                'duplicate policy')
        model,meta=restore(Path(file))
        nets.setdefault(name,[]).append(model)
        signatures.setdefault(name,[]).append(sha(Path(file).read_bytes()))
    return nets,signatures


def ordering(plan):
    cell=plan['cell']
    if isinstance(cell,str):return {'flat0':0,'flat1':1,'flat2':2}.get(cell,-1)
    return int(cell[2])


def diverse(data,plans):
    """No learned prediction. Seek the minimum-size dual-mode core per code."""
    proposals=[]
    score=lambda j:data[j,0]*(1.+.005*max(data[j,1]-60,0.))
    for k in (1,2,0):
        valid=[j for j,plan in enumerate(plans) if not isinstance(plan['cell'],str) and ordering(plan)==k]
        if valid:proposals.append(min(valid,key=score))
    return list(dict.fromkeys(proposals+sorted(range(len(plans)),key=score)))[:3]


class Jurors:
    def __init__(self,models,rawdata,hashes,plans,previous):
        self.keys=hashes
        self.plans=[plans[h] for h in hashes]
        self.previous=previous
        self.rawdata=rawdata
        self.kernel=overlap(rawdata)
        self.ordinary=[j for j,p in enumerate(self.plans) if isinstance(p['cell'],str)]
        self.all=list(range(len(self.keys)))
        self.pred={style:prior(rawdata,style) for style in ('size','cover','blend')}
        self.pred.update({name:committee(group,rawdata) for name,group in models.items()})

    @classmethod
    def explore(cls,field,models):
        hashes=list(field.graph)
        data=np.stack([feature(field.graph[h]) for h in hashes])
        return cls(models,data,hashes,field.plan,field.prior)

    @classmethod
    def measured(cls,panel,models):
        return cls(models,panel.x,panel.hashes,panel.row['plans'],panel.hashes[:3])

    def static(self,include,*,ablate=()):
        result={}
        result['prior']=[self.keys.index(h) for h in self.previous]
        result['small']=diverse(self.rawdata,self.plans)
        result['hardware']=sorted(self.all,key=lambda j:self.rawdata[j,0])[:3]
        for name in include:
            result[name]=nominations(self.pred[name],self.kernel,self.all)
        for name in ablate:
            result[name+'_old']=nominations(self.pred[name],self.kernel,self.ordinary)
        return result

    def serial(self,include,already,*,ablate=()):
        """One report can change only the next decisions of its own method."""
        choices={}
        for name in include:
            hist=already.get(name,[])
            idx,_=self.pred[name].choose(self.kernel,hist,self.all)
            choices[name]=idx
        for name in ablate:
            tag=name+'_old'
            idx,_=self.pred[name].choose(self.kernel,already.get(tag,[]),self.ordinary)
            choices[tag]=idx
        return choices

    def signature(self):
        parts=[sha(self.rawdata.astype('<f4').tobytes()),sha(self.kernel.astype('<f8').tobytes())]
        return sha(raw(parts+[{k:[v.mean.tolist(),v.std.tolist()] for k,v in self.pred.items()}]))


def decisions(voter,include,feedback,observe,ablate=()):
    """The external callback sees a set of requested hashes per round."""
    fixed=voter.static(include,ablate=ablate)
    maps={}
    traces={}
    paths={}
    for j in range(3):
        nxt={k:vals[j] for k,vals in fixed.items()}
        responding=voter.serial(feedback,paths,ablate=ablate)
        nxt.update({k+'_adapt':v for k,v in responding.items()})
        order={k:voter.keys[t] for k,t in nxt.items()}
        ask=sorted(set(order.values())-set(maps))
        if ask:
            results=observe(ask)
            require(set(results)==set(ask),'implementation set changed')
            maps.update(results)
        for key,h in order.items():traces.setdefault(key,[]).append(h)
        for key,t in responding.items():
            h=voter.keys[t]
            paths.setdefault(key,[]).append((t,reported(maps[h])))
    require(all(len(v)==3 for v in traces.values()),'budget')
    return traces,maps

