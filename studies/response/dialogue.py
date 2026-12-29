"""Let verified reports change the construction, not only its ranking.

Each round starts with the same frozen decoder. Log-area and log-time
innovations on observations propagate to the remaining circuits via the
learned kernel. Transfer these changes back to the physical coordinates
of the bit-slice costs. Synthesize new words at the current exchange rate
between area and delay, and price their exact graphs. Neither the kernel
nor a bitwise argument replaces a whole-module equivalence check.
"""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'whole'))
from submission import (Site,Brain,solver,options,compact,safe_verify,sources,processor,
    verify,rtl,torch,sha,raw,tag,cpu,require,argparse,json,measure,library,resource,
    copy,write,Counter,time,code as compiler)
from whole_word import (Bind,assemble,interpret,base,prior)
from members import normalize,forward_pack,Bypass
from bitprice import prices,transition,objective,optimum,Field,proposals
from process_model import (restore,HEAD,tensors,Example,compare,summarize,np,dataclass)
from adaptive import (nominate,Forecast,cdf,math,code as trajectory)
from functools import partial


def code():return sha(Path(__file__).read_bytes()+(compiler()+trajectory()).encode())


def marginal(prior,ceiling):
    """Marginal value of an infinitesimal log-area and log-time saving.

    These numbers are positive magnitudes. The actual derivatives with
    respect to costs are negative. No observed graph derivative is used.
    """
    a,t=prior.center
    sa,st=np.maximum(.0001,prior.spread())
    z=(math.log(ceiling)-a)/sa
    y=(math.log(2.)-t)/st
    left=np.exp(a+.5*sa**2)*cdf(z-sa)
    gain=np.maximum(0.,ceiling*cdf(z)-left)
    weight=left*cdf(y)
    urgency=gain*np.exp(-.5*y*y)/(math.sqrt(2.*math.pi)*st)
    return weight,urgency


def feedback_vectors(prior,past,reference,first=None):
    """Express an innovation as two scale factors per homogeneous donor."""
    known=[(i,r) for i,r in past if r is not None]
    if not known:return np.ones((len(reference),2)),.5
    idx,y=zip(*known)
    # Increase the effective variance of direct measurements only for
    # taking gradients. A measurement is exact for the scorekeeper.
    posterior=prior.conditional(list(idx),list(y))
    ceiling=min([prior.scale()]+[v[0] for v in y if v[1]<=2.])
    a,t=marginal(posterior,ceiling)
    hidden=np.ones(len(a),dtype=bool)
    hidden[list(idx)]=False
    am=a[hidden].sum()
    tm=t[hidden].sum()
    urgency=(tm+.1)/(am+tm+.2)
    # Scale internal charges by the posterior shift on the corresponding
    # *bound* graph. Schedule/control costs are otherwise unobserved.
    diff=(posterior.center-prior.center)[:,reference].T
    ratio=np.exp(np.clip(diff,-.55,.55))
    return ratio,float(urgency)


def step(blocks,order,push):
    """Infer bit gains and choose a non-uniform carry on the exact path."""
    chosen=blocks[np.array(order),:,1+np.arange(len(order))]
    delay=chosen[:,1]
    area=chosen[:,0]
    taps=np.clip(delay/max(1.e-6,float(delay.mean())*3),0.,1.)
    signal=Field(float(area.sum()),float(delay.sum()),taps,area,delay)
    trees=proposals(signal,limit=8)
    if not trees:return base(len(order)-1,'linear')
    # Never request a half-open program if a width is too small to split.
    pos=min(len(trees)-1,int(np.clip(push,0.,1.)*len(trees)))
    return trees[pos][0]


class Dialog:
    """Up to 60 graph queries and three actual EDA submissions per design."""
    def __init__(self,site,cells,meta,brain,lib,model,count,a):
        self.site,self.cells,self.log,self.brain,self.model=site,cells,meta,brain,model
        self.head=a.head
        self.count=count
        self.limit=a.cap
        self.names=list(cells)
        self.bind=Bind(site,lib,brain.transport,a.fixed)
        self.graphs=[]
        self.records=[]
        self.vectors=[]
        self.by_graph={}
        self.homogeneous=[]
        self.queries=0
        self.expenses=[]
        self.a=a
        bank=tuple(v.x for v in cells.values())
        require(2<=len(bank)<=8 and self.limit==60,'initial population')
        self.links=transition(site.values,bank)
        self.blocks,self.means=prices(brain.price,
              [b.graph(site.w,base(site.w-1,'linear')) for b in bank],site.w,self.head)
        self.queries+=len(bank)

    def add(self,path,tree,kind,when,**features):
        require(self.queries<self.limit,'internal budget')
        payload=dict(cells=[self.names[j] for j in path],carry=normalize(tree))
        event=dict(payload,seal=tag(payload),origin=dict(kind=kind,stage=when,**features))
        return self.add_event(event)

    def add_event(self,event):
        self.queries+=1
        b,tree=interpret(self.cells,self.site.values,self.site.w,event)
        g,wire=self.bind.emit(b,tree)
        h=sha(g.binary())
        if h not in self.by_graph:
            self.by_graph[h]=len(self.records)
            self.graphs.append(g)
            self.records.append(dict(event,graph=h,wire=wire,score=g.score()))
        return self.by_graph[h]

    def children(self,when,feedback):
        # Each round prices six complete extensions whether any child
        # is submitted or not. Equal graphs share a single uncertainty.
        ratio,importance=feedback
        v=self.blocks*ratio[:,:,None]
        base_rate=float(self.means[:,0].mean()/max(.015,self.means[:,1].mean()))
        magnitude=importance/(1.08-importance)
        if not when:magnitude=.5
        # Offset the secondary proposals to avoid reissuing the same
        # program even when the measurements have a very small effect.
        factors=([0.,.68] if not when else [.42,1.35] if when==1 else [.19,2.3])
        before=len(self.records)
        for am in factors:
            rate=am*base_rate*magnitude
            for turns,(charge,order) in enumerate(optimum(*objective(v,self.links,rate,.14))):
                if not when:
                    tree=base(self.site.w-1,'linear' if not am else 'bk')
                else:
                    grade=(.04+.88*importance)*(am/(.6+am))
                    tree=step(v,order,grade)
                self.add(order,tree,'gradient',when,cost=float(charge),turns=turns,rate=rate)
        self.expenses.append(dict(stage=when,ratio=ratio.tolist(),delay=importance,new=len(self.records)-before))

    def plant(self):
        w=self.site.w
        for name in ('linear','bk','sk'):
            for j in range(len(self.cells)):
                i=self.add((j,)*w,base(w-1,name),'regular',0)
                if name=='linear':self.homogeneous.append(i)
        # Include the exposed development control and make its role explicit.
        for r in prior(self.cells,w):
            if r['origin']['changes']:self.add_event(r)
        self.children(0,(np.ones((len(self.cells),2)),.5))
        for tree in [forward_pack(w,3),forward_pack(w,2),base(w-1,'ks'),
                  *[Bypass(tuple(d if j%d==0 else 1 for j in range(1,w)))
                     for d in range(2,12)]]:
            for j in range(len(self.cells)):
                if self.queries>=self.limit-12:return
                self.add((j,)*w,tree,'regular',0)

    def estimate(self):
        require(len(self.graphs)==len(self.records) and len(self.graphs)>0,'missing graphs')
        if len(self.vectors)<len(self.graphs):
            new=self.graphs[len(self.vectors):]
            self.vectors.extend(summarize(self.brain.price,new,self.count))
        data=tensors(self.vectors)
        m=torch.from_numpy(compare(self.graphs))
        item=Example([v['graph'] for v in self.records],None,torch.full_like(data[2],-1.),
                     data,m,None)
        return Forecast.make(self.model,item,self.head).check()

    def advance(self,past,method):
        if not past:self.plant()
        elif len(past)<=2:
            require(len(self.expenses)==len(past),'missed stage')
            seen=[] if method in ('open','static','rerank') else past
            feedback=feedback_vectors(self.belief,seen,self.homogeneous)
            self.children(len(past),feedback)
        self.belief=self.estimate()
        j,after,note=nominate(self.belief,past,'adaptive' if method=='rerank' else method)
        choice=self.records[j].copy()
        correction=self.expenses[-1]
        note.update(extensions=correction['new'],exchange=correction['delay'],
                stage=choice['origin'].get('stage',0),evidence=tag(self.expenses))
        choice.update(pred=after.pair()[j].tolist(),criteria=note)
        x,y=interpret(self.cells,self.site.values,self.site.w,choice)
        g,wire=self.bind.emit(x,y,choice['wire'])
        require(tag(wire)==tag(choice['wire']) and sha(g.binary())==choice['graph'],'changed recipe')
        info=dict(screened=len(self.records),queries=self.queries,probes=len(self.cells),
                steps=self.bind.transitions,planes=self.bind.attempts,cells=self.log,
                matrix=tag(self.records),selected=[v[0] for v in past]+[j])
        require(self.queries<=self.limit and j not in {t[0] for t in past},'excess work')
        return j,g,choice,info


def new(site,brain,model,query,a,lib):
    net,header=model
    cfg=header['revision']['source']['drivers']
    require(brain.stamp['model']==cfg['teacher'] and header['precision']=='int8','wrong network')
    cells,ctx=assemble(site.values,site.w,lib,brain.writer,query,a)
    return Dialog(site,cells,ctx,brain,lib,net,cfg['count'],a)


def offer(d,past,method):
    start=cpu()
    j,g,plan,meta=d.advance(past,method)
    s=d.site.rec.subject
    stats,choices=compact(meta,plan,d.site)
    record=dict(program=plan['graph'],candidate=plan['graph'],graph=plan['score'],
         stats=stats,choices=choices,seed_graphs=[s.g.score()])
    proof=cpu()
    try:
        stats['proof']=safe_verify(s,g)
        text=rtl(s,g)
    except (ValueError,ArithmeticError,RecursionError):
        record['error']='unproved graph'
        text=None
    stats.update(peak=resource.getrusage(0).ru_maxrss,step=cpu()-start,internal_proof=cpu()-proof)
    return j,text,record


def readback(messages,dialog,method):
    # A partial rerun cannot substitute a different action or history.
    past=[]
    for msg in messages:
        j,g,plan,info=dialog.advance(past,method)
        require(plan['graph']==msg['program'],'prior proposal changed')
        answer=None
        if 'area' in msg and 'slack' in msg:
            answer=(float(msg['area']),2.-float(msg['slack']))
            require(all(math.isfinite(x) and x>0 for x in answer),'unusable report')
        past.append((j,answer))
    return past


def test_gradient():
    from adaptive import improvement
    rng=np.random.default_rng(518601)
    loc=rng.normal(size=(2,128))*.1+np.array([[6.],[.7]])
    q=np.stack([np.diag(x) for x in rng.uniform(.03,.15,size=loc.shape)**2])
    b=Forecast(loc,q)
    target=b.scale()
    ga=marginal(b,target)
    for j in range(2):
        d=np.zeros_like(loc)
        d[j]=.00001
        forward=improvement(loc+d,b.spread(),target)
        backward=improvement(loc-d,b.spread(),target)
        error=np.max(np.abs((backward-forward)/.00002-ga[j]))
        require(error<.15,'marginal error')
        print('difference',j,error,flush=True)


def demo(a):
    from whole_word import read
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    test_gradient()
    brain=Brain.build(a)
    model=restore(a.process)
    lib=library()
    print('generation',code(),sha(a.process.read_bytes()),flush=True)
    with solver(a) as (header,query):
        if a.only:
            data=copy(a)
            data.inputs=a.dataset
            for name,src in sources(data):
                t=cpu()
                rec,taps,proof=processor(src)
                site=Site.recovered(rec,taps)
                d=new(site,brain,model,query,a,lib)
                past=[]
                out=dict(name=name,code=code(),input=sha(src),architecture=d.a.method,weights=brain.stamp,
                         kernel=sha(a.process.read_bytes()),results=[],setup=cpu()-t)
                print('started',name,out['setup'],flush=True)
                path=a.out/(name+'.json')
                prior_=json.loads(path.read_bytes()) if path.exists() else None
                if prior_:
                    for k in ('name','input','code','architecture','weights','kernel'):
                        require(out[k]==prior_[k],'stale run')
                for slot in range(3):
                    j,text,trace=offer(d,past,a.method)
                    q=trace['choices']
                    print(name,slot,j,trace['candidate'][:12],q['shape'],q['schedule'].get('path'),
                         q['forecast'],q['objectives']['stage'],round(trace['stats']['step'],3),flush=True)
                    require(text is not None,'equivalence')
                    if prior_ and len(prior_['results'])>slot:
                        old=prior_['results'][slot]
                        require(old['proposal']['candidate']==trace['candidate'] and old['sha']==sha(text),
                                 'replay changed')
                        z=old['measurement']
                    else:z=measure(text,rec.subject.top)
                    r=dict(proposal=trace,sha=sha(text),measurement=z)
                    out['results'].append(r)
                    answer=(z['area'],2.-z['slack']) if 'area' in z and 'slack' in z else None
                    past.append((j,answer))
                    out.update(cpu=cpu()-t)
                    write(path,out)
                    print('exploratory',z.get('area'),z.get('slack'),out['cpu'],flush=True)
            return
        rows=read(a.dataset)['parts']['train']
        z=Counter()
        for i in range(a.start,a.end):
            t=cpu()
            site=Site.synthetic(rows[i],i%2==0)
            d=new(site,brain,model,query,a,lib)
            past=[]
            chosen=[]
            for n in range(3):
                j,g,record,info=d.advance(past,a.method)
                # Simulated reports check the API only. Actual observations
                # are used in the measured experiment above.
                area,delay=record['pred'][:2]
                past.append((j,(area*1.035,delay*(1.20 if not n else .87))))
                chosen.append((g,record))
                z.update(plans=1,children=record['origin'].get('stage',0)>0,
                         informed=record['criteria']['observations']>0)
            require(d.queries<=60 and len(d.records)==len(d.graphs),'ceiling')
            check=site.evaluate(chosen)
            print(i,check,d.queries,len(d.graphs),len(d.cells),d.expenses[-1]['new'],
                  round(cpu()-t,3),dict(z),flush=True)


if __name__=='__main__':
    from whole_word import settings
    p=argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument('dataset',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--process',type=Path,required=True)
    p.add_argument('--only',nargs='+')
    p.add_argument('--method',default='adaptive')
    p.add_argument('--start',type=int,default=2331)
    p.add_argument('--end',type=int,default=2335)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    demo(a)
