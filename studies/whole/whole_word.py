"""Synthesize a whole word at once with a finite implementation budget.

The same signed recurrence can embed a shifter internally. All motion
planes preserve operand order and are bound before timing is predicted.
When there is no shifter, the same core pipeline emits the recurrent
program directly. Measurements are external to every method here.
"""
from members import (prior,HERE,ROOT,Path,sys,torch,sha,raw,cpu,require,np,load,read,solver,Generator,
   programs,assemble,interpret,tag,base,Agent,SimpleNamespace,dataclass,library,restore,
   reference,random,complete,verify,argparse,json,measure,arm,
   time,resource,db_open,zlib,fetch,stamp,outcome,validate,gc,sources,rtl,processor,
   write,Counter,copy,code as write_cells)
sys.path.insert(0,str(ROOT/'interleave'))
from splice_bus import Assembly,probes,methods,schedule_op,specification,code as integration
from trellis import load as read_time,predict,code as stages
from geometry import structure
from cpu_lane import combine,operator
from exposure import restore as read_heat,summarize,tensors,code as risk
from timing_net import score
from additional_bus import witness,cec
import math


def code():
    return sha(Path(__file__).read_bytes()+(write_cells()+integration()+stages()+risk()).encode()+
              (ROOT/'interleave'/'cpu_lane.py').read_bytes())


@dataclass
class Site:
    values:tuple
    w:int
    d:object=None
    rec:object=None
    taps:object=None
    motion:str='reverse'

    @classmethod
    def synthetic(cls,row,move=False):
        if move:
            d=schedule_op(row)
            return cls(d.specification(True),d.w,d)
        return cls(restore(row),row['width'])

    @classmethod
    def recovered(cls,r,taps,use=True):
        t=r.subject.primary
        w=len(t.word.c.result)
        mobile=not taps and any(x.move for x in t.rows)
        if mobile and use:
            d=operator(r)
            return cls(d.specification(True),d.w,d,r,taps)
        shift='reverse'
        if mobile and w&(w-1)==0:
            shift='high'+str(w.bit_length()//2)
        return cls(tuple(z.rule for z in r.subject.modes),w,None,r,taps,shift)

    def evaluate(self,plans):
        if not self.rec:
            if self.d and self.w>=32:
                ref=witness(self.d)
                checks=cec(ref,{r['graph']:g for g,r in plans})
                require(len(checks)==len(plans) and all(t['checked']=='proved' for t in checks.values()),
                        'incomplete equivalence')
                return 'cec'+str(len(checks))
            u,y=specification(self.d) if self.d else reference(self.values,self.w)
            for g,_ in plans:require(u.load(g)==y,'invalid composition')
            return len(u.nodes)
        return [verify(self.rec.subject,g) for g,_ in plans]


class Bind:
    def __init__(self,target,lib,net,rule='forward'):
        self.site=target
        self.net=net
        self.rule=rule
        self.attempts=0
        self.transitions=0
        d=target.d
        if d:
            self.seed=Assembly.synth(d,lib,'k2',False,'bk')
            self.nets=dict(methods(d.k))
            self.preferred=['reverse0','rotate1.'+str((d.k+1)//2)]
            self.nets={k:self.nets[k] for k in self.preferred}

    def emit(self,b,tree,witness=None):
        t=self.site
        if not t.d:
            if not t.rec:return b.graph(t.w,tree),{}
            return complete(t.rec,t.taps,b,tree,t.motion)[0],{}
        core=b.graph(t.w,tree)
        sites=probes(core,t.d)
        flow=Assembly(t.d,core,sites,'coupled',sha(core.binary()),False)
        if witness:
            name=witness['kind']
            path=tuple(witness['path'])
        elif self.net is not None:
            q=structure('',t.d,self.seed,flow,self.nets)
            proposals,stats=predict(self.net,q,self.nets,1,True)
            self.attempts+=stats['schedules']
            self.transitions+=stats['factors']
            decision=proposals[0]
            name,path=decision.net,decision.order
        else:
            name=self.preferred[1]
            n=len(sites)
            levels=self.nets[name].depth()
            j={'forward':min(1,n-1),'center':n//2,'start':0,'end':n-1}[self.rule]
            path=(j,)*levels
        require(bool(path) and name in self.nets,'missing schedule')
        stage=self.nets[name]
        record=dict(kind=name,path=path,sites=len(sites),core=flow.identity)
        if t.rec:g=combine(t.rec,flow,stage,path)[0]
        else:g=flow.graph(stage,path)
        return g,record


@dataclass
class Brain:
    writer:object
    price:object
    transport:object
    hazard:object
    stamp:dict

    @classmethod
    def build(cls,a):
        price=load(a.model)[0] if a.model else None
        readout=Generator(a.readout) if a.readout else a.prior
        transport=read_time(a.switch)[0] if a.switch else None
        hazard=read_heat(a.hazard) if a.hazard else None
        checks={k:sha(f.read_bytes()) for k in ['model','readout','switch','hazard']
                    if (f:=getattr(a,k))}
        if hazard:
            require(hazard[1]['training']['labels']['teacher']==checks['model'],'different teacher')
        return cls(readout,price,transport,hazard,checks)


def prices(brain,graphs,a):
    """All rankings are determined before a single mapping call.

    The proxy is a proposal distribution. A timing margin predicted
    here can never authorize an implementation.
    """
    g=np.array([v.score() for v in graphs],dtype=np.float64)
    fallback=np.column_stack([g[:,0]*.62,g[:,1]*.046+.15])
    extra=np.zeros((len(g),3))
    plain=a.source in ('structural','emitonly')
    model=brain.price
    if not plain and model is not None:
        if brain.hazard and a.source!='base':
            net,meta=brain.hazard
            k=meta['training']['labels']['count']
            x=summarize(model,graphs,k)
            with torch.no_grad():y,sigma,z,_=net(*tensors(x))
            j=['proxy','rtl','placed'].index(a.head)
            take=y[:,j,:].numpy().astype(np.float64)
            std=sigma[:,j].numpy()
            extra=z.numpy()
            if a.head=='placed':
                take[:,1]=np.maximum(take[:,1],y[:,1,1].numpy())
                std=np.maximum(std,sigma[:,1].numpy())
        else:
            take=np.array(score(model,graphs,a.head),dtype=np.float64)
            if a.head=='placed':
                take[:,1]=np.maximum(take[:,1],np.array(score(model,graphs,'rtl'))[:,1])
            std=np.full(len(take),.16)
    else:
        take=fallback
        std=np.full(len(take),.18)
    if a.source=='shuffle':
        rng=np.random.default_rng(a.seed)
        ix=rng.permutation(len(take))
        take,std,extra=take[ix],std[ix],extra[ix]
    uncertainty=np.clip(std,.065,.48)
    area,delay=take.T
    pred=np.column_stack((area,delay,uncertainty,extra))
    require(np.isfinite(pred).all() and (take>0).all(),'invalid prices')
    # Compare expected overrun under a smooth timing margin, pure area
    # and early arrival. Retain proposals from distinct cell programs.
    t=delay+uncertainty*.45
    danger=.12*np.logaddexp(0.,(t-1.96)/.12)
    joint=area+np.median(area)*danger*.72
    speed=delay+.8*uncertainty+.65*area/max(1.,np.median(area))
    return pred,[joint,speed,area]


def choose(records,order,limit):
    used=set()
    used_cells=set()
    taken=[]
    for j,regime in enumerate(order[:limit]):
        rank=sorted(range(len(records)),key=lambda i:(float(regime[i]),i))
        ix=[i for i in rank if i not in used]
        if not ix:break
        preferred=[i for i in ix if tuple(records[i]['cells']) not in used_cells]
        # Never sacrifice near-certain feasibility solely for diversity.
        if preferred and regime[preferred[0]]<=regime[ix[0]]*1.09:i=preferred[0]
        else:i=ix[0]
        taken.append(i)
        used.add(i)
        used_cells.add(tuple(records[i]['cells']))
    return taken


def forge(site,lib,brain,solve,a):
    t=cpu()
    cells,log=assemble(site.values,site.w,lib,brain.writer,solve,a)
    source=brain.price if a.source not in ('rankonly','structural') else None
    if a.source=='shuffle':a=copy(a);a.shuffle=a.seed
    if a.source=='prior':
        require(a.writer=='none' and not brain.price and not brain.transport,'fixed controls')
        pool=[(*interpret(cells,site.values,site.w,r),r) for r in prior(cells,site.w)]
        info=dict(queries=len(pool),probes=0,distinct=len(pool),allocated=len(pool))
    else:pool,info=programs(cells,site.values,site.w,source,a)
    schedule=brain.transport if a.source not in ('structural','rigid') else None
    bind=Bind(site,lib,schedule,a.fixed)
    seen={}
    made=[]
    records=[]
    for b,tree,event in pool:
        g,wire=bind.emit(b,tree)
        h=sha(g.binary())
        if h in seen:continue
        seen[h]=len(made)
        made.append(g)
        records.append(dict(event,graph=h,wire=wire,score=g.score()))
    info.update(planes=bind.attempts,steps=bind.transitions,screened=len(made),
                cells=log,weights=brain.stamp)
    if not made:return [],info
    pred,rankings=prices(brain,made,a)
    for i,r in enumerate(records):
        r.update(pred=pred[i].tolist(),criteria=[float(v[i]) for v in rankings])
    idx=list(range(len(records))) if a.source=="prior" else choose(records,rankings,a.submits)
    info.update(matrix=tag(records),selected=idx,ranked=tag(rankings[0].tolist()),
            time=cpu()-t,total=cpu()-t+log.get('decoder_cpu',0.))
    chosen=[]
    for j in idx:
        r=records[j]
        # Rebuild independently from the instructions rather than
        # returning candidate bytes from the ranker.
        x,y=interpret(cells,site.values,site.w,r)
        g,trace=bind.emit(x,y,r['wire'])
        require(tag(trace)==tag(r['wire']) and sha(g.binary())==r['graph'],'graph replay')
        chosen.append((g,r))
    info.update(replay=cpu()-t-info['time'])
    return chosen,info


def settings(p):
    for k in ['model','readout','switch','hazard','file','shards']:p.add_argument('--'+k,type=Path)
    for k,v in dict(seed=3159,budget=6,limit=10,inputs=8,questions=18,extra=0,
                    beam=3,mode=0,cache=96,cap=60,shuffle=0,submits=3).items():
        p.add_argument('--'+k,type=int,default=v)
    for k,v in dict(mix=True,reuse=True,patterns=False,sparse_only=False).items():
        p.add_argument('--'+k.replace('_','-'),action=argparse.BooleanOptionalAction,default=v)
    p.add_argument('--style',default='free')
    p.add_argument('--prior',default='common')
    p.add_argument('--precision',default='int8')
    p.add_argument('--fixed',default='forward')
    p.add_argument('--head',choices=('proxy','rtl','placed'),default='rtl')
    p.add_argument('--writer',choices=('off','parent','current','permuted','seed','none',
                                     'sweep','contract'),default='none')
    p.add_argument('--source',choices=('neural','structural','rankonly','emitonly',
                     'base','shuffle','rigid','prior'),default='neural')


def test(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print('code',code(),flush=True)
    brain=Brain.build(a)
    lib=library()
    rows=read(a.book)['parts']['train']
    z=Counter()
    with solver(a) as (hello,solve):
        print('session',tag(hello),flush=True)
        for i in range(a.start,a.end):
            r=rows[i]
            for move in a.movement:
                site=Site.synthetic(r,move=='1')
                options,info=forge(site,lib,brain,solve,a)
                check=site.evaluate(options)
                require(options and info['queries']<=a.cap,'work')
                z.update(examples=1,proofs=len(options),screens=info['screened'],
                         visits=info['cells'].get('visits',0),planes=info['planes'])
                for _,q in options:
                    z.update(mixed=len(set(q['cells']))>1,
                       emitted=any(k.startswith('pair') for k in q['cells']),
                       nominated='readout' in q['cells'])
                print(i,move,check,info['screened'],round(info['total'],3),dict(z),
                      resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('--start',type=int,default=2320)
    p.add_argument('--end',type=int,default=2324)
    p.add_argument('--movement',default='01')
    settings(p)
    test(p.parse_args())
