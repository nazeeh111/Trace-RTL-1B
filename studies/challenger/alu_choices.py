"""Construct three checked ALU proposals from a local specification.

The predictor reads only the selected weight file(s). There is no
dependency on a public benchmark, measurement ledger or test label.
Use the static methods for an unmeasured batch. An adaptive method
needs a callback that supplies the preceding implementation result.
"""
from processor_study import (Alternative,Site,sha,raw,require,Path,library,Jurors,
    cpu,torch,argparse,processor,rtl,outcome,advisors,resource,json,code as program)
from comparison import Field,read,best
from ballot import reported,diverse,np
from rtl_replay import render,synthesis
import exhaust
from copy import deepcopy
import math
import subprocess
import time


HERE=Path(__file__).resolve().parent
DEFAULT=HERE/'results'/'weights'
SEEDS=(5171,6513,3571)
UNTRAINED=('hardware','prior','small','size','cover','blend')
FIXED=('fixed','per_width')
MODELS=('linear','statistics','affine','kernel','policy','joint','scramble','ensemble','aig','cuts','shuffle')
CAUGHT=(ValueError,ArithmeticError,RecursionError,subprocess.TimeoutExpired)


def code():
    return sha(Path(__file__).read_bytes()+program().encode())


def files(name):
    if name in ('policy','joint','scramble'):
        return [name+'-'+str(seed) for seed in SEEDS]
    if name=='ensemble':return ['policy-5171','linear','kernel','aig']
    return [name] if name in MODELS else []


def response(values):
    """Keep only the two admissible measurements and optional verification metadata."""
    require(values is None or isinstance(values,dict),'invalid report type')
    if values is None or ('area' not in values and 'slack' not in values):
        return dict(error='no implementation')
    require(all(isinstance(values.get(k),(int,float)) for k in ('area','slack')),'incomplete report')
    area,slack=float(values['area']),float(values['slack'])
    delay=round(2.-slack,7)
    require(math.isfinite(area) and math.isfinite(slack) and area>0 and delay>0,'invalid report')
    if 'cec' in values:require(values['cec'],'map verification failed')
    if 'met' in values:require(bool(values['met'])==(slack>=0),'inconsistent timing')
    ans=dict(area=area,slack=slack,met=slack>=0)
    for k in ('sha','net','cec','emitted'):
        if k in values:ans[k]=values[k]
    return ans


class Constructor:
    """Cache one policy's weights. Call submit separately for each source."""

    def __init__(self,policy='linear',weights=DEFAULT,*,panel=None,fixed=None,auxiliary='keep'):
        name=policy.removesuffix('_adapt')
        require(name in UNTRAINED+FIXED+MODELS,'unknown selection method')
        active=policy!=name
        require(not active or name in MODELS+('size','cover','blend'),'static method only')
        require(panel in (None,'original','hybrid','travel'),'unsupported panel')
        require(name not in FIXED or panel in (None,'original'),'fixed portfolios use original panel')
        require(auxiliary in ('keep','linear'),'unsupported secondary implementation')
        self.name,self.policy,self.active=name,policy,active
        self.panel,self.auxiliary=panel,auxiliary
        self.nets,self.identities=advisors([(name,Path(weights)/(f+'.safetensors')) for f in files(name)])
        if name in FIXED:
            path=Path(fixed) if fixed else Path(weights).parent/'fixed.json'
            self.tables=exhaust.read_tables(path)
            self.identities={'portfolio':[sha(path.read_bytes())]}

    def field(self,site,lib):
        panel=self.panel
        if panel is None:
            panel='original' if not site.rec or self.name in FIXED else 'hybrid'
        if site.rec:
            f=Alternative(site,lib,family=panel,auxiliary=self.auxiliary)
        else:
            require(panel=='original' and self.auxiliary=='keep','synthetic comparison uses original panel')
            f=Field(site,lib)
        f.explore()
        require(f.queries==len(f.history)==60 and len(f.graph)>=3,'incomplete constructor panel')
        return f,panel

    def plan(self,f):
        """Return static graph IDs or the model needed for causal updates."""
        name=self.name
        if name=='prior':return f.prior,None
        if name=='hardware':return sorted(f.graph,key=lambda h:f.graph[h].score()[0])[:3],None
        if name=='small':
            keys=list(f.graph)
            data=np.asarray([f.graph[h].score() for h in keys],dtype=np.float32)
            ids=diverse(data,[f.plan[h] for h in keys])
            return [keys[j] for j in ids],None
        if name in FIXED:
            cards=exhaust.fixed([h for p,h in f.history],f.w,self.tables)
            return cards[name],None
        v=Jurors.explore(f,self.nets)
        if self.active:return None,v
        return [v.keys[j] for j in v.static([name])[name]],v

    def submit(self,site,lib,*,report=None,normalizations=0):
        """Return three (RTL bytes or None, trace) pairs.

        A callable report(text, trace) is invoked only after proof of a
        proposal. It may return None on a failed attempt. It must use
        the regular 2 ns timing constraints. The local 'isolated' mode
        invokes the first-flow mapper on each selected AIG. For the
        synthetic 'rtl' mode the emitted module is resynthesized too.
        """
        require(not self.active or report is not None,'adaptive policy requires reports')
        require(callable(report) or report in (None,'isolated') or
                (not site.rec and report=='rtl'),'bad measurement flow')
        t=cpu()
        f,panel=self.field(site,lib)
        order,voter=self.plan(f)
        planning=cpu()-t
        state=[]
        result=[]
        seal=f.seal()
        origin=code()
        snapshot={h:j for j,(p,h) in reversed(list(enumerate(f.history)))}
        for j in range(3):
            now=cpu()
            if self.active:
                idx=voter.serial([self.name],{self.name:state})[self.name]
                h=voter.keys[idx]
            else:h=order[j]
            g=f.graph[h]
            plan=f.plan[h]
            stats=dict(width=site.w,modes=len(site.values),functions=len(set(site.values)),
                normalizations=normalizations,taps=int(bool(site.taps)),mobile=int(bool(site.d)),
                queries=f.queries,screened=len(f.graph),planning_cpu=planning,selection_cpu=cpu()-now)
            cell=plan['cell']
            what=cell if isinstance(cell,str) else (cell[-1] if isinstance(cell[-1],str) else 'dual')
            choice=dict(slot=j+1,index=snapshot[h],panel=panel,seal=seal,constructor=what,
                        tree=plan['tree'],auxiliary=self.auxiliary,policy=self.policy,weights=self.identities)
            trace=dict(engine=origin,program=sha(raw(plan)),candidate=h,graph=g.score(),
                       stats=stats,choices=choice)
            if site.rec:trace['seed_graphs']=[site.rec.subject.g.score()]
            now=cpu()
            try:
                proof=dict(f.check([h]))[h]
                require(proof and sha(g.binary())==h,'graph changed')
                stats['proof']=proof
                text=rtl(site.rec.subject,g) if site.rec else render(g)
                trace['rtl']=sha(text)
            except CAUGHT as e:
                text=None
                trace['error']='proof '+type(e).__name__
            stats['proof_cpu']=cpu()-now
            if report is not None:
                now=cpu()
                try:
                    if text is None:values=None
                    elif report=='isolated':values=outcome({h:g})[h]
                    elif report=='rtl':values=synthesis(g)
                    else:values=report(text,deepcopy(trace))
                    observation=response(values)
                except CAUGHT as e:
                    observation=dict(error='measurement '+type(e).__name__)
                stats['measurement_cpu']=cpu()-now
                trace['measurement']=observation
                if self.active:state.append((idx,reported(observation)))
            result.append((text,trace))
        total=cpu()-t
        for _,trace in result:
            trace['stats'].update(peak=resource.getrusage(0).ru_maxrss,batch=total)
        return result


def propose(rec,taps,proof,lib,*,policy='linear',weights=DEFAULT,panel=None,report=None,
            fixed=None,auxiliary='keep'):
    """Use an already recovered combinational processor without reading a dataset."""
    m=Constructor(policy,weights,panel=panel,fixed=fixed,auxiliary=auxiliary)
    return m.submit(Site.recovered(rec,taps),lib,report=report,normalizations=proof.get('rewrites',0))


def synthetic(row,lib,*,policy='linear',weights=DEFAULT,report=None,fixed=None):
    """Use one synthetic microcode row, with the original 60-slot panel."""
    return Constructor(policy,weights,fixed=fixed).submit(Site.synthetic(row),lib,report=report)


def cpu_measure(source,top):
    from remap_controls import bridge,assess
    def run(text,trace):
        with bridge.using():return assess(source,top,text,'candidate','abc')
    return run


def trial(a):
    launch=time.monotonic()
    start=cpu()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(not a.out.exists() or not any(a.out.iterdir()),'use a new output directory')
    callback=None if a.flow=='none' else a.flow
    lib=library()
    m=Constructor(a.policy,a.weights,panel=a.panel,fixed=a.fixed,auxiliary=a.auxiliary)
    require(not m.active or callback is not None,'adaptive policy requires a measurement flow')
    a.out.mkdir(parents=True,exist_ok=True)
    if a.index is not None:
        require(0<=a.index<4096,'training bank index')
        row=read(a.input)['parts']['train'][a.index]
        source=row['digest']
    else:
        text=a.input.read_bytes()
        source=sha(text)
    doc=dict(engine=code(),source=source,policy=m.policy,weights=m.identities,flow=a.flow,
             input_kind='processor' if a.index is None else 'synthetic',winner=None)
    try:
        rewrites=0
        if a.index is None:
            rec,taps,proof=processor(text)
            site=Site.recovered(rec,taps)
            rewrites=proof.get('rewrites',0)
            if callback=='rtl':callback=cpu_measure(text,rec.subject.top)
        else:site=Site.synthetic(row)
        items=m.submit(site,lib,report=callback,normalizations=rewrites)
    except CAUGHT as exc:
        items=[]
        doc['error']='construction '+type(exc).__name__
    metrics={}
    for j,(data,trace) in enumerate(items,1):
        if data is not None:
            filename=f'choice-{j}.v'
            with (a.out/filename).open('xb') as f:f.write(data)
            trace['file']=filename
        if callback is not None:metrics[j]=trace['measurement']
    winner=best(metrics,list(metrics)) if metrics else None
    doc.update(traces=[trace for data,trace in items],winner=winner,submissions=len(items),
        measured=len(metrics),emitted=sum(data is not None for data,t in items),
        cpu=cpu()-start,wall=time.monotonic()-launch)
    with (a.out/'trace.json').open('xb') as f:f.write(raw(doc)+b'\n')
    print(json.dumps({k:v for k,v in doc.items() if k!='traces'},sort_keys=True))
    if not items or not doc['emitted'] or (callback is not None and winner is None):raise SystemExit(3)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path,help='canonical processor source or synthetic training bank')
    p.add_argument('out',type=Path)
    p.add_argument('--index',type=int,help='training-bank row for synthetic mode')
    p.add_argument('--weights',type=Path,default=DEFAULT)
    p.add_argument('--fixed',type=Path)
    p.add_argument('--policy',default='linear')
    p.add_argument('--panel',choices=('hybrid','original','travel'))
    p.add_argument('--auxiliary',choices=('keep','linear'),default='keep')
    p.add_argument('--flow',choices=('none','isolated','rtl'),default='none')
    trial(p.parse_args())

