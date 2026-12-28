"""Development stress test of combined control and data substitutions.

The parent comes from an exposed panel. No part of this experiment
changes its acceptance or benchmark score.
"""
from assemble import (HERE,sys,source,module,Compiler,panels,combine,law,single,argparse,
                      json,cpu,raw,sha,stamp,Path,require,audit,tempfile,write,code as cells)
sys.path.append(str(HERE.parent/'relay'))
from word_experiment import Task,Probe
from chain import build,Universe,code as unary
from physical import route


def code():return sha(Path(__file__).read_bytes()+(cells()+unary()).encode())


def cases(task,items,plans,orders,search,chosen):
    candidates={}
    root=task.comp
    if -1 in items:candidates[-1]=(None,None)
    options,stats=panels(root)
    for k in items:
        if k<0:continue
        f=options[k]
        _,info=single(root,f,search)
        candidates[k]=(f,info)
    for idx,plan in enumerate(plans):
        if plan=='input':edits=[]
        else:
            kind,policy=plan.split('@')
            name,_,b=policy.partition('.')
            g,t=build(task.c,task.plans[kind],name,int(b or 8))
            u=Universe(task.c.order,cap=250000)
            require(u.load(g)==u.load(task.cut.ref),'upstream proof')
            edits=[(task.cut,g)]
        for j,(f,q) in candidates.items():
            for order in orders if f else ['none']:
                id=f'{j}_{plan}_{order}'
                if chosen and id not in chosen:continue
                terms=[(f,q['expr'],law(f.m,order))] if f else []
                result=combine(root.g,terms,edits)
                text=result.verilog(task.top,task.mod['ports'],recover=False).encode()
                yield id,text,dict(id=id,hash=sha(result.binary()),atoms=q,rtl=sha(text),score=result.score())


def run(a):
    tick=cpu()
    task=Task(a.inputs,a.hints)
    settings=dict(engine=code(),target=task.meta,search=a.search,mode=a.mode,layout=a.layout)
    report=dict(meta=settings,candidates={},measurements={},cpu=0.)
    if a.out.exists():
        report=json.loads(a.out.read_bytes())
        require(raw(settings)==raw(report['meta']),'configuration mismatch')
    with tempfile.TemporaryDirectory(prefix='modes-') as tmp:
        if a.mode=='probe':
            probe=Probe(Path(tmp)/'work',task.src,task.top)
            report['reference']=probe.default
        for key,rtl,q in cases(task,a.items,a.plan,a.order,a.search,a.take):
            if key in report['candidates']:continue
            r=q['rtl']
            if r not in report['measurements']:
                if a.mode=='probe':rec=probe.test(rtl)
                elif a.mode=='audit':
                    with tempfile.TemporaryDirectory(prefix='lane-proof-') as d:
                        h=Path(d)/'check'
                        rec=audit(h,task.src,rtl,task.top,canonical=True,replay=True)
                        if rec.get('verified') and a.layout:
                            require(a.platform,'platform needed')
                            rec['layout']=[]
                            for j in range(a.layout):
                                target=Path(d)/f'place{j}'
                                z=route(h,target,a.platform,repair=True,targeted='guarded')
                                rec['layout'].append(z)
                                print('route',j,z.get('verified'),z.get('area'),z.get('slack'),z.get('error'),flush=True)
                else:rec={}
                report['measurements'][r]=rec
            report['candidates'][key]=q
            result=report['measurements'][r]
            data=result.get('result_impl',result)
            print(key,r[:7],q['score'],data.get('area'),data.get('slack'),result.get('error'),flush=True)
            report['cpu']+=cpu()-tick
            write(a.out,report)
            tick=cpu()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('inputs','hints','out'):p.add_argument(key,type=Path)
    p.add_argument('--items',type=int,nargs='+',default=[0])
    p.add_argument('--order',nargs='+',default=['auto','reverse','forward'])
    p.add_argument('--plan',nargs='+',default=['input','learned@hybrid'])
    p.add_argument('--search',choices=['shannon','decompose'],default='decompose')
    p.add_argument('--mode',choices=['graph','probe','audit'],default='graph')
    p.add_argument('--take',nargs='+')
    p.add_argument('--layout',type=int,default=0)
    p.add_argument('--platform',type=Path)
    run(p.parse_args())
