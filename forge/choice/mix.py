"""Build and extract proved alternatives across different generated programs."""
import time,json,sys,argparse
from pathlib import Path
from unify import Arena,ROOT,Graph
from extract import flow,optimize,realize
from fit import Score
from study import Plan,Datapath,abc,cpu
from compiler import Compiler
from quotient import Synthesis,load_scorer
from build import load_model
from radix import lower
from screen import diagnostic,sha
import torch

def variants(mod,guard,word,beam=12,limit=18):
    # The same width, recipes and rules are exposed to all training arms.
    # Cross-program equivalences do not depend on library measurements.
    e=Synthesis(mod,Plan(),guard,beam=beam,scorer=word,limit=limit)
    e.plus=True
    core=e.run()
    yield 'program',core
    g,n=lower(core,1)
    if n:yield 'planes',g
    yield 'balanced',abc(g,1)
    e=Synthesis(mod,Plan(stride=4,cmp=4,rotate=-1),guard,beam=beam)
    e.g.quotient=None;e.plus=True
    k=e.run()
    yield 'prefix',k
    k,n=lower(k,2)
    if n:yield 'reverse',k
    yield 'refactor',abc(k,3)
    c=Compiler(mod,1).run()
    yield 'compiler',c
    yield 'syn2',abc(c,2)
    e=Datapath(mod,Plan(stride=1,mode=2,orprop=True,cmp=3,rotate=1,masks=False))
    u=e.run()
    yield 'orprop',u
    yield 'rewrite',abc(u,1)

def build(mod,guard,word,critic,**kw):
    seen=set()
    items=[]
    stats=[]
    for name,h in variants(mod,guard,word,**kw):
        if h.score()[0]==0:continue
        ident=sha(h.binary())
        if ident in seen:continue
        seen.add(ident)
        items.append((name,h))
    if not items:raise ValueError('no nonconstant choice')
    if critic is not None:
        scores=critic.batch([h for name,h in items])
    else:scores=[(None,None,None)]*len(items)
    p=Arena(items[0][1].n)
    try:
        for (name,h),(area,delay,c) in zip(items,scores):
            matches=p.insert(h,name,c)
            stats.append(dict(name=name,nodes=h.score()[0],height=h.score()[1],predicted_area=area,
                              predicted_delay=delay,matched=matches))
        return p,items,stats
    except BaseException:
        p.close()
        raise

def extract(pool,method,price,mip_nodes=48,depth=0):
    if method=='mip':return optimize(pool,price,depth,max_nodes=mip_nodes)
    if method=='flow':
        selected=flow(pool,price)
        g,bad=realize(pool,selected)
        if bad:raise ArithmeticError('cyclic choice')
        return g,dict(method=method,implemented=len(selected))
    raise ValueError(method)

def run(args):
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    guard=load_model(args.guard) if args.guard!='none' else None
    word=load_scorer(args.word)
    predictor=Score(args.credit) if args.credit else None
    for top in args.tops:
        source=(args.dev/(top+'.v')).read_bytes()
        mod=json.loads((args.dev/(top+'.json')).read_text())['modules'][top]
        data=dict(top=top,results=[])
        start=cpu()
        try:
            pool,items,stats=build(mod,guard,word,predictor,beam=args.beam,limit=args.limit)
            data.update(input=stats,pool=pool.report(),cpu=round(cpu()-start,4))
            print(top,'pool',data['cpu'],data['pool'],flush=True)
            def emit():
                for method in args.methods:
                    for label in args.prices:
                        t=cpu()
                        price=label if label in ('typed','unit') else float(label)
                        h,info=extract(pool,method,price,args.nodes,args.depth)
                        yield f'{method}-{label}',h,info,cpu()-t
                for name,h in items:
                    if args.all or name in ('balanced','compiler'):yield name,h,{},0.
            cache={}
            dest=args.out/(top+'.json')
            for name,h,info,c in emit():
                if args.abc and name.split('-')[0] in ('mip','flow'):h=abc(h,args.abc)
                rtl=h.verilog(top,mod['ports']).encode()
                key=sha(rtl)
                (args.out/(top+'-'+name+'.v')).write_bytes(rtl)
                if key not in cache:
                    metrics={} if args.generate else diagnostic(source,rtl,top,formal=True)
                    cache[key]=metrics
                area,delay,_=predictor(h) if predictor else (None,None,None)
                metrics=cache[key]
                rec=dict(name=name,sha=key,cpu=round(c,5),score=h.score(),predicted_area=area,predicted_delay=delay,
                         exact=info,implementation=metrics)
                data['results'].append(rec)
                dest.write_text(json.dumps(data,indent=2)+'\n')
                print(top,name,h.score(),round(c,3),info.get('status'),round(area or 0,3),round(delay or 0,3),
                      metrics.get('area'),metrics.get('slack'),metrics.get('ok'),flush=True)
        finally:
            if 'pool' in locals():pool.close();del pool

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dev',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('tops',nargs='+')
    p.add_argument('--guard',default=str(ROOT/'weights/paired-f17.safetensors'))
    p.add_argument('--word',default=str(ROOT/'weights/word.safetensors'))
    p.add_argument('--credit',type=Path)
    p.add_argument('--methods',nargs='+',default=['mip','flow'])
    p.add_argument('--prices',nargs='+',default=['unit','typed','.65'])
    p.add_argument('--all',action='store_true')
    p.add_argument('--generate',action='store_true')
    for name,val in [('beam',12),('limit',18),('nodes',48),('depth',0),('abc',1)]:
        p.add_argument('--'+name,type=int,default=val)
    run(p.parse_args())
