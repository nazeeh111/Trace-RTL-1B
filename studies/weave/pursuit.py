"""Run the preimage program writer on the processor development set.

Hide mapping and proof outcomes until the programs for each design have
been constructed. Each arm receives one quota per contract. CPU timing
for prediction is recorded separately from shared compilation, proof,
deduplicated mapping and cache I/O.
"""
from lookahead import (models,strategies,code as logic,Task,Relation,
             torch,sha,raw,cpu,time,json,Path,resource,library,require,argparse,write)
from processor import (sources,recover,compiled,verify,outcome,STYLES,
             code as processor)
import re


def code():return sha(Path(__file__).read_bytes()+(processor()+logic()).encode())


def plans(s,nets,a,lib):
    width=len(s.primary.word.c.result)
    values=s.side or tuple(t.rule for t in s.modes)
    for style in a.styles:
        try:task=Task(Relation(values,style),lib)
        except ValueError:continue
        for arm,actions,stats,dt in strategies(task,width,nets,a,lib):
            for j,(path,b,c,estimate) in enumerate(actions):
                note=dict(path=path,style=style,arm=arm,index=j,price=c,estimate=estimate,
                          steps=stats,seconds=dt,seal=sha(raw([b.cols,b.witness])))
                yield b,note


def compile_all(s,lib,acts,a):
    results={}
    graphs={}
    checked={}
    t=cpu()
    for b,note in acts:
        for name,g,tag in compiled(s,b,note,lib,a.trees,a.method,False):
            require(name not in results,'label collision')
            h=tag['graph']
            if h not in graphs:
                graphs[h]=g
                checked[h]=verify(s,g)
                print(name,h[:9],tag['path'],tag['score'],checked[h]['nodes'],
                      round(cpu()-t,2),flush=True)
            results[name]=dict(tag,proof=checked[h])
    return results,graphs


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    nets,meta=models(a)
    require(all(re.fullmatch('[A-Za-z0-9_-]+',k) for k in nets),'method name')
    lib=library()
    a.out.mkdir(parents=True,exist_ok=True)
    seen=set()
    for name,src in sources(a):
        seen.add(name)
        t=cpu()
        start=time.monotonic()
        s=recover(src,a.main,a.other)
        target=a.out/(name+'.json')
        cfg=dict(code=code(),processor=processor(),source=sha(src),weights=meta,
                 main=a.main,other=a.other,arms=list(nets),styles=a.styles,trees=a.trees,
                 beam=a.beam,take=a.take,retain=a.retain,diverse=a.diverse,
                 depth=a.depth,method=a.method)
        prep=cpu()-t
        acts=list(plans(s,nets,a,lib))
        produced=cpu()-t-prep
        results,pool=compile_all(s,lib,acts,a)
        decision=sha(raw([[k,v['graph'],v['path']] for k,v in results.items()]))
        rec=dict(cfg=cfg,actions=results,metrics={},plan=decision,preparation=prep,
                 production=produced,verification=cpu()-t-prep-produced)
        if target.exists():
            old=json.loads(target.read_bytes())
            require(raw(old['cfg'])==raw(cfg) and old['plan']==decision,'stale job')
            rec['metrics']=old['metrics']
        write(target,rec)
        if a.map:
            pending=[k for k in pool if k not in rec['metrics']]
            for j in range(0,len(pending),5):
                result=outcome({h:pool[h] for h in pending[j:j+5]})
                for h,q in result.items():
                    print(h[:9],q.get('area'),q.get('slack'),q.get('error',''),flush=True)
                rec['metrics'].update(result)
                write(target,rec)
        rec.update(cpu=cpu()-t,wall=time.monotonic()-start,peak_kib=resource.getrusage(0).ru_maxrss)
        write(target,rec)
        print('done',name,len(rec['actions']),len(pool),rec['cpu'],flush=True)
    require(seen==set(a.only),'missing source')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','out'):p.add_argument(k,type=Path)
    p.add_argument('--model',nargs='*',default=[])
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--controls',nargs='*',choices=('catalogue','floor','scalars'),default=['catalogue'])
    p.add_argument('--trees',nargs='+',choices=('bk','sk','ks','linear'),default=['bk','linear'])
    p.add_argument('--method',choices=('mux','generate'),default='mux')
    p.add_argument('--styles',nargs='+',choices=STYLES,default=list(STYLES))
    p.add_argument('--map',action='store_true')
    p.add_argument('--diverse',action=argparse.BooleanOptionalAction,default=True)
    for k,v in dict(beam=1,depth=4,take=1,retain=1,main=0,other=-1).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

