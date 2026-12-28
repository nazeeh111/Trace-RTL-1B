"""Generate and verify arithmetic and control cones in processor RTL.

Neither module names nor operation names reach the neural model. A
program is a list of typed gates with a shared complete specification
over the legal input pins. Code is emitted only after reconstructing the
full implementation and checking its visible functions. The screen is
strictly a development tool. The release path additionally needs source
proof, netlist proof, mapping constraints and independent replay.
"""
from arena import (Task,Relation,Analyzer,library,author,torch,require,Counter,
        raw,sha,Path,random,resource,cpu,time,json,load,write,np,models,direct,
        strategies,static,beam,composition,argparse,code as learner)
from program import GATES,STYLES
from rollout import material,read_path
from surfaces import (recover,plans,residual,compile_graph,base,cells,
              sources,outcome,code as interface)


def code():return sha(Path(__file__).read_bytes()+(learner()+interface()).encode())


def programs(s,nets,a,lib):
    # Generate independently in all three response contracts. Only use
    # output-deduplication for proposal accounting, never for proof.
    n=len(s.primary.word.c.result)
    values=s.side or tuple(t.rule for t in s.modes)
    for style in a.styles:
        try:task=Task(Relation(values,style),lib)
        except ValueError:continue
        for name,seq,stats,seconds in strategies(task,n,nets,a,sha(raw([n,style]))):
            for j,(path,b,c,forecast) in enumerate(seq):
                note=dict(path=path,style=style,arm=name,index=j,price=c,
                       estimate=forecast,steps=stats,seconds=seconds,
                       seal=sha(raw([b.cols,b.witness])))
                if a.keep_path and path:
                    for m in range(1,len(path)):
                        item=path[:m]
                        pp,q,charge,z=next(direct(task,[item],n))
                        yield q,dict(note,path=pp,arm=name+'step'+str(m),
                              seal=sha(raw([q.cols,q.witness])),estimate=z,price=charge)
                yield b,note


def compiled(s,b,note,lib,trees,method,check=True):
    n=len(s.primary.word.c.result)
    for kind in trees:
        network=base(n-1,kind)
        policy=cells(network,method,random.Random(270))
        for use,x in residual(s,b,lib) if s.side else [((),None)]:
            g,q=compile_graph(s,b,network,policy,x,verify_all=check)
            tag='.'.join((note['style'],note['arm'],str(note['index']),kind,
                          method,''.join(map(str,use)) or 'solo'))
            proposal=dict(note,tree=kind,method=method,residual=use,score=g.score(),
                          graph=sha(g.binary()),proof=q)
            yield tag,g,proposal


def reconstruct(s,q,lib):
    values=s.side or tuple(t.rule for t in s.modes)
    task=Task(Relation(values,q['style']),lib)
    path=q['path']
    if path is None:
        require(q['arm']=='classic','missing instructions')
        _,b=static(task.rel,lib)
    else:b=next(direct(task,[path],len(s.primary.word.c.result)))[1]
    require(q['seal']==sha(raw([b.cols,b.witness])),'inconsistent replay')
    for name,g,tag in compiled(s,b,q,lib,[q['tree']],q['method'],False):
        if tuple(tag['residual'])!=tuple(q['residual']):continue
        require(tag['graph']==q['graph'],'inconsistent program')
        return g
    raise ValueError('suffix no longer available')


def verify(s,g):
    from compose import verify as prove
    from surfaces import Graph,clone
    # Share the exact structural interning table for the two complete
    # modules. Prove every mismatching root with a ROBDD and replay
    # structural equality on the complement in a second fresh graph.
    # Compiling unrelated untouched outputs as BDDs can blow up.
    h=Graph(s.g.n)
    a=clone(s.g,h,s.g.out)
    b=clone(g,h,g.out)
    changed=[j for j,(v,w) in enumerate(zip(a,b,strict=True)) if v!=w]
    return prove(s.g,g,s.primary.word.c,changed)


def proposal(s,nets,a,lib):
    used={}
    for b,note in programs(s,nets,a,lib):
        for name,g,tag in compiled(s,b,note,lib,a.trees,a.method,False):
            k=tag['graph']
            if k not in used:used[k]=verify(s,g)
            yield name,g,dict(tag,proof=used[k])


def run(a):
    torch.set_num_threads(1)
    nets,names=models(a)
    lib=library()
    a.out.mkdir(parents=True,exist_ok=True)
    seen=set()
    for name,src in sources(a):
        seen.add(name)
        t=cpu()
        start=time.monotonic()
        s=recover(src,a.main,a.other)
        target=a.out/(name+'.json')
        cfg=dict(code=code(),source=sha(src),weights=names,main=a.main,other=a.other,
                 styles=a.styles,trees=a.trees,beam=a.beam,mix=a.mix,take=a.take,
                 depth=a.depth,method=a.method,path=a.keep_path)
        rec=dict(cfg=cfg,actions={},metrics={})
        if target.exists():
            old=json.loads(target.read_bytes())
            require(raw(old['cfg'])==raw(cfg),'stale job')
            rec['metrics']=old['metrics']
        pool={}
        for label,g,q in proposal(s,nets,a,lib):
            require(label not in rec['actions'],'label collision')
            rec['actions'][label]=q
            k=q['graph']
            if k not in pool:
                pool[k]=g
                print(label,k[:9],q['path'],q['score'],q['proof']['nodes'],
                      round(cpu()-t,2),flush=True)
                write(target,rec)
        if a.map:
            pending=[k for k in pool if k not in rec['metrics']]
            for j in range(0,len(pending),6):
                part={h:pool[h] for h in pending[j:j+6]}
                result=outcome(part)
                for h,q in result.items():print(h[:9],q.get('area'),q.get('slack'),q.get('error',''),flush=True)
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
    p.add_argument('--controls',nargs='*',choices=('random','greedy','beam'),default=['greedy','beam'])
    p.add_argument('--trees',nargs='+',choices=('bk','sk','ks','linear'),default=['bk','linear'])
    p.add_argument('--method',choices=('mux','generate'),default='mux')
    p.add_argument('--styles',nargs='+',choices=STYLES,default=list(STYLES))
    p.add_argument('--map',action='store_true')
    p.add_argument('--keep-path',action='store_true')
    for k,v in dict(beam=6,take=1,depth=4,mix=0.,main=0,other=-1).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())

