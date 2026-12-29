"""Compose a synthesized readout with an entire processor block.

This is a measurement tool. An internal BDD pass does not authorize
deployment. External proof, timing and implementation are separate.
"""
from choose import (Bundle,Generator,torch,raw,sha,require,Path,cpu,Counter,code as generation)
from foldout import baselines,code as controls
from joint_flags import (recover,Control,Graph,reuse,base,roles,output_adjust,code as flags)
from adapt_word import (sources,module,discover,verify,rtl,library,write,measure,emit,
                 json,time,resource,argparse)
from reverse import action,execute,stamp
from types import SimpleNamespace
import re


def code():return sha(Path(__file__).read_bytes()+(controls()+generation()+flags()).encode())


def processor(src,side='auto',group=0):
    top,mod=module(src)
    field=discover(top,mod)
    rec,proof=list(field)[group] if group else next(field)
    plan=None
    if side!='none':
        try:rec,plan=recover(rec)
        except (ValueError,ArithmeticError):
            if side=='force':raise
    return rec,plan,proof


def flag_bus(rec,plan,b,tree):
    from joint_flags import emit as default
    if not hasattr(b,'wires'):return default(rec,plan,b,tree)
    s=rec.subject
    t=s.primary
    c=t.word.c
    g=Graph(s.g.n)
    g.out=[None]*len(s.g.out)
    pins=tuple(i*2 for i in range(s.g.n+1))
    ctrl=Control(g,[pins[i] for i in c.ctrl])
    buses=tuple(tuple(pins[i] for i in x) for x in c.operands)
    inp=tuple(tuple(ctrl.choose(buses[i][j] for i in idx) for j in range(len(c.result))) for idx in rec.keys)
    require(not any(x is not None for x in b.terminal),'independent flags only')
    ys,p,v,states=b.wires(ctrl,roles(ctrl,inp,t,s.modes),tree)
    ys=output_adjust(t,ctrl,inp,ys)
    if any(rec.tails):
        raw_=tuple(ys)
        for j in range(len(ys)):
            if any(x and j>=x[0] for x in rec.tails):
                ys[j]=ctrl.choose(raw_[j] if not u or j<u[0] else
                          raw_[u[0]-1] if u[1] else 0 for u in rec.tails)
    for j,y in zip(c.result,ys,strict=True):g.out[j]=y
    shared=reuse(rec,g,ys)
    prev=states[-1]
    final=execute(g,b.encoding,p[-1],v[-1],prev)
    inv=ctrl.signal(m.rule.origin^v for m,v in zip(s.modes,b.initial,strict=True))
    taps=(0,g.XOR(final,inv),g.XOR(prev,inv),g.XOR(prev,final))
    choose=Control(g,[pins[i] for i in c.extra])
    def tap(val):return taps[val>>1]^(val&1)
    for j,idx in enumerate(plan['pins']):
        g.out[idx]=choose.choose(ctrl.choose(tap(row[j+l*len(plan['pins'])]) for row in plan['signals'])
                      for l in range(1<<len(c.extra)))
    require(all(v is not None for v in g.out),'missing taps')
    return g.prune(),shared


def complete(rec,plan,b,tree,motion):
    if plan:
        require(motion=='reverse','external movement')
        return flag_bus(rec,plan,b,tree)
    return emit(rec,b,tree,motion)


def session(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actors={k:k for k in a.fixed}
    info={}
    for name,folder,kind in a.model:
        require(re.fullmatch('[A-Za-z][a-zA-Z0-9_]*',name) and name not in actors,'name')
        f=Path(folder)/('int8.safetensors' if kind in ('int8','dequant') else kind+'.safetensors')
        actor=Generator(f,kind if kind in ('int8','dequant') else 'auto')
        actors[name]=actor
        info[name]=actor.meta
    return actors,info


def render(src,a,models,info,lib):
    start=cpu()
    rec,plan,proof=processor(src,a.flags,a.group)
    s=rec.subject
    w=len(s.primary.word.c.result)
    values=tuple(t.rule for t in s.modes)
    ctx=Bundle.make(values,w,lib,a.codes)
    cfg=dict(code=code(),source=sha(src),models=info,tech=stamp(),proof=proof,flags=bool(plan),
             plan=sha(raw([rec.material(),plan])),params={k:v for k,v in vars(a).items()
               if k not in ('inputs','out','model','only','map')})
    results=dict(config=cfg,events={},charges={},metrics={},actions={},preparation=cpu()-start)
    pool={}
    def add(tag,b,note):
        g,shared=complete(rec,plan,b,a.tree,a.motion)
        h=sha(g.binary())
        if h not in pool:
            independent=verify(s,g)
            text=rtl(s,g)
            pool[h]=(text,dict(graph=h,score=g.score(),proof=independent,rtl=sha(text)))
        results['actions'][tag]=dict(pool[h][1],record=note,aliases=shared)
    for tag,b in baselines(values,w,'free',lib):add(tag,b,{})
    for name,actor in models.items():
        answers,costs=ctx.act(actor,a.budget,a.seed)
        results['events'][name]=dict(proposals=costs['proposals'],requests=costs['requests'])
        results['charges'][name]=dict(prediction=costs['prediction'],cpu=costs['cpu'])
        for kind,(b,note) in answers.items():add(name+'.'+kind,b,note)
    results.update(seal=sha(raw([results['events'],results['actions']])),cpu=cpu()-start)
    return s.top,{h:p[0] for h,p in pool.items()},results


def run(a):
    actors,info=session(a)
    lib=library()
    done=[]
    for name,src in sources(a):
        done.append(name)
        print(name,flush=True)
        t=cpu()
        wall=time.monotonic()
        top,pool,r=render(src,a,actors,info,lib)
        path=a.out/(name+'.json')
        path.parent.mkdir(exist_ok=True,parents=True)
        if path.exists():
            old=json.loads(path.read_bytes())
            require(raw(old['config'])==raw(r['config']) and old['seal']==r['seal'],'invalid resume')
            r['metrics']=old['metrics']
        write(path,r)
        print('ready',len(pool),r['cpu'],r['charges'],flush=True)
        seen=set()
        for tag,q in r['actions'].items():
            h=q['graph']
            print(name,tag,h[:9],q['score'],[q['record'].get(k) for k in ('encoding','index','command')],
                  flush=True)
            if h in seen:continue
            seen.add(h)
            if a.map:
                if h not in r['metrics']:
                    r['metrics'][h]=measure(pool[h],top)
                    write(path,r)
                m=r['metrics'][h]
                print(name,'measured',h[:9],m.get('area'),m.get('slack'),m.get('error'),round(cpu()-t,3),flush=True)
        r.update(overall=cpu()-t,wall=time.monotonic()-wall,peak=resource.getrusage(0).ru_maxrss)
        write(path,r)
    require(sorted(done)==sorted(a.only),'input set')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--model',action='append',nargs=3,default=[])
    p.add_argument('--fixed',nargs='*',default=['cheap','bound','wide'])
    p.add_argument('--codes',nargs='+',type=int,default=[0,2,1])
    p.add_argument('--tree',default='bk')
    p.add_argument('--motion',default='reverse')
    p.add_argument('--flags',choices=['auto','none','force'],default='auto')
    p.add_argument('--map',action='store_true')
    for k,v in dict(group=0,budget=6,seed=7309).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
