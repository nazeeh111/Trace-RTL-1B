"""Make and verify substitutions inside a recovered CPU datapath.

Every search strategy gets identical arithmetic, control, permutation,
tree and source-recovery code. None may query the mapper to decide
what to offer. All observations are development measurements.
"""
from evaluate_edits import (Path,raw,sha,require,library,Counter,composition,contract,
       cpu,time,stamp,resource,json,argparse,torch,policies,code as task_code)
from write_edits import create,literal_first
from joint_flags import recover,emit as with_flags
from adapt_word import (discover,sources,module,verify,write,emit,rtl,measure,programs)
from joint_flags import code as lowering
from algebra import LABELS


def code():return sha(Path(__file__).read_bytes()+(lowering()+task_code()).encode())


def prepare(src,group=0,side='auto'):
    top,mod=module(src)
    r=list(discover(top,mod))[group] if group else next(discover(top,mod))
    rec,bound=r
    plan=None
    if side!='no':
        try:rec,plan=recover(rec)
        except (ValueError,ArithmeticError):
            if side=='yes':raise
    cfg=dict(source=sha(src),contract=bound,plan=sha(raw([rec.material(),plan])),
             flags=plan is not None,group=group)
    return rec,plan,cfg


def proposals(rec,plan,a,models,lib):
    s=rec.subject
    words=tuple(m.rule for m in s.modes)
    w=len(s.primary.word.c.result)
    for style in a.styles:
        for label in a.labels:
            k=LABELS.index(label)
            task=contract(words,style,k,lib)
            name=style+'.'+label
            for arm,actor in models.items():
                t=cpu()
                start,solutions,history=create(task,w,lib,actor,limit=a.limit,cap=a.cap,
                            rounds=a.rounds,seed=a.seed,next_=a.next)
                first=literal_first(solutions)
                choices=dict()
                if start:choices['start']=start
                if first:choices['first']=first
                if solutions:choices['best']=min(solutions,key=lambda u:u[1]['cost'])
                if a.all:
                    for j,e in enumerate(solutions):choices['p'+str(j)]=e
                yield name+'.'+arm,choices,history,cpu()-t
        for arm in ('static','catalogue'):
            t=cpu()
            choices={arm:b for b in programs(rec,lib,[arm],[style])}
            yield style+'.base.'+arm,choices,[],cpu()-t


def render(rec,plan,block,a):
    if plan:
        require(a.motion=='reverse','flag movement')
        g,shared=with_flags(rec,plan,block,a.tree)
    else:g,shared=emit(rec,block,a.tree,a.motion)
    proof=verify(rec.subject,g)
    text=rtl(rec.subject,g)
    return text,dict(aliases=shared,graph=sha(g.binary()),text=sha(text),proof=proof,score=g.score(),
              seal=sha(raw([block.cols,block.witness,block.enable,block.initial,block.gate,block.terminal])))


def make(src,a,models,info,lib):
    t=cpu()
    rec,plan,bound=prepare(src,a.group,a.flags)
    s=rec.subject
    opts={k:v for k,v in vars(a).items() if k not in
                ('only','inputs','out','model','map','print_only','inspect')}
    cfg=dict(boundary=bound,opts=opts,models=info,code=code(),technology=stamp())
    record=dict(cfg=cfg,actions={},times={},steps={},metrics={})
    pool={}
    for tag,result,hist,cost in proposals(rec,plan,a,models,lib):
        record['times'][tag]=cost
        record['steps'][tag]=hist
        for suffix,(block,note) in result.items():
            action=tag+'.'+suffix
            text,q=render(rec,plan,block,a)
            require(action not in record['actions'],'duplicate')
            record['actions'][action]=dict(q,program=note)
            pool[q['graph']]=text
    record['seal']=sha(raw([record['actions'],record['steps']]))
    record['generation']=cpu()-t
    return s.top,pool,record


def inspect(src,a,lib):
    from mutation_log import prepare as seed
    t=cpu()
    rec,plan,bound=prepare(src,a.group,a.flags)
    w=len(rec.subject.primary.word.c.result)
    print('controls',w,rec.material()['profile'],bound['flags'],flush=True)
    words=tuple(u.rule for u in rec.subject.modes)
    for style in a.styles:
        for label in a.labels:
            task=contract(words,style,LABELS.index(label),lib)
            best=seed(task,w,lib,a.limit)
            print(style,label,task.rel.n,[(k.origin,k.transition,k.emit,k.flag,k.end)
                for k in task.rel.rules],None if best is None else best[0].state(),round(cpu()-t,3),flush=True)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lib=library()
    models,info=policies(a.model)
    actors=dict(random='random',cheap='cheap',sweep='sweep',**models)
    names=[]
    for name,src in sources(a):
        print('case',name,flush=True)
        names.append(name)
        if a.inspect:
            try:inspect(src,a,lib)
            except (ValueError,ArithmeticError,StopIteration) as e:print('unavailable',type(e).__name__,str(e)[:100])
            continue
        t=cpu()
        wall=time.monotonic()
        top,pool,r=make(src,a,actors,info,lib)
        path=a.out/(name+'.json')
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            current=json.loads(path.read_bytes())
            require(raw(current['cfg'])==raw(r['cfg']) and current['seal']==r['seal'],'changed run')
            r['metrics']=current['metrics']
        write(path,r)
        print(len(pool),r['cfg']['boundary']['flags'],r['generation'],flush=True)
        by=Counter()
        for tag,x in r['actions'].items():
            h=x['graph']
            if h not in by:by[h]=len(by)+1
            print(tag,by[h],h[:9],x['score'],x['program'].get('token',''),flush=True)
        if a.map:
            for h,text in pool.items():
                if h not in r['metrics']:
                    r['metrics'][h]=measure(text,top)
                    write(path,r)
                v=r['metrics'][h]
                print('implementation',by[h],h[:9],v.get('area'),v.get('slack'),v.get('error'),
                      round(cpu()-t,3),flush=True)
        r.update(cpu=cpu()-t,wall=time.monotonic()-wall,peak=resource.getrusage(0).ru_maxrss)
        write(path,r)
    require(sorted(names)==sorted(a.only),'inputs changed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--model',action='append',nargs=3,default=[])
    p.add_argument('--styles',nargs='+',default=['free'])
    p.add_argument('--labels',nargs='+',default=['suppress'])
    p.add_argument('--tree',default='bk')
    p.add_argument('--motion',default='reverse')
    p.add_argument('--flags',choices=['auto','yes','no'],default='auto')
    p.add_argument('--next',choices=['first','proxy'],default='first')
    for k in ('inspect','all','map'):p.add_argument('--'+k,action='store_true')
    for k,v in dict(group=0,cap=3,rounds=2,limit=5,seed=716).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
