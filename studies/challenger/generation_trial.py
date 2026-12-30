"""Exploratory search with model-dependent programs and bit schedules.

Use this for constructor diagnostics on exposed processors and synthetic
training data. It is separate from the fixed-panel transfer comparison.
Every guide gets the same 20 seeds and 40 mutation calls. Only three
implementations can supply feedback to any one method.
"""
from variation import (Evolution,Alternative,parse,Path,sha,raw,require,np,torch,code as generation)
from processor_study import (source,write,library,Jurors,advisors,cpu,json,argparse,
     measure,rtl,best,resource,code as evaluation)
from ballot import reported
from cohort import outcome,parents,Site
from comparison import show
import gc


def code():return sha(Path(__file__).read_bytes()+(generation()+evaluation()).encode())


def select(r,name,table):
    position,_=r.pred[name].choose(r.kernel,table,r.all)
    return position,r.keys[position]


def contest(site,lib,models,arms,a):
    begin=cpu()
    panels={}
    fields={}
    seed={}
    for name in arms:
        t=cpu()
        f=Evolution(site,lib,auxiliary=a.aux)
        f.evolve(name,models,seed=a.seed)
        r=f.observe({name:models[name]} if name in models else {})
        seed[name]=dict(scores=r.signature(),history=f.history,ancestors=f.generation,seal=f.seal(),
                        unique=len(f.graph),queries=f.queries,cpu=cpu()-t)
        fields[name],panels[name]=f,r
        print('guided',name,'queries',f.queries,len(f.graph),round(cpu()-t,2),flush=True)
    require(len({sha(raw(p['history'][:20])) for p in seed.values()})==1,'initial choices')
    ref=seed[arms[0]]['history'][3][1]
    nominations={k:[] for k in arms}
    past={k:[] for k in arms}
    metrics={}
    proofs={}
    plans={}
    def observe(current):
        groups={}
        for name,h in current:
            if h in proofs:continue
            f=fields[name]
            proofs.update(f.check([h]))
            plans[h]=f.plan[h]
            groups[h]=f.graph[h]
        if groups:
            if a.instrument=='proxy':
                metrics.update(outcome(groups))
            else:
                subject=site.rec.subject
                for h,g in groups.items():
                    text=rtl(subject,g)
                    metrics[h]=dict(measure(text,subject.top),text=sha(text))
            for h in groups:
                v=metrics[h]
                require('area' in v,'missing implementation')
                print('measured',h[:9],v['area'],v['slack'],plans[h],round(cpu()-begin,2),flush=True)
    for j in range(3):
        current={name:select(r,name,past[name]) for name,r in panels.items()}
        observe([(name,h) for name,(ix,h) in current.items()])
        for name,(ix,h) in current.items():
            nominations[name].append(h)
            past[name].append((ix,reported(metrics[h])))
    if not site.rec:observe([(arms[0],ref)])
    winners={k:best(metrics,ids) for k,ids in nominations.items()}
    for name,h in winners.items():
        v=metrics.get(h,{})
        print('winner',name,h[:9] if h else None,v.get('area'),v.get('slack'),flush=True)
    return dict(reference=ref,nominated=nominations,metrics=metrics,winners=winners,proofs=proofs,
           panels=seed,plans=plans,cpu=cpu()-begin,peak=resource.getrusage(0).ru_maxrss)


def reconstruct(x,field):
    for k,p in x['panels'].items():
        require(sha(raw(p['history']))==p['seal'],'panel changed')
        for plan,h in p['history']:
            g=field.emit(plan)
            require(sha(g.binary())==h,'program mismatch')
            field.graph[h]=g
            field.plan[h]=plan
        require(len(p['history'])==60 and set(x['nominated'][k])<={h for _,h in p['history']},
            'invalid admission')
    return dict(field.check(list(field.graph)))


def run(a):
    models,identities=advisors(a.model)
    require(a.guides and len(set(a.guides))==len(a.guides) and
             set(a.guides)<=set(models)|{'size','cover','blend'},'guides')
    config=dict(code=code(),instrument=a.instrument,seed=a.seed,guides=a.guides,learners=identities,
             auxiliary=a.aux,task=a.task)
    lib=library()
    a.out.mkdir(exist_ok=True,parents=True)
    if a.task=='screen':
        def incoming():
            for path in a.sources:
                original,subject,_,f=source(path,lib,dict(family='hybrid',auxiliary=a.aux))
                yield path.stem,sha(original),f.site
    else:
        require(a.instrument=='proxy','synthetic screen is separate from RTL')
        def incoming():
            for i,row in parents(a.book,'dev')[a.start:a.stop]:
                yield str(i),row['digest'],Site.synthetic(row)
    rows=[]
    for name,parent,site in incoming():
        file=a.out/(name+'.json')
        print('source',name,site.w,flush=True)
        if file.exists():
            doc=json.loads(file.read_bytes())
            require(doc['parent']==parent and doc['config']==config,'stale comparison')
        else:
            result=contest(site,lib,models,a.guides,a)
            doc=dict(result,config=config,parent=parent)
            write(file,doc)
        if a.all:
            replay=reconstruct(doc,Evolution(site,lib,auxiliary=a.aux))
            print('all proven',len(replay),flush=True)
        rows.append(doc)
        gc.collect()
    if a.task=='dev':show(rows,a.guides[0])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='task',required=True)
    for k in ('dev','screen'):
        q=sub.add_parser(k)
        q.add_argument('out',type=Path)
        if k=='dev':
            q.add_argument('book',type=Path)
            q.add_argument('--start',type=int,default=36)
            q.add_argument('--stop',type=int,default=38)
        else:q.add_argument('sources',type=Path,nargs='+')
        q.add_argument('--model',nargs=2,action='append',default=[])
        q.add_argument('--guides',nargs='+',required=True)
        q.add_argument('--instrument',choices=('proxy','rtl'),default='proxy')
        q.add_argument('--aux',choices=('keep','linear','bk','early','published'),default='keep')
        q.add_argument('--seed',type=int,default=29611)
        q.add_argument('--all',action='store_true')
    torch.set_num_threads(1)
    run(p.parse_args())

