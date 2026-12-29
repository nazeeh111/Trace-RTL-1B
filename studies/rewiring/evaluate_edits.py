"""Blind prediction followed by exact rebinding, proof and optional mapping.

Evaluate guesses in the order issued. Also allow one submission after
a fixed number of interventions and rank that submission using the same
structural metric. No online measurement informs either submission.
"""
from write_edits import (Path,raw,sha,require,library,read,random,Counter,composition,contract,
                  arm,restore,starts,Task,Relation,static,generate,cpu,time,reference,
                  outcome,stamp,fetch,zlib,db_open,resource,json,argparse,np,torch,
                  Writer,search,literal_first,score,code as architecture)
import re


def code():return sha(Path(__file__).read_bytes()+architecture().encode())


def policies(specs):
    models={}
    cfg={}
    for name,folder,kind in specs:
        require(re.fullmatch('[A-Za-z][0-9a-zA-Z_]*',name) and name not in models
                and name not in ('initial','fixed','catalogue','random','cheap','sweep'),'bad name')
        file=Path(folder)/('int8.safetensors' if kind in ('row','bytes','dynamic') else kind+'.safetensors')
        q=Writer(file,'auto' if kind in ('last','initial') else kind)
        models[name]=q
        cfg[name]=q.meta
    return models,cfg


def trial(row,a,models,lib):
    t=cpu()
    wall=time.monotonic()
    w=row['width']
    words=restore(row)
    rel=Relation(words,arm(row))
    task,b,plan,net,pins=starts(row,lib,a.encoding,a.limit)
    cat,_=generate(Task(rel,lib),w,'catalogue',None,None)
    pool={}
    refs={}
    def submit(block,note):
        x=block.graph(w,'bk')
        h=sha(x.binary())
        pool[h]=x
        return dict(note,graph=h,score=x.score(),seal=sha(raw([block.cols,block.witness])))
    refs['fixed']=submit(static(rel,lib)[1],{})
    refs['initial']=submit(b,plan)
    refs['catalogue']=submit(cat[0][1],{})
    actors=dict(random='random',cheap='cheap',sweep='sweep',**models)
    solutions={}
    times={}
    for name,actor in actors.items():
        start=cpu()
        programs,hist=search(task,b,net,pins,w,actor,a.seed,a.cap,a.rounds,next_=a.next)
        literal=literal_first(programs)
        selected=min(programs,key=lambda p:p[1]['cost'],default=None)
        def decide(u):
            if not u:return
            x,d=u
            return submit(x,d)
        solutions[name]=dict(first=decide(literal),best=decide(selected),trace=hist)
        times[name]=cpu()-start
    prep=cpu()-t
    u,y=reference(words,w)
    for h,g in pool.items():require(h==sha(g.binary()) and u.load(g)==y,'incorrect candidate')
    proof=cpu()-t-prep
    metrics=outcome(pool) if a.map else {}
    details=dict(refs=refs,solutions=solutions,hashes=sorted(pool))
    return dict(parent=row['digest'],detail=details,seal=sha(raw(details)),times=times,
        proof=proof,prep=prep,cpu=cpu()-t,wall=time.monotonic()-wall,metrics=metrics,nodes=len(u.nodes))


def stats(rec,z,summary):
    detail=rec['detail']
    require(rec['seal']==sha(raw(detail)),'action record')
    refs=detail['refs']
    metrics=rec['metrics']
    maps=bool(metrics)
    if maps:require(set(detail['hashes'])==set(metrics),'missing mapped action')
    z.update(n=1,cpu=rec['cpu'],proof=rec['proof'],graphs=len(detail['hashes']),
       late=sum(x.get('slack',0)<0 for x in metrics.values()),
       failed=sum('area' not in x for x in metrics.values()))
    def area(p):
        if not p:return None
        if maps:
            q=metrics[p['graph']]
            if q.get('slack',-1)>=0:return q['area']
            return None
        return p['score'][0]
    base={k:area(r) for k,r in refs.items()}
    eligible=all(base.values())
    if eligible:z['eligible']+=1
    for name,t in detail['solutions'].items():
        counter=summary.setdefault(name,Counter())
        counter.update(cpu=rec['times'][name],programs=sum(q['events']['emitted'] for q in t['trace']),
            tries=sum(q['events']['requests'] for q in t['trace']))
        for kind in ('first','best'):
            q=t[kind]
            counter[kind+'.written']+=int(bool(q))
            val=area(q)
            if not eligible or not val:continue
            initial=base['initial']
            fixed=min(base.values())
            diff=100.*(1-val/initial)
            gain=100.*(1-val/fixed)
            counter[kind+'.valid']+=1
            counter[kind+'.signed']+=diff
            counter[kind+'.positive']+=max(0.,diff)
            counter[kind+'.beats']+=int(val<fixed)
            counter[kind+'.gain']+=max(0.,gain)
            counter[kind+'.worse']+=int(val>initial)


def show(z,summary):
    print('totals',{k:round(v,4) for k,v in z.items()},flush=True)
    for name,c in summary.items():
        print(name,*[round(c[k],4) for k in ('tries','cpu','first.written','first.beats','best.written',
                 'best.valid','best.beats','best.worse')],
             *[round(c[k]/z['n'],4) for k in ('first.gain','best.positive','best.signed','best.gain')],flush=True)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lib=library()
    book=read(a.book)
    models,info=policies(a.model)
    opts={k:v for k,v in vars(a).items() if k not in ('book','out','model','start','end','stride')}
    cfg=dict(book=sha(raw(book)),code=code(),models=info,settings=opts,technology=stamp() if a.map else {})
    db=db_open(a.out,cfg)
    z=Counter()
    summary={}
    print(sha(raw(cfg)),flush=True)
    for i in range(a.start,a.end,a.stride):
        r=book['parts'][a.part][i]
        key=r['digest'],a.part,i
        v=fetch(db,key)
        if not v:
            v=trial(r,a,models,lib)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
        require(v['parent']==r['digest'],'identity')
        stats(v,z,summary)
        if z['n']<3 or z['n']%16==0:show(z,summary)
    show(z,summary)
    print(dict(peak=resource.getrusage(0).ru_maxrss),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--model',action='append',nargs=3,default=[])
    p.add_argument('--map',action='store_true')
    p.add_argument('--part',choices=['train','selection','transfer'],default='train')
    p.add_argument('--next',choices=['first','proxy'],default='first')
    for k,v in dict(start=3776,end=3840,stride=1,cap=3,rounds=2,encoding=2,limit=5,seed=716).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
