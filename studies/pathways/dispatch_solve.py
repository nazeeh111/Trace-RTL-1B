"""Decode the specified relations in a process isolated from the ALU parser."""
from fork_trial import (sha,raw,check,cpu,resource,Counter,defaultdict,json,Path,
    BASE,freeze,decoder,price_model,order,argparse)
from fork_search import solve,Plan,METHODS,native,Problem
import fork_search,gzip


def contest(items,actor,parent,mode,plan):
    start=cpu()
    tasks=[(Problem(tuple(x),tuple(a),m),10) for x,a,m in items]
    check(0<len(tasks)<=512,'query count')
    if mode=='classical':
        choices,_,lens,stats=native(tasks,plan.width,plan.slots)
        roster=[dict(initial=len(row),total=len(row),expansions=n) for row,n in zip(choices,lens,strict=True)]
    else:
        choices,roster,stats=solve(tasks,actor,mode,plan,parent)
    for qs,(p,n) in zip(choices,tasks,strict=True):
        for w in qs:w.verify(p)
    return dict(solutions=[[[w.gates,w.roots] for w in zs] for zs in choices],
                   roster=roster,stats=dict(stats),cpu=cpu()-start)


def run(a):
    freeze()
    start=cpu()
    plan=Plan(width=a.width,chunk=a.chunk)
    plan.validate()
    actor=parent=None
    if set(a.modes)-{'classical','structural','uniform'}:
        actor=decoder(a.parts,a.writer,v4=a.root/'outcomes/full87',update=a.update,
                 expected=a.index,capacity=a.capacity)
    if set(a.modes)&{'ratio','delta'}:
        check(actor is not None and a.writer=='v5','reference')
        parent=decoder(a.parts,'v4',v4=a.root/'outcomes/full87',capacity=a.capacity)
    metadata=dict(software=sha(Path(__file__).read_bytes()+fork_search.code().encode()),
          writer=actor.model.metadata if actor else None,scope='development',width=a.width,
          chunk=a.chunk,arms=list(a.modes),reference=parent.model.metadata if parent else None)
    seen=set()
    print('ready',sha(raw(metadata)),round(cpu()-start,3),flush=True)
    for name in a.expected:
        src=a.out/(name+'.ask.json')
        check(src.is_file() and name not in seen,'missing or repeated file')
        seen.add(name)
        blob=src.read_bytes()
        data=json.loads(blob)
        file=a.out/(name+'.'+a.stem+'.json.gz')
        header=dict(ask=sha(blob),config=metadata)
        if file.exists():
            answer=json.loads(gzip.decompress(file.read_bytes()))
            check(raw({k:answer[k] for k in header})==raw(header),'different session')
            continue
        answers={}
        for mode in a.modes:
            vals=contest(data['items'],actor,parent,mode,plan)
            answers[mode]=vals
            print(name,mode,sum(bool(q) for q in vals['solutions']),sum(map(len,vals['solutions'])),
                  round(vals['cpu'],3),resource.getrusage(0).ru_maxrss,flush=True)
        tmp=file.with_suffix('.writing')
        tmp.write_bytes(gzip.compress(raw(dict(header,models=answers)),mtime=0))
        tmp.replace(file)
    print('cost',round(cpu()-start,3),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','out'):p.add_argument(k,type=Path)
    p.add_argument('--parts',type=Path,default=BASE/'policy')
    p.add_argument('--expected',nargs='+',required=True)
    p.add_argument('--writer',choices=['off','permuted','v3','v4','v5'],required=True)
    p.add_argument('--update',type=Path)
    p.add_argument('--index')
    p.add_argument('--stem',required=True)
    p.add_argument('--modes',nargs='+',choices=[*METHODS,'classical'],required=True)
    for key,d in dict(width=64,chunk=8,capacity=96).items():p.add_argument('--'+key,type=int,default=d)
    run(p.parse_args())

