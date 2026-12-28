"""Compare classical and neural generation with a common orientation budget.

Choose a full circuit before opening the mapper. The same number of
retained signs is allowed at every internal node. Beam search gets to
price every candidate against retained children before pruning. Neural
search must prune from its own truth features alone. We report actual
CPU and cost queries separately because equal beam width does not imply
equal CPU.
"""
from polarity import (solve,code as builder,load_model,torch,program,library,np,
                      sha,raw,require,Path,time,Counter)
from factorial import (instance,load,cpu,db_open,stamp,json,zlib,resource,argparse,
                       graph,outcome,code as measurements)


def code():return sha(Path(__file__).read_bytes()+(builder()+measurements()).encode())


def roles(a):
    policies={k:(k,None,1) for k in a.narrow}
    nets={}
    models={}
    for pair in a.model:
        role,path=pair.split('=',1)
        require(role.isidentifier() and role not in models and role not in a.classic,'model label')
        net,h=load_model(Path(path))
        nets[role]=sha(Path(path).read_bytes())
        models[role]=net
    for width in a.width:
        for behavior in a.classic:policies[behavior+'.'+str(width)]=behavior,None,width
        for key,net in models.items():policies[key+'.'+str(width)]='network',net,width
    require(policies,'no arms')
    return nets,policies


def attempt(r,methods,a,lib):
    wall=time.monotonic()
    t=cpu()
    c=instance(r)
    cost=cpu()-t
    seed=a.seed^int(r['digest'][:8],16)
    pool={}
    answers={}
    exact=None
    for name,(role,net,width) in methods.items():
        start=cpu()
        expr,note=solve(c,role,net,width=width,cap=a.cap,lib=lib,seed=seed)
        if role=='exact':exact=note['cost']
        g=graph(expr,c,r['width'])
        h=sha(g.binary())
        note.update(graph=h,score=g.score(),total=cpu()-start)
        pool[h]=g
        answers[name]=note
    if exact is not None:require(all(x['cost']>=exact for x in answers.values()),'optimality')
    record=dict(parent=r['digest'],seed=seed,decisions=answers,candidates=len(pool),
                prepare=cost,proposal=cpu()-t,sealed=sha(raw([x['graph'] for x in answers.values()])))
    if a.measure:
        tick=cpu()
        record.update(metrics=outcome(pool))
        record.update(verification=cpu()-tick)
    return dict(record,cpu=cpu()-t,wall=time.monotonic()-wall)


def replay(record,c,lib):
    row=instance(record)
    produced=[]
    for k,info in c['decisions'].items():
        expr=row.materialize(program(info['trace']),lib)
        g=graph(expr,row,record['width'])
        require(sha(g.binary())==info['graph'],'replay mismatch')
        produced.append(info['graph'])
    return len(produced)


def trial(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started=cpu()
    lib=library()
    book=load(a.book)
    nets,policies=roles(a)
    setup=dict(config=code(),models=nets,methods=list(policies),seed=a.seed,cap=a.cap,
               section=a.fold,end=a.end,book=sha(raw(book)),library=stamp(),measure=a.measure)
    db=db_open(a.out,setup)
    print('prepared',sha(raw(setup)),list(policies),round(cpu()-started,3),flush=True)
    scores={k:Counter() for k in policies}
    measured=Counter()
    for i,r in enumerate(book['parts'][a.fold][:a.end]):
        if i%a.lanes!=a.lane:continue
        old=db.execute('select item from attempts where fold=? and idx=?',(a.fold,i)).fetchone()
        if old:
            data=json.loads(zlib.decompress(old[0]))
            require(r['digest']==data['parent'],'parent')
        else:
            require(not a.replay,'missing record')
            data=attempt(r,policies,a,lib)
            with db:db.execute('insert into attempts values(?,?,?,?)',
                           (r['digest'],a.fold,i,zlib.compress(raw(data),3)))
        if a.replay:replay(r,data,lib)
        for k,info in data['decisions'].items():
            stats=data.get('metrics',{}).get(info['graph'],{})
            area=stats.get('area',0.) if stats.get('slack',-1)>=0 else 0.
            scores[k].update(cost=info['cost'],aig=info['score'][0],
                             cpu=info['total'],trials=info['trials'],area=area,clean=int(area>0))
        measured.update(n=1,cpu=data['cpu'],wall=data['wall'],graphs=data['candidates'],
                        verification=data.get('verification',0),
                        errors=sum('error' in x for x in data.get('metrics',{}).values()))
        if measured['n']<=2 or measured['n']%25==0:print(i,dict(measured),flush=True)
    print('total',dict(measured),'peak',resource.getrusage(0).ru_maxrss)
    for k,v in scores.items():print(k,dict(v))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--model',nargs='*',default=[])
    p.add_argument('--width',nargs='+',type=int,default=[1,4])
    p.add_argument('--narrow',nargs='*',default=['neutral','myopic','exact'])
    p.add_argument('--classic',nargs='*',default=['beam','geometry','random','present'])
    p.add_argument('--fold',choices=['train','selection','transfer'],default='selection')
    for k,v in dict(cap=128,seed=701,lane=0,lanes=1,end=288).items():p.add_argument('--'+k,type=int,default=v)
    for k in ('measure','replay'):p.add_argument('--'+k,action='store_true')
    trial(p.parse_args())
