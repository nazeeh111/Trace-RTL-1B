"""Measure new and historical programs under the same decoder and prefix.

The carry MUX has two exactly equivalent AND/OR factorizations. A cut
through either chain changes how neighboring columns share logic. Never
replace the historical implementation simply because the graph is small.
"""
from lattice import Index,transform,truth,fee,need,code as bank
from crossing import (Path,np,torch,raw,sha,cpu,time,resource,Counter,json,require,read,
    argparse,training,unpack,pack,Instantiated,Domain,cost,complete,bind,db_open,fetch,zlib,
    code as parent,find,dataclass,defaultdict,factors,make,outcome,stamp,validate,layout)
from boundary import (Program,Scan,tree,AND,MUX,XOR)


def code():return sha(Path(__file__).read_bytes()+(parent()+bank()).encode())


def chain(program,variant,check=True):
    if variant==0:return program
    require(variant in (1,2),'chain expansion')
    y,n=program.roots
    start=4+program.pins
    if n//2<start:return program
    op,p,u,v=program.gates[(n>>1)-start]
    if op!=MUX:return program
    if u>>1==3:
        p,u,v=p^1,v,u
    if v>>1!=3 or (n&1)!=(v&1):return program
    z=u^(n&1)
    gate=list(program.gates)
    def both(a,b):
        i=2*(start+len(gate))
        gate.append((AND,a,b,0))
        return i
    def either(a,b):return both(a^1,b^1)^1
    if variant==1:n1=either(both(p,6),both(p^1,z))
    else:n1=both(either(p^1,6),either(p,z))
    r=Program(program.pins,tuple(gate),(y,n1))
    if not factors(r):return program
    if check:
        require(program.pins<=11,'pin limit')
        for w in range(1<<program.pins):
            require(r.table(w)==program.table(w),'MUX expansion')
    return r


def cheapest(table,mask):
    feasible=[k for k in sorted(table.books) if k&mask==mask]
    m=min(feasible,key=lambda v:int(table.cost[v]))
    return transform(*table.books[m])


def designs(older,tapped,demand,initial):
    # Old and new minimum, plus a universal implementation whose
    # wiring is shared across all instruction sets.
    return dict(original=initial[0],prior=cheapest(older,demand),
                taps=cheapest(tapped,demand),universal=transform(*tapped.books[len(tapped.cost)-1]))


def construct(cell,variant,phase,enc):
    r=chain(cell.rule,variant)
    steps=factors(r)
    if not steps:return cell
    return Scan(Instantiated(r,cell.settings,cell.initial,cell.terminal),
                max(0,len(steps)-phase),enc)


def program(values,key,decoder='nearest',seed=734):
    dom=Domain.make(values,key)
    state,plan,_,_,_=find(dom,decoder,{},np.random.default_rng(seed))
    inst=Instantiated.checked(values,unpack(key),plan)
    return inst,dict(assignments=plan,charge=cost(state),key=key.hex())


def lane(cell,variant,phase,enc,w,style):
    return construct(cell,variant,phase,enc).graph(w,tree(w-1,style))


def proposals(src,older,tapped,style,more):
    row,v,initial=src
    target=older.rules.target(v)
    keys=designs(older,tapped,target,initial)
    w=row['width']
    keep={}
    pool={}
    trials={}
    start=cpu()
    for name,key in keys.items():
        if key not in keep:
            cell,info=program(v,key)
            score=int(fee(older.rules.evaluate([key]).meta)[0])
            keep[key]=cell,dict(info,charge_cell=score)
        cell,info=keep[key]
        variants=[('',0,0,1)]
        if name in ('taps','universal'):
            variants.extend([('_left',1,1,1),('_right',2,1,2)])
            if more:variants.extend([('_or',1,0,1),('_and',2,0,2)])
        for ext,q,i,k in variants:
            g=lane(cell,q,i,k,w,style)
            h=sha(g.binary())
            pool[h]=g
            trials[name+ext]=dict(info,graph=h,score=g.score(),arm=[q,i,k])
    return pool,dict(id=row['digest'],family=row['family'],mask=target,width=w,
                     items=trials,build_s=cpu()-start)


def measure(src,older,tapped,a):
    _,v,_=src
    graphs,row=proposals(src,older,tapped,a.style,a.more)
    t=cpu()
    proof=validate(v,row['width'],graphs)
    t1=cpu()
    metrics=outcome(graphs)
    return dict(row,proof=proof,verification_s=t1-t,map_s=cpu()-t1,metrics=metrics)


def score(rows):
    stats=defaultdict(Counter)
    for r in rows:
        metrics=r['metrics']
        stats['resources'].update(cpu=r['build_s']+r['verification_s']+r['map_s'],
               implementation=r['map_s'],proof=r['verification_s'],n=len(metrics),
               errors=sum('error' in v for v in metrics.values()))
        for tag in ('original','prior'):
            base=metrics[r['items'][tag]['graph']]
            for name,p in r['items'].items():
                if name==tag:continue
                q=stats[tag+'/'+name]
                y=metrics[p['graph']]
                ok=y.get('slack',-99)>=0
                q.update(n=1,valid=int(ok))
                if base.get('slack',-99)<0:continue
                q.update(pair=int(ok),available=1)
                if not ok:continue
                net=100*(1-y['area']/base['area'])
                q.update(wins=int(net>0),loss=int(net<0),net=net,saved=max(net,0))
    return stats


def report(rows):
    d=score(rows)
    print(len(rows),dict(d['resources']),resource.getrusage(0).ru_maxrss,flush=True)
    for name,q in d.items():
        if name=='resources':continue
        print(name,q['valid'],q['pair'],q['wins'],q['loss'],round(q['net']/max(1,q['pair']),3),
              round(q['saved']/max(1,q['n']),3),flush=True)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old,_=Index.restore(a.old)
    new,_=Index.restore(a.new)
    require(old.rules.modes==new.rules.modes,'different opcode grammar')
    data=training(a.src,a.book,a.end)
    cfg=dict(version=code(),data=sha(raw(read(a.book))),old=sha(a.old.read_bytes()),
             new=sha(a.new.read_bytes()),style=a.style,more=a.more,tools=stamp())
    print('configuration',sha(raw(cfg)),flush=True)
    db=db_open(a.out,cfg)
    rows=[]
    for j in range(a.start,a.end,a.step):
        src=data[j]
        key=src[0]['digest'],'train',j
        result=fetch(db,key)
        if result is None:
            result=measure(src,old,new,a)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(result),4)))
        require(result['id']==key[0],'parent mismatch')
        rows.append(result)
        if len(rows)%16==0:report(rows)
        elif len(rows)%4==0 or len(rows)==1:print(j,dict(score(rows)['resources']),flush=True)
    report(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','old','new','out'):p.add_argument(k,type=Path)
    p.add_argument('--more',action='store_true')
    p.add_argument('--style',default='2')
    for k,x in dict(start=0,end=256,step=1).items():p.add_argument('--'+k,default=x,type=int)
    run(p.parse_args())
