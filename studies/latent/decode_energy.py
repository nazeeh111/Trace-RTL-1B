"""Construct a word circuit by conditional minimization, before any mapping.

The learned action at each site is a pair of truth tables together with a
carry phase. The feasible alphabet is computed exactly. Infer the meanings
of its symbols *jointly* from the other instructions in the word. No
candidate from implementation, validation or a processor is an input.
"""
from fit_energy import (Alphabet,library,arm,static,sha,raw,require,cpu,time,resource,random,math,
       Counter,parents,np,stamp,fetch,db_open,zlib,json,argparse,Relation,restore,Path,choices,
       specification,describe,colors,torch,load,links,graph_input,code as learner)
from assignments import (Task,generate,composition,shared,rank,reference,outcome)


def code():return sha(Path(__file__).read_bytes()+learner().encode())


def prepare(net,w,keep,count):
    x,e,g=specification(net,w)
    edge,coef=links(e)
    menus=[]
    for block,q in net.proposals(w,keep,count):
        d=q['design']
        legal=choices(net,d)
        tab=q['witness']
        require(all(u in v for u,v in zip(tab,legal,strict=True)),'invalid initial assignment')
        tables=np.concatenate(legal)
        menus.append((d,tab,legal,(x,describe(net,d,g),colors(net,d,tab),edge,coef),
                     colors(net,d,tables),q['score']))
    return menus,e


def cost(offset,u,v,w,k,c):
    right=w[c]
    left=v[c]
    pair=np.einsum('itar,jtar,tij->',left,right,k,optimize=False)
    return float(offset+(u[c].sum()+.5*pair)/math.sqrt(len(c)))


def minimize(offset,u,v,w,k,slices,initial,sweeps):
    """Deterministic Gauss-Seidel updates. Kernels are symmetric and have
    zero diagonal, so the exact change includes both incident half-edges."""
    c=initial.copy()
    before=cost(offset,u,v,w,k,c)
    moves=0
    delta=0.
    for sweep in range(sweeps):
        n=moves
        order=range(len(c)) if sweep%2==0 else range(len(c)-1,-1,-1)
        for i in order:
            sub=slices[i]
            if sub.stop-sub.start==1:continue
            msg=np.einsum('jtar,tj->tar',w[c],k[:,i])
            val=u[sub]+np.einsum('itar,tar->i',v[sub],msg)
            old=c[i]-sub.start
            b=int(val.argmin())
            change=val[b]-val[old]
            if change<-1e-7:
                c[i]=sub.start+b
                delta+=change
                moves+=1
        if n==moves:break
    after=cost(offset,u,v,w,k,c)
    require(math.isclose(after,before+delta/math.sqrt(len(c)),abs_tol=3e-5,rel_tol=3e-6),'field update')
    return c,before,after,moves


@torch.inference_mode()
def predict(model,menus,e,sweeps=4,restarts=2,verify=False):
    require(sweeps>=0 and restarts in (1,2,3),'solver budget')
    if not menus:return []
    x,z,c,edge,coef,ids=graph_input([q[3] for q in menus])
    _,n,_=e.shape
    offset,g,h,k=model.parts(x,z,coef,ids)
    ix=np.repeat(np.arange(len(ids)),[len(a) for _,_,opts,*_ in menus for a in opts])
    col=torch.tensor([a for q in menus for a in q[4]],dtype=torch.float32)
    u,v=model.factors(g[ix],h[ix],col)
    w=v*(model.scale[None,:,:,None]*v.new_tensor([1.,-1.])[None,None,:,None])/math.sqrt(model.rank)
    kernel=np.zeros((len(z)*n,n,2),dtype=np.float64)
    kernel[edge[0].numpy(),edge[1].numpy()%n]=k.numpy()
    offset,u,v,w=(a.double().numpy() for a in (offset,u,v,w))
    f=0
    decoded=[]
    for j,(d,tab,opts,*_) in enumerate(menus):
        k=kernel[j*n:(j+1)*n].transpose(2,0,1)
        require(np.array_equal(k,k.transpose(0,2,1)),'asymmetric')
        ends=np.cumsum([len(a) for a in opts])
        slices=[slice(int(a),int(b)) for a,b in zip([0]+ends.tolist()[:-1],ends)]
        first=np.array([int(np.where(t==i)[0][0])+s.start for i,t,s in zip(tab,opts,slices,strict=True)])
        last=ends-1
        interval=slice(f,f+int(ends[-1]))
        f=interval.stop
        us=u[interval]
        seeds=[first,last,np.array([s.start+int(us[s].argmin()) for s in slices])]
        scores=[minimize(offset[j],us,v[interval],w[interval],k,slices,s,sweeps) for s in seeds[:restarts]]
        pick=min(range(restarts),key=lambda a:scores[a][2])
        val,_,y,moves=scores[pick]
        table=np.concatenate(opts)[val].tolist()
        decoded.append(dict(design=d,table=table,prediction=y,canonical=scores[0][1],moves=moves,
                        restart=pick,changed=int((val!=first).sum()),support=int(ends[-1])))
    require(f==len(u),'unused proposals')
    if verify:
        scores=model(x,z,c,edge,coef,ids).double().numpy()
        require(np.allclose([q['canonical'] for q in decoded],scores,atol=4e-5,rtol=5e-6),
                'batched scoring disagrees with factorization')
    return decoded

def generate_case(r,lib,models,a):
    t=cpu()
    wall=time.monotonic()
    words=restore(r)
    spec=Relation(words,arm(r))
    net=Alphabet(spec,lib)
    w=r['width']
    menus,e=prepare(net,w,a.keep,a.count)
    pool={}
    attempts={}
    logs={}
    costs={}
    price,base=static(spec,lib)
    cat,_=generate(Task(spec,lib),w,'catalogue',None,None)
    def add(tag,b,meta):
        g=b.graph(w,'bk')
        h=sha(g.binary())
        pool[h]=g
        attempts[tag]=dict(**meta,graph=h,whole=g.score(),
              seal=sha(raw([b.cols,b.initial,b.terminal,b.gate,b.enable])))
    add('static',base,dict(price=price))
    add('catalogue',cat[0][1],dict(path=cat[0][0]))
    generated={}
    def make(tag,d,tab):
        key=tuple(d),tuple(tab)
        if key not in generated:generated[key]=net.lower(d,tab)
        add(tag,generated[key],dict(design=d,table=tab))
    costs['features']=cpu()-t
    if menus:
        for tag,model in models.items():
            tx=cpu()
            pred=predict(model,menus,e,a.sweeps,a.restarts,a.verify)
            logs[tag]=pred
            order=sorted(range(len(menus)),key=lambda i:pred[i]['prediction'])
            canon=min(range(len(menus)),key=lambda i:pred[i]['canonical'])
            for h,index in enumerate(order[:a.budget]):
                q=pred[index]
                make(f'{tag}/{h}',q['design'],q['table'])
            costs[tag]=cpu()-tx
            # Hold support fixed and erase the learned assignments.
            if tag==a.main:
                make('erase',pred[order[0]]['design'],menus[order[0]][1])
                make('selection',pred[canon]['design'],menus[canon][1])
        tx=cpu()
        rng=random.Random('codebook-control.v1/'+r['digest'])
        order=sorted(range(len(menus)),key=lambda i:menus[i][-1])
        for j in range(min(a.budget,len(menus))):
            d,tab,legal,*_=menus[j]
            make('cost/'+str(j),d,tab)
            make('proxy/'+str(j),*menus[order[j]][:2])
            for method in ('few','reverse','sample'):
                make(method+'/'+str(j),d,rank(tab,legal,method,rng))
        costs['controls']=cpu()-tx
    meta=dict(logs=logs,actions=attempts,style=spec.style,available=len(menus),
              menus=[(q[0],q[1],q[-1]) for q in menus])
    seal=sha(raw(meta))
    t1=cpu()
    u,y=reference(words,w)
    for h,g in pool.items():require(sha(g.binary())==h and u.load(g)==y,'formal mismatch')
    proof=cpu()-t1
    metrics={} if a.skip else outcome(pool)
    return dict(parent=r['digest'],meta=meta,seal=seal,metrics=metrics,proof=proof,
              cpu=cpu()-t,wall=time.monotonic()-wall,times=costs,nodes=len(u.nodes))


def score(v,z,label):
    m=v['meta']
    require(v['seal']==sha(raw(m)),'decision seal')
    picks=m['actions']
    z.update(n=1,graphs=len(v['metrics']),proof=v['proof'],cpu=v['cpu'],
          failed=sum('area' not in t for t in v['metrics'].values()),
          late=sum(t.get('slack',0)<0 for t in v['metrics'].values()))
    if not m['available']:return
    first=picks[label+'/0']
    keys={(tuple(d),tuple(w)) for d,w,_ in m['menus']}
    z.update(eligible=1,new=(tuple(first['design']),tuple(first['table'])) not in keys,
          distinct=first['graph']!=picks['erase']['graph'])
    fee={k:v['metrics'][p['graph']]['area'] for k,p in picks.items()
             if v['metrics'].get(p['graph'],{}).get('slack',-1)>=0}
    if not ('static' in fee and 'catalogue' in fee):return
    z['basis']+=1
    base=min(fee['static'],fee['catalogue'])
    for tag in ('cost/0','proxy/0','erase','selection',label+'/0'):
        if tag not in fee:continue
        gain=100*(1-fee[tag]/base)
        z[tag+'.win']+=int(gain>0)
        z[tag+'.sum']+=gain
    if label+'/0' in fee and 'erase' in fee:
        z.update(improve=fee[label+'/0']<fee['erase'],worse=fee[label+'/0']>fee['erase'])


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lib=library()
    book=parents(a.book)
    models={w.parent.name:load(w)[0] for w in a.weights}
    require(len(models)==len(a.weights) and a.main in models and 0<a.budget<=a.count,'trial budget')
    cfg=dict(engine=code(),technology=stamp(),file=sha(raw(book)),keep=a.keep,count=a.count,
             models={w.parent.name:sha(w.read_bytes()) for w in a.weights},main=a.main,
             budget=a.budget,sweeps=a.sweeps,restarts=a.restarts,skip=a.skip)
    d=db_open(a.out,cfg)
    z=Counter()
    for i in range(a.start,a.end,a.stride):
        r=book['parts']['train'][i]
        key=r['digest'],'train',i
        v=fetch(d,key)
        if v is None:
            v=generate_case(r,lib,models,a)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
        require(v['parent']==key[0],'identity')
        score(v,z,a.main)
        if z['n']<=3 or z['n']%8==0:print(i,{k:round(v,4) for k,v in z.items()},flush=True)
    print(dict(z),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--weights',nargs='+',type=Path,required=True)
    p.add_argument('--main',required=True)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--skip',action='store_true')
    for k,v in dict(keep=4,count=12,budget=1,sweeps=4,restarts=2,
                    start=3072,end=3200,stride=1).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
