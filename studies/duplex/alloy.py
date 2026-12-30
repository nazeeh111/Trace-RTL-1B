"""Transfer a shared program to real instruction addresses and a whole word.

These are synthetic development diagnostics. No observations from the
processor experiment feed into generation, ordering, timing or training.
"""
from weaver import (Path,np,sha,raw,json,require,unpack,pack,assignments,Program,truth,Spectrum,
      Instantiated,validate,torch,cpu,resource,Counter,argparse,challenge,code as generate,
      time,END,decode,outcome_set,stream,condition,FEES,io,zlib,sqlite3,Corpus,Domain,nearest,
      make,factors,fee,key_for,db_open,fetch,novelty,defaultdict,gzip,Rule,suite)
from measurement3 import assemble,outcome,stamp,code as implement
from workloads import identity
from descend import bits


def code():return sha(Path(__file__).read_bytes()+(generate()+implement()).encode())


def rule(y,n):
    if not n:r=Rule(0,y,0,0,0)
    elif y==105:r=Rule(0,150,{113:232,178:212}[n],0,0)
    else:
        t={144:246,178:212}[n]
        r=Rule(0,0,t,1,t^(255 if n==144 else 0))
    require(challenge(r)==(y,n),'noncanonical rule')
    return r


def word(rules,mask,seed):
    tasks=[rule(y,n) for i,(y,n) in enumerate(rules.modes) if mask>>i&1]
    k=(len(tasks)-1).bit_length()
    rng=np.random.default_rng((seed<<20)+mask)
    v=tasks+[tasks[j] for j in rng.integers(len(tasks),size=(1<<k)-len(tasks))]
    rng.shuffle(v)
    require(rules.target(v)==mask,'changed functions')
    return tuple(v)


def ordered(bank,mask,k):
    t=time.process_time()
    ids=np.flatnonzero(bank.feasible&mask==mask)
    order=ids[np.argsort(bank.costs[ids],kind='stable')]
    chosen=[]
    for i in order[:k]:
        x=bank.table[i]
        chosen.append((int(bank.costs[i]),pack(decode(bytes(x[x!=END])))))
    require(chosen,'no feasible retrieval')
    return chosen,time.process_time()-t


def climb(rules,mask,base,k,token=31):
    # Repeated best improvement, with restarts at the next cheapest
    # known feasible program. Use the same charge as retrieval.
    elapsed=time.process_time()
    pool=list(base)
    tried=set()
    receipts=[]
    winner=base[0]
    for step in range(k):
        p=next((q for q in pool if q[1] not in tried),None)
        if p is None:break
        tried.add(p[1])
        batch=rules.expand(p[1],token,16384)
        live=np.flatnonzero(batch.masks[:,0]&mask==mask)
        cost=fee(batch.meta)
        order=live[np.argsort(cost[live],kind='stable')[:12]]
        opts=[(int(cost[i]),key_for(batch.acts[i])) for i in order]
        if opts and opts[0][0]<winner[0]:winner=opts[0]
        pool=sorted(dict.fromkeys(pool+opts),key=lambda q:q[0])
        receipts.append(dict(step=step,candidates=len(batch),valid=len(live),best=winner[0],
                        key=winner[1].hex(),cpu=time.process_time()-elapsed))
    return winner,receipts,time.process_time()-elapsed


def read_trials(files,config):
    variants=[]
    for path in files:
        v=json.loads(gzip.decompress(path.read_bytes()))
        cfg=v['settings']
        require(cfg['version']==generate() and cfg['corpus']==config,'different generator')
        trials=v['trials']
        variants.append(dict(settings=cfg,trials=trials,per_goal=v['stats']['generate_s']/len(trials)))
    sequence=[r['target'] for r in variants[0]['trials']]
    require(len(set(sequence))==len(sequence) and all([r['target'] for r in t['trials']]==sequence
         for t in variants),'comparison set')
    return variants,sequence


def one(a,j,records,bank,rules):
    t=time.process_time()
    diagnostics={}
    mask=records[0]['target']
    v=word(rules,mask,a.seed)
    pool,retrieve_s=ordered(bank,mask,max(1,a.search))
    best,detail,search_s=climb(rules,mask,pool,a.search)
    rows=dict(catalog=pool[0],climb=best)
    for i,r in enumerate(records):
        require(r['target']==mask and r['floor']==pool[0][0],'reference')
        candidates=r['candidates']
        if candidates:
            k,c,_,p,_=min(candidates,key=lambda z:(z[1],z[0]))
            key=bytes.fromhex(p)
            rows['trial'+str(i)]=(c,key)
            diagnostics[i]=dict(slot=k,valid=len(candidates))
    packer={}
    graphs={}
    results={}
    for name,(charge,key) in rows.items():
        if key not in packer:
            b=rules.evaluate([key])
            require(b.masks[0,0]&mask==mask and int(fee(b.meta)[0])==charge,'bad price')
            g,info=assemble(v,a.width,key,a.decoder,a.seed)
            h=sha(g.binary())
            graphs[h]=g
            info.update(key=key.hex(),price=charge,graph=h,novelty=novelty(key,bank))
            packer[key]=info
        results[name]=packer[key]
    before=time.process_time()
    nodes=validate(v,a.width,graphs)
    proof=time.process_time()-before
    t0=cpu()
    impl=outcome(graphs)
    elapsed=cpu()-t0
    return dict(id=j,task=mask,family=identity(v),results=results,metrics=impl,
           retrieve=retrieve_s,search=search_s,history=detail,verification=proof,mapping=elapsed,
           nodes=nodes,select=diagnostics,cpu=time.process_time()-t+elapsed)


def update(s,r):
    results=r['results']
    m=r['metrics']
    s['cost'].update(tasks=1,errors=sum('error' in x for x in m.values()),graphs=len(m),
         retrieve=r['retrieve'],search=r['search'],proof=r['verification'],map=r['mapping'],
         edits=sum(item['candidates'] for item in r['history']))
    def measure(x):
        valid=m[x['graph']]
        if valid.get('slack',-1)>=0:return valid['area']
    for name,y in results.items():
        q=s[name]
        base=results['catalog']
        voted=measure(y)
        ref=measure(base)
        q.update(attempted=1,lower=y['price']//1024<base['price']//1024,
                 cheap=y['price']<base['price'],seen=y['novelty']==0,new=y['novelty']==2)
        if voted and ref:
            fraction=100*(1.-voted/ref)
            q.update(both=1,win=fraction>0,loss=fraction<0,total=fraction,positive=max(fraction,0))
            if y['price']<base['price']:
                q.update(picked=1,smaller=fraction>0,larger=fraction<0,picked_gain=fraction)


def show(s):
    cost=s['cost']
    print('observed',dict(cost),flush=True)
    for tag,x in sorted(s.items()):
        if tag=='cost':continue
        print(tag,*[x[k] for k in ('attempted','cheap','lower','new','both','win','loss','smaller','larger')],
              round(x['total']/max(x['both'],1),4),round(x['positive']/cost['tasks'],4),flush=True)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    key=sha(a.corpus.read_bytes())
    bank,_,meta=suite(a.corpus)
    variants,tasks=read_trials(a.files,key)
    rules=Spectrum.make(map(tuple,meta['modes']))
    args=dict(code=code(),study=[v['settings'] for v in variants],ordinal=tasks,tools=stamp(),
              search=a.search,width=a.width,seed=a.seed,decoder=a.decoder,
              trials=sha(raw([v['trials'] for v in variants])))
    d=db_open(a.out,args)
    print('configuration',sha(raw(args)),len(tasks),[round(r['per_goal'],6) for r in variants],flush=True)
    s=defaultdict(Counter)
    for j,mask in enumerate(tasks):
        if j<a.start or (a.end and j>=a.end):continue
        token=sha(raw(mask)),'internal',j
        r=fetch(d,token)
        if not r:
            r=one(a,j,[v['trials'][j] for v in variants],bank,rules)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*token,zlib.compress(raw(r))))
        require(r['task']==mask and r['id']==j,'wrong task')
        update(s,r)
        if j==a.start or j%8==7:show(s)
    show(s)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('corpus',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('files',nargs='+',type=Path)
    for k,v in dict(width=16,seed=9847,search=8,start=0,end=0).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--decoder',default='nearest')
    run(p.parse_args())

