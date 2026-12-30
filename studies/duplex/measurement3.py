"""Fixed finalist transfer from the three-observation study to ABC/STA.

Replay the same selected positions for the single-multiplexer grammar
and the much larger catalog. Recheck the original instruction tables.
A measurement of the new AIG cannot authorize deployment.
"""
from carve import (Path,np,sha,raw,json,require,read,restore,unpack,pack,assignments,
        training,Program,truth,Spectrum,Instantiated,validate,torch,cpu,resource,Counter,
        argparse,challenge,CELLS,PIN_LIMIT,code as engine,time,fee,key_for,db_open,fetch,zlib,make,
        factors,defaultdict,dataclass,math,verify,normalize,dataset,lru_cache,novelty,sqlite3,
        Library,Space,truth_set,masks,unpack_masks,header,OPS,ARITY,FEE,Macro,parse,which,select,choose)
from play import find,outcome,stamp,code as decoder,Domain
from repair import Corpus,retrieve,open_net


def code():return sha(Path(__file__).read_bytes()+(engine()+decoder()).encode())


def mux_only(lib):
    keep=[j for j,k in enumerate(lib.rows) if k.price==7 and k.pins==0 and '?' in k.form]
    require(len(keep)==24,'mux variants')
    return Library(tuple(lib.rows[j] for j in keep),lib.table[keep],lib.language[keep])


def controls(prev,orig,cfg,teacher,simple,rules):
    """Same probes, three input wires, same upper bound on selected
    solutions. Replay the teacher's random draws before moving on.
    """
    rng=np.random.default_rng(cfg['seed']+int(prev['parent'][:8],16))
    slots=which(rng,len(prev['steps']),cfg['take'])
    require(orig['slots']==slots and prev['draw_hash']==orig['draw'],'proposal order')
    records=[]
    lookups=cpu0=0
    for j,old in zip(slots,orig['examples'],strict=True):
        h=cpu()
        key=bytes.fromhex(prev['steps'][j]['program'])
        require(old['source']==key.hex(),'intermediate')
        op=[rules.modes[i] for i in range(len(rules.modes)) if prev['mask']>>i&1]
        q=Space.create(key,op,cfg['ceiling'])
        s=select(q,rng,cfg['tries'])
        require(len(s)==old['selected'] and len(q)==old['valid'],'selection')
        g=np.random.default_rng(0)
        g.bit_generator.state=rng.bit_generator.state
        ok,stats=s.solve(simple,cfg['ceiling'])
        lookups+=stats[0]
        labels=choose(key,s,simple,ok,cfg['keep'],g)
        if labels:
            candidates=[s.lower(i,simple.rows[k].form) for i,k,*_ in labels[:cfg['examples']]]
            b=rules.evaluate(candidates)
            require((b.masks[:,0]&prev['mask']==prev['mask']).all(),'mux invalid')
            records.extend((int(v),k) for v,k in zip(fee(b.meta),candidates,strict=True))
        cpu0+=cpu()-h
        if old['solves']>cfg['keep']:
            rng.permutation(old['solves']-cfg['keep']//2)
        if old['best'] is not None:
            ix,key,cost=old['best']
            i,p,_,_,addr=old['labels'][ix]
            require(s.positions[i].tobytes().hex()==addr and
                    s.lower(i,teacher.rows[p].form).hex()==key,'replay failure')
    win=min(records,key=lambda t:t[0]) if records else None
    return win,dict(lookups=lookups,valid=len(records),cpu=cpu0)


def sources(b,c,meta,rules,bank,lib,plain,figures):
    initial=[]
    for src,r,cfg in meta:
        require(r['parent']==b['digest']==src['parent'],'missed parent')
        use,info=controls(src,r,cfg,lib,plain,rules)
        tag='model' if cfg['parent']['settings']['mode']=='normal' else 'retrieved'
        figures[tag]=info
        for name,record in [('mux',use),('three',r['winner'])]:
            if record is None:continue
            cost,k=record
            if name=='three':k=bytes.fromhex(r['examples'][k]['best'][1])
            require(int(fee(rules.evaluate([k]).meta)[0])==cost,'wrong winner')
            initial.append((tag+'_'+name,k))
        if src['result'] is not None:initial.append((tag+'_one',bytes.fromhex(src['result'])))
    term=rules.target(c)
    core=retrieve(bank,term,4,np.random.default_rng(0))[0]
    require(int(fee(rules.evaluate([core]).meta)[0])==bank.floor(term),'catalog floor')
    initial.append(('bank',core))
    return initial


def assemble(v,w,key,policy,seed):
    h=cpu()
    p=unpack(key)
    ctrl=Domain.make(v,key)
    state,settings,log,tried,charges=find(ctrl,policy,{},np.random.default_rng(seed))
    Instantiated.checked(v,p,settings)
    n=len(factors(p))
    g=make(key,v,settings,w,n or None,1,'2')
    return g,dict(settings=settings,chain=n,calls=charges,tries=tried,cpu=cpu()-h,raw=g.score())


def case(src,meta,rules,bank,lib,plain,a):
    h=cpu()
    b,v,keys=src
    info={}
    offers=sources(b,v,meta,rules,bank,lib,plain,info)
    offers.append(('origin',keys[0]))
    packer={}
    graphs={}
    results={}
    for name,k in offers:
        if k not in packer:
            g,design=assemble(v,b['width'],k,a.decoder,a.seed)
            digest=sha(g.binary())
            graphs[digest]=g
            design.update(price=int(fee(rules.evaluate([k]).meta)[0]),key=k.hex(),graph=digest,
                          novelty=novelty(k,bank))
            packer[k]=design
        results[name]=packer[k]
    t=cpu()
    proof=validate(v,b['width'],graphs)
    z=cpu()
    cost=outcome(graphs)
    return dict(digest=b['digest'],width=b['width'],family=b['family'],results=results,
          metrics=cost,inputs=info,proof=proof,mapping=cpu()-z,verification=z-t,cpu=cpu()-h)

def count(row,brown,d):
    m=row['metrics']
    r=row['results']
    brown.update(n=1,graphs=len(m),errors=sum('error' in t for t in m.values()),map=row['mapping'],
                 verify=row['verification'],total=row['cpu'])
    for name,k in r.items():
        q=d[name]
        e=m[k['graph']]
        b=m[r['bank']['graph']]
        good=lambda x:'area'in x and x.get('slack',-1)>=0
        q.update(count=1,eligible=int(good(e)),new=int(k['novelty']==2))
        if good(b):
            diff=100*(1-e['area']/b['area']) if good(e) else 0
            q.update(covered=1,pairs=int(good(e)),win=int(diff>0),loss=int(diff<0),
                     gain=max(diff,0.),net=diff)


def show(total,d):
    print('status',dict(total),resource.getrusage(0).ru_maxrss,flush=True)
    for name,c in sorted(d.items()):
        print(name,c['count'],c['eligible'],c['new'],c['pairs'],c['win'],c['loss'],
              round(c['net']/max(1,c['pairs']),4),round(c['gain']/total['n'],4),flush=True)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data=training(a.src,a.book,a.n)
    lib=Library.read(a.lib)
    simple=mux_only(lib)
    _,record=open_net(a.net)
    meta=record['info']['recipe']
    rules=Spectrum.make(map(tuple,meta['modes']))
    bank=Corpus.make(a.corpus,'all',rules,meta)
    configs=[]
    series=[]
    for f,r in [(a.model,a.model3),(a.catalog,a.catalog3)]:
        x=header(r)
        require(x['parent']==header(f) and x['engine']==engine() and x['library']==sha(a.lib.read_bytes())
                and tuple(map(tuple,x['parent']['modes']))==rules.modes,'experiment configuration')
        configs.append(x)
        series.append((dataset(f,a.n),dataset(r,a.n)))
    require([c['parent']['settings']['mode'] for c in configs]==['normal','catalog'],'control')
    cfg=dict(teachers=configs,version=code(),tools=stamp(),decoder=a.decoder,seed=a.seed)
    db=db_open(a.out,cfg)
    print('configuration',sha(raw(cfg)),len(simple.rows),flush=True)
    summary=Counter()
    details=defaultdict(Counter)
    for j,src in enumerate(data):
        key=src[0]['digest'],'train',j
        result=fetch(db,key)
        if result is None:
            inputs=[(f[j],r[j],c) for (f,r),c in zip(series,configs,strict=True)]
            result=case(src,inputs,rules,bank,lib,simple,a)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(result))))
        require(result['digest']==key[0],'resume')
        count(result,summary,details)
        if j==0 or j%8==7:show(summary,details)
    print('complete',flush=True)
    show(summary,details)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','lib','net','corpus','model','model3','catalog','catalog3','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--n',type=int,default=96)
    p.add_argument('--seed',type=int,default=682)
    p.add_argument('--decoder',choices=['beam4','nearest','myopic'],default='beam4')
    run(p.parse_args())
