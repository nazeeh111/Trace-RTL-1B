"""Submit at most three final programs before seeing any implementation.

Look-ahead comparison. All methods can score the entire sampled tree, both
intermediate and final programs. The strict variant may use a continuation
only if each edit independently improves the current estimate.
"""
from closed_potential import (Cases,Path,check,sha,raw,cpu,resource,torch,np,tree,code as training,
                              restore,SEEDS,MODES,argparse,json,freeze)
from closed_writer import distinct,nominate,solution
from closed_potential import bytes_model
from closed_tree import edges,dump


def code():
    return sha(Path(__file__).read_bytes()+(training()+nominate.code()).encode())


def before(row,estimate):
    costs=np.asarray(estimate[:len(row['cells'])],float)
    check(np.isfinite(costs).all(),'nonfinite')
    seq=list(range(1,len(costs)))
    origins=[v['parent'] for v in row['cells']]
    def key(j):return float(costs[j]),j
    allowed={0}
    for k in seq:
        p=origins[k]
        if p in allowed and costs[k]<costs[p]:allowed.add(k)
    full=sorted(seq,key=key)
    front=sorted(allowed-{0},key=key)
    return dict(tickets=distinct(row,full),greedy=distinct(row,front),
                rises=[j for j in seq if costs[j]>costs[origins[j]]])


def public(rows,prices):
    return [before(r,c) for r,c in zip(rows,prices,strict=True)]


def classic(data,forest=None):
    rows=data.rows
    for j,title in enumerate(('flow','flow0','flow4','size','depth')):
        yield title,public(rows,data.static[:,:,j].numpy())
    widths=[len(r['cells']) for r in rows]
    boundaries=np.cumsum(widths)[:-1]
    costs=[[z['flow'][0] for z in r['cells']] for r in rows]
    yield 'cut',public(rows,costs)
    pool=[(len(r['x']),solution(z['gate'])) for r in rows for z in r['cells']]
    for k in ('gates','aig','phase','weighted','geometry','network'):
        if k=='network' and forest is None:continue
        est=nominate.score(pool,k,forest,4)
        yield 'prior_'+k,public(rows,np.split(est,boundaries))
    for seed in SEEDS:
        est=np.random.default_rng(seed).random(len(pool))
        yield 'random-'+str(seed),public(rows,np.split(est,boundaries))


def fitted(root,mode,seed,epochs,initial=False):
    path=root/(mode+'-'+str(seed))
    state=path/('initial.safetensors' if initial else 'net.int8.safetensors')
    model,metadata=restore(state)
    digest=sha(state.read_bytes())
    expected=json.loads((path/'training.json').read_bytes())
    cfg=metadata['config']
    check(metadata['epoch']==(0 if initial else epochs) and epochs==cfg['epochs'] and
          cfg==expected['config'] and
          expected['files'][state.name]==digest and cfg['mode']==mode and cfg['seed']==seed
          and cfg['examples']==tree.N['fit'] and metadata['format']==
          ('fp32' if initial else 'int8'),'training lock')
    if initial:model=bytes_model(model).eval()
    return model,digest,cfg


def evaluate(data,folder,mode,seed,epochs):
    from closed_potential import predict
    t=cpu()
    net,h,cfg=fitted(folder,'decoded' if mode=='initial' else mode,seed,epochs,mode=='initial')
    t0=cpu()
    costs=predict(net,data,cfg['batch']).numpy()
    t1=cpu()
    orders=public(data.rows,costs)
    timing=dict(init=t0-t,estimate=t1-t0,order=cpu()-t1)
    return orders,h,timing,costs,cfg


def run(a):
    freeze()
    torch.set_num_interop_threads(1)
    t=cpu()
    data=Cases(a.input,a.features,'dev')
    print('dev',data.source,data.plan,len(data.rows),round(cpu()-t,5),flush=True)
    stamps={}
    methods={}
    if a.static:
        forest=None
        if a.forest:
            files=sorted(a.forest.glob('joint-*.int8.safetensors'))
            check(len(files)==3,'reference weights')
            forest=nominate.definition(files)
            stamps['prior_network']=[sha(k.read_bytes()) for k in files]
        t0=cpu()
        methods.update(classic(data,forest))
        print('classical',round(cpu()-t0,4),flush=True)
    fits=set()
    for mode in tuple(a.modes)+(('initial',) if a.initial else ()):
        repeats=[]
        for seed in a.seeds:
            name=mode+'-'+str(seed)
            check(name not in methods,'duplicated policy')
            methods[name],stamps[name],timing,prices,cfg=evaluate(data,a.weights,mode,seed,a.epochs)
            check(cfg['plan']!=data.plan and cfg['source']!=data.source,'training overlap')
            fits.add((cfg['source'],cfg['plan']))
            repeats.append(prices)
            print('proposals',name,stamps[name],timing,flush=True)
        if len(a.seeds)>1:
            avg=np.mean(np.stack(repeats),axis=0)
            methods[mode+'_mean']=public(data.rows,avg)
    check(len(fits)<=1 and methods,'incompatible fits')
    h=dump(a.out,dict(engine=code(),plan=data.plan,features=data.source,
                      training=sorted(fits),models=stamps,policies=methods))
    print('sealed',len(methods),h,round(cpu()-t,5),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('input','features','weights','out'):ap.add_argument(k,type=Path)
    ap.add_argument('--forest',type=Path)
    ap.add_argument('--static',action='store_true')
    ap.add_argument('--initial',action='store_true')
    ap.add_argument('--epochs',type=int,default=12)
    ap.add_argument('--modes',nargs='*',choices=MODES,default=MODES)
    ap.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    run(ap.parse_args())
