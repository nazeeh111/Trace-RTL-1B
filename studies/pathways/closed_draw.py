"""Freeze generated complete control tables before opening any development cost.

For every feasible one-gate edit, each constructor supplies one legal
assignment. Estimate final area with the same independent frozen ranker.
Also retain energy-only proposals and a classical cell-cover order.
"""
import closed_constructor as writer
import closed_petition as petition
import closed_rebind as rb
import closed_quotient as feature
from closed_tree import (Path,check,cpu,raw,sha,resource,freeze,plan,N,dump,load,
                         Counter,json,argparse,enc)
from closed_energy import (torch,SEEDS,MODES)
from closed_terminal import fitted as fitted_ranker

BLOCK=8
ORDERS=('own','flow','frozen')


def code():
    return sha(Path(__file__).read_bytes()+(writer.code()+petition.code()).encode())


def armset(a):
    methods={k:k for k in writer.CONTROLS}
    weights={}
    for seed in a.seeds:
        for k in a.modes:
            label=k+'-'+str(seed)
            net,stamp=writer.fitted(a.weights,k,seed,a.epochs,a.fit)
            methods[label]=net
            weights[label]=stamp
        label='init-'+str(seed)
        net,stamp=writer.fitted(a.weights,'energy',seed,a.epochs,a.fit,untrained=True)
        methods[label]=net
        weights[label]=stamp
    check(len({s['config']['source']['petitions'] for s in weights.values()})==1,'mixed corpora')
    model,path,cfg=fitted_ranker(a.ranker,'decoded',10861,a.rank_epochs)
    config=dict(constructors=list(methods),weights=weights,limit=a.search,
                ranker=dict(sha=path,training=cfg),orders=ORDERS)
    return methods,model,config


@torch.inference_mode()
def ranker(net,graphs):
    prices={}
    keys=sorted(graphs)
    for start in range(0,len(keys),192):
        batch=keys[start:start+192]
        mat=[feature.describe(graphs[k]) for k in batch]
        m=max(len(z[0]) for z in mat)
        n=len(batch)
        nodes=torch.zeros((n,m,feature.D))
        edge=torch.zeros((n,m,m))
        bill=torch.zeros((n,5))
        for j,(x,e,v) in enumerate(mat):
            nodes[j,:len(x)]=torch.from_numpy(x).float()
            edge[j,:len(x),:len(x)]=torch.from_numpy(e).float()
            bill[j]=torch.from_numpy(v).float()
        prediction=net(nodes,edge,bill)
        check(torch.isfinite(prediction).all(),'frozen estimator')
        for j,k in enumerate(batch):
            prices[k]=(int(bill[j,0]),round(float(prediction[j])*writer.SCALE))
    return prices


def one(row,prior,methods,net,stats,search):
    check(row['key']==prior['key'] and prior['population']==len(prior['cells']),'old proposal pool')
    before={q['full'] for q in prior['cells']}
    p,w=rb.problem(row)
    ordered,answers=writer.decode(p,w,methods,stats,search)
    base=row['cells'][0]
    complete={}
    graphs={}
    history={}
    tokens=[]
    observations=[]
    unique={}
    for e in ordered:
        tokens.append((e.token(),e.stale,e.variants()))
    stamp=cpu()
    for name,solutions in answers.items():
        seen=[]
        reachable=set()
        for i,(e,(bias,r)) in enumerate(zip(ordered,solutions,strict=True)):
            k=i,r.words
            if k not in unique:
                task=e.repair(p,r.words)
                g,tag,m=enc.close_graph(task,e.program,rb.reference(p))
                key=sha(g.binary()) if g is not None else None
                if g is not None:graphs[key]=g
                if tag not in complete:
                    complete[tag]=len(observations)
                    observations.append(dict(full=tag,graph=key,novel=tag not in before))
                check(key==observations[complete[tag]]['graph'],'surrogate alias changed')
                unique[k]=complete[tag]
                stats['assignments']+=m
                stats['transactions']+=1
            j=unique[k]
            reachable.add(j)
            seen.append([j,r.words,bias+r.value,r.lower+bias,int(r.exact),r.states])
        stats[name+'_unique']+=len(reachable)
        stats[name+'_new']+=sum(observations[j]['novel'] for j in reachable)
        history[name]=seen
    stats['validating']+=cpu()-stamp
    stats['programs']+=len(observations)
    stamp=cpu()
    prices=ranker(net,graphs)
    for rec in observations:
        rec['flow'],rec['frozen']=prices[rec['graph']] if rec['graph'] is not None else (0,0)
    stats['ranking']+=cpu()-stamp
    orders={}
    for name,entries in history.items():
        for order in ORDERS:
            def key(k):
                j=entries[k][0]
                estimate=entries[k][2] if order=='own' else observations[j][order]
                return estimate,k
            submitted=[]
            paid={base['full']}
            for k in sorted(range(len(entries)),key=key):
                j,word,score,lower,exact,states=entries[k]
                if name!='nearest' and not exact:continue
                tag=observations[j]['full']
                if tag in paid:continue
                paid.add(tag)
                submitted.append(k)
                if len(submitted)==3:break
            orders[name+'@'+order]=submitted
    return dict(key=row['key'],origin=row['origin'],base=base['full'],tokens=tokens,
                observations=observations,generated=history,orders=orders)


def location(folder,index):return folder/f'constructed-{index:04d}.json.gz'


def read(folder,total):
    meta=json.loads((folder/'manifest.json').read_bytes())
    check(meta['engine']==code() and meta['count']==total and total==BLOCK*len(meta['blocks']),
          'construction manifest')
    config=sha(raw(meta['config']))
    for j,expected in enumerate(meta['blocks']):
        r,h=load(location(folder,BLOCK*j))
        check(h==expected and r['index']==BLOCK*j and r['engine']==code() and
              r['plan']==meta['plan'] and r['config']==config and len(r['rows'])==BLOCK,
              'generation trace')
        yield r,h


def run(a):
    freeze()
    torch.set_num_interop_threads(1)
    t=cpu()
    roots,h=plan(a.input,'dev')
    methods,model,config=armset(a)
    config_id=sha(raw(config))
    a.out.mkdir(parents=True,exist_ok=True)
    total=a.limit or N['dev']
    check(total%BLOCK==0 and 0<total<=N['dev'],'trial length')
    stamps=[]
    all_stats=Counter()
    population=petition.read(a.petitions,'dev',h,a.limit or None)
    for j,(previous,_,digest) in enumerate(population):
        off=j*BLOCK
        path=location(a.out,off)
        header=dict(engine=code(),index=off,plan=h,config=config_id,population=digest)
        if path.exists() and not a.regenerate:
            body,key=load(path)
            check(all(body[k]==v for k,v in header.items()),'changed setup')
        else:
            stats=Counter()
            rows=[one(roots[off+i],r,methods,model,stats,a.search)
                  for i,r in enumerate(previous['rows'])]
            body=dict(**header,rows=rows)
            key=dump(path,body)
            all_stats.update(stats)
            print('constructed',off+BLOCK,*(all_stats[k] for k in
                  ('edits','nondeterministic','variants','columns','programs','transactions')),
                  round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)
        stamps.append(key)
    summary=dict(engine=code(),plan=h,count=total,config=config,blocks=stamps)
    data=raw(summary)+b'\n'
    path=a.out/'manifest.json'
    if path.exists():check(path.read_bytes()==data,'changed generation')
    else:path.write_bytes(data)
    print('counters',dict(all_stats),flush=True)
    print('sealed',total,sha(data),round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('input','petitions','weights','ranker','out'):ap.add_argument(k,type=Path)
    ap.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    ap.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    for k,v in dict(epochs=12,rank_epochs=12,fit=N['fit'],limit=0,search=writer.DEFAULT_LIMIT).items():
        ap.add_argument('--'+k.replace('_','-'),type=type(v),default=v)
    ap.add_argument('--regenerate',action='store_true')
    run(ap.parse_args())
