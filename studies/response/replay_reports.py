"""Counterfactual replay restricted to complete, measured candidate pools.

The policy sees the identical set of unmapped graphs in each comparison.
Only the scorekeeper has the true reports. This test measures decisions
given a finite panel and says nothing about unseen designs on its own.
"""
from process_model import (Path,HEAD,restore,assemble,np,math,require,cpu,raw,torch,json,Counter,
     monotonic,fold,argparse,sha,code as network,Example)
from adaptive import nominate,Forecast,code as acquisition
import gzip
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+(network()+acquisition()).encode())


def restrict(q,mask):
    t=torch.where(mask)[0]
    return Example([q.hashes[j] for j in t],q.instruments[t],q.costs[t],
                   tuple(c[t] for c in q.vectors),q.affinity[:,t][:,:,t],q.extra[t])


def fixed(q,head,name):
    j=HEAD.index(head)
    x,z,b=q.vectors
    if name=='teacher':
        center=b[:,j].numpy()
    else:
        g=z.numpy()
        size=np.maximum(1.,np.rint(np.exp(8.*g[:,0]))-np.rint(g[:,1]*128.)-1.)
        levels=np.rint(g[:,3]*32.)
        center=np.stack([.62*size,.15+.046*levels],1)
    shared=q.affinity.numpy().mean(0)*.52+.14
    k=shared+.34*np.eye(len(x))
    return Forecast(np.log(center.T.astype(np.float64)),
                    np.stack([k*.05**2,k*.135**2]))


def algorithm(q,models,name,head):
    if name in ('teacher','analytic'):return fixed(q,head,name)
    return Forecast.make(models[name],q,head)


def sequence(model,mode,truth):
    # The only access of the acquisition function to a true cost is
    # through 'prior', which contains exclusively earlier decisions.
    t=cpu()
    path=[]
    prior=[]
    for _ in range(3):
        j,posterior,m=nominate(model,prior,mode)
        pred=posterior.pair()[j].tolist()
        path.append(dict(slot=j,predicted=pred,stats=m))
        prior.append((j,truth[j].tolist()))
    return dict(path=path,time=cpu()-t)


def score(q,head,actors):
    y=q.costs[:,HEAD.index(head)].numpy().astype(np.float64)
    ok=y[:,1]<=2.
    oracle=float(y[ok,0].min()) if ok.any() else None
    out={}
    for name,model in actors.items():
        model.check()
        for method in (['adaptive','greedy','open','marginal','static','nocredit']
                       if name=='net' else ['adaptive','static']):
            out[name+'/'+method]=sequence(model,method,y)
    return dict(costs=y.tolist(),graphs=q.hashes,oracle=oracle,actions=out)


def summarize(rows,slot,base='net/open'):
    answer=defaultdict(Counter)
    for r in rows:
        oracle=r['oracle']
        if oracle is None:continue
        def observe(item):
            v=[r['costs'][x['slot']] for x in item['path'][:slot]]
            return min([a for a,t in v if t<=2.]+[math.inf])
        pivot=observe(r['actions'][base])
        for name,item in r['actions'].items():
            val=observe(item)
            change=int([x['slot'] for x in item['path'][:slot]]!=
                      [x['slot'] for x in r['actions'][base]['path'][:slot]])
            ok=math.isfinite(val)
            gap=100.*(val/oracle-1.) if ok else 0.
            answer[name].update(parents=1,win=val<pivot,lost=val>pivot,changed=change,
               best=val==oracle,none=not ok,regret_sum=gap,seconds=item['time'],
               first_probe=item['path'][0]['stats']['sacrifice']>1.e-5)
    return {k:dict(v,excess=v['regret_sum']/max(1,v['parents']-v['none'])) for k,v in answer.items()}


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=cpu()
    at=monotonic()
    models={}
    costs={}
    cfg,table=assemble(a.cache,a.data)
    for k,name in a.weights:
        f=Path(name)
        model,m=restore(f)
        require(k not in models and k not in ('teacher','analytic'),'name')
        # Development rows are from a common function partition. A new
        # test must use explicit disjointness checks in addition.
        require(m['revision']['source']['drivers']['teacher']==cfg['drivers']['teacher'],
                'different graph model')
        if a.same:require(m['revision']['source']==cfg,'different examples')
        models[k]=model
        costs[k]=sha(f.read_bytes())
    require('net' in models and a.same,'use this runner only for validation')
    print('loaded',cfg['signature'],len(table),len(models),round(cpu()-t,3),flush=True)
    rows=[]
    counts=Counter()
    out=dict(data=cfg,program=code(),weights=costs,rows=rows)
    for (p,origin),entry in sorted(table.items()):
        if fold(p)!='dev':continue
        for j,head in enumerate(HEAD):
            mask=entry.instruments[:,j]
            if int(mask.sum())<4:continue
            q=restrict(entry,mask)
            actors={name:algorithm(q,models,name,head) for name in [*models,'teacher','analytic']}
            v=score(q,head,actors)
            rows.append(dict(parent=p,source=origin,head=head,**v))
            counts[head]+=1
        if len(rows) and len(rows)%24==1:
            print(len(rows),dict(counts),round(cpu()-t,3),flush=True)
    totals={}
    for name in HEAD:
        group=[v for v in rows if v['head']==name]
        if not group:continue
        totals[name]={}
        for j in (1,2,3):
            total=summarize(group,j)
            totals[name][str(j)]=total
            for k,v in total.items():
                if j==2 or j==1 and k!='net/adaptive':continue
                print(name,j,k,*[v[w] for w in ('parents','changed','win','lost','none','best')],
                              round(v['excess'],3),flush=True)
    out.update(totals=totals,cpu=cpu()-t,wall=monotonic()-at)
    blob=gzip.compress(raw(out),compresslevel=6,mtime=0)
    a.out.write_bytes(blob)
    print('done',len(rows),sha(blob),round(cpu()-t,3),round(monotonic()-at,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--data',nargs='+',type=Path,required=True)
    p.add_argument('--weights',nargs=2,action='append',required=True)
    p.add_argument('--same',action='store_true')
    run(p.parse_args())
