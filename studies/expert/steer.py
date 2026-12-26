"""Study first verified program discovery under fixed transition budgets.

Cost includes root inference, lookup and replay. Counters record the
first solution at each budget in the same traversal, never lookahead.
This experiment assesses discovery. It does not measure area reduction.
"""
from rollout import (write,check,load,code as policy_code,Path,np,torch,sha,oracle,
                     address,time,resource,Counter,defaultdict)
from portfolio import code as search_code,sample
from corpus import read,identity
from switch_data import batches
from lifetime import actions
import argparse
import json


def code():return sha(Path(__file__).read_bytes()+(policy_code()+search_code()).encode())


def choose(batch,model,rng):
    n=len(batch[0].inputs)
    shape=(len(batch),5*n*(n-1)//2)
    if model is None:return None
    if isinstance(model,str) and model=='random':return rng.random(shape).argsort(axis=1)
    if isinstance(model,str) and model=='analytic':
        # Lexicographic price heuristic for an unsigned AIG representation.
        return np.argsort(np.argsort([int(k==4)*4+int(bool(k&1))+int(bool(k&2))
               for i,j,k in actions(n)],kind='stable'),kind='stable')[None].repeat(len(batch),axis=0)
    inputs=[(p.inputs,p) for p in batch]
    if hasattr(model,'predict'):probs=model.predict(inputs)
    else:probs=oracle(inputs,model,rng,.55)[0]
    z=probs[:,address(n)]
    check(z.shape==shape and np.isfinite(z).all(),'policy output')
    return np.argsort(np.argsort(-z,kind='stable'),kind='stable')


@torch.inference_mode()
def experiment(req,model,bounds,horizon,seed):
    rng=np.random.default_rng(seed)
    buckets=defaultdict(list)
    for tag,group,p in req:buckets[len(p.inputs)].append((tag,group,p))
    t=time.process_time()
    w=time.monotonic()
    deciding=0.
    solving=0.
    records={}
    for n,group in sorted(buckets.items()):
        for start in range(0,len(group),64):
            row=group[start:start+64]
            batch=[p for _,_,p in row]
            tick=time.process_time()
            ranks=choose(batch,model,rng)
            deciding+=time.process_time()-tick
            tick=time.process_time()
            observed=sample(batch,[horizon]*len(batch),ranks,cap=max(bounds),quota=1,extra=0)
            solving+=time.process_time()-tick
            for (tag,parent,p),(seq,info) in zip(row,observed,strict=True):
                check(len(seq)<=1 and (not seq or info['queries']==info['first']),'first')
                arr=[len(seq[0].gates),seq[0].gates,seq[0].roots] if seq else None
                records[tag]=[parent,n,info['queries'],info['cap'],arr]
    cpu=time.process_time()-t
    counts={}
    for b in bounds:
        totals=Counter()
        for parent,n,c,cap,arr in records.values():
            ok=int(arr is not None and c<=b)
            totals.update(verified=ok,transitions=min(b,c),unknown=int(c>b or cap),
                          exhausted=int(arr is None and c<=b and not cap))
            if ok:totals['d%d'%arr[0]]+=1
        check(totals['verified']+totals['unknown']+totals['exhausted']==len(records),'total')
        counts[b]=dict(totals)
    return dict(records=records,totals=counts,policy_cpu=deciding,search_cpu=solving,cpu=cpu,
                wall=time.monotonic()-w,peak_kib=resource.getrusage(0).ru_maxrss,gpu_seconds=0)


def policy(name,weight):
    if name in ('ordered','random','analytic'):
        check(not weight,'unexpected weights')
        return (None if name=='ordered' else name),{}
    return load(name,weight)


def run(a,factory=policy,stamp=code):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check(1<=a.count<=3072 and a.budgets==sorted(set(a.budgets)) and a.budgets[0]>0,'flags')
    req=[]
    for tag,group,kind,body in batches(a.source,1190,'dev',a.count):
        p,_=read(body)
        check(identity(p)==tag,'relation')
        req.append((tag,group,p))
    check(len(req)==a.count,'count')
    config=dict(count=a.count,budgets=a.budgets,horizon=a.horizon,seed=a.seed,code=stamp(),
             source=sha(''.join(z[0] for z in req).encode()))
    a.out.mkdir(parents=True,exist_ok=True)
    for item in a.policy:
        name,arch=item.split('=',1)
        typ,_,path=arch.partition('@')
        check(name.isalnum(),'run identifier')
        t=time.process_time()
        model,weights=factory(typ,Path(path) if path else None)
        setup=time.process_time()-t
        out=a.out/(name+'.json')
        conf=dict(config,weights=weights,policy=typ)
        if out.exists():
            result=json.loads(out.read_text())
            check(result['config']==conf and set(result['records'])=={z[0] for z in req},'changed configuration')
        else:
            result=experiment(req,model,a.budgets,a.horizon,a.seed)
            result.update(config=conf,setup_cpu=setup)
            write(out,result)
        print(name,round(result['policy_cpu'],4),round(result['search_cpu'],3),
              {k:v['verified'] for k,v in result['totals'].items()})
        del model


def flags():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','out'):p.add_argument(k,type=Path)
    p.add_argument('policy',nargs='+',metavar='NAME=POLICY[@WEIGHT]')
    p.add_argument('--count',type=int,default=3072)
    p.add_argument('--budgets',type=int,nargs='+',default=[64,256,1024,4096,16384,65536,262144])
    p.add_argument('--horizon',type=int,default=7)
    p.add_argument('--seed',type=int,default=1799)
    return p.parse_args()


if __name__=='__main__':run(flags())
