"""Precommit every INT8 ablation, test all repairable queries on the double
holdout, and independently replay candidates. Interrupted runs resume at
method boundaries. No timing, area or processor claim follows from this test.
"""
from edge_train import (Path,require,sha,digest,cpu,boot,raw,torch,json,np,resource,
              Cases,evaluate,restore,MODES,Counter,defaultdict,install,argparse)
import edge_train
import local_law
from patch_data import domains,pair,skeleton,load,assign
import gzip
import time

SEEDS=(11939,20393,34061)
INVERSE='1e46b085af504e23c0d54701c618f4f4e6b3762f6e670a24baf147c7f21daf73'
N=11590
VOLUME=8


def code():
    return sha(Path(__file__).read_bytes()+(edge_train.code()+local_law.code()).encode())


def split_table(path):
    arrays,info,keys=load(path)
    split=np.array(info['split'])
    topology=[skeleton(k) for k in keys]
    require(all(assign(['topology.1',k])==s for k,s in zip(topology,split,strict=True)),
           'invalid topology split')
    labels=arrays['labels']
    groups=split[labels[:,0]]
    table=[]
    for fold in (0,1,2):
        trials=labels[groups==fold]
        ids=np.unique(trials[:,0])
        targets=np.unique(trials[:,1]).tolist()
        families=set(domains.orbit(pair(int(h))) for h in targets)
        parents=set(topology[i] for i in ids)
        requests=len(np.unique(trials[:,0].astype(np.int64)*65536+trials[:,1]))
        row=dict(parents=len(ids),topology=len(parents),targets=len(targets),functions=len(families),
                 counts=len(trials),requests=requests)
        table.append((parents,families,row))
    for collection in zip(*table):
        if isinstance(collection[0],set):
            a,b,c=collection
            require(not a&b and not a&c and not b&c,'leaking factor')
    return [r[-1] for r in table]


def plan(a):
    require(digest(a.data)==INVERSE,'data hash')
    data=Cases(a.data)
    folds=split_table(a.data)
    cases=data.audit(2,N)
    require(len(set(cases))==len(cases)==folds[2]['requests']==N,'incomplete holdout')
    arms={}
    for name in MODES:
        for seed in SEEDS:
            key=name+'-'+str(seed)
            f=a.folder/key
            train=json.loads((f/'training.json').read_bytes())
            m=local_law.Law(f/'net.int8.safetensors',False)
            require(train['int8']==m.version and m.info['quant'] and
                    m.info['plan']==train['plan']==dict(code=edge_train.code(),seed=seed,
                    policy=dict(mode=name,d=48),training=INVERSE,rate=.018,steps=800,choices=12,
                    batch=12,holdout='development',n=192),'training mismatch')
            require(train['fp32']==digest(f/'net.safetensors') and len(train['steps'])==800,'partial')
            arms[key]=dict(fp32=train['fp32'],int8=m.version,local=m.proof)
    return dict(engine=code(),folds=folds,arms=arms,requests=sha(raw(cases)),
            inputs=INVERSE,volume=VOLUME,endpoint='first',additional=['three','eight','mrr']),data,cases


def details(choices):
    # Store ranks and attempted edit IDs, not the full decoded circuit.
    return [[int(i),int(h),int(k),[int(a) for a,g,ok in seq]] for i,h,k,seq in choices]


def verify(trace,info):
    require(len(trace)==N and info['requests']==len(trace),'wrong requests')
    ranks=[t[2] for t in trace]
    for n,k in enumerate(('first','three','eight')):
        require(sum(q<(1,3,VOLUME)[n] for q in ranks)==info[k],'different success count')
    require(all(0<=r and len(x)==min(r+1,VOLUME) and len(set(x))==len(x)
                for i,h,r,x in trace) and sum(len(x) for i,h,r,x in trace)==info['checked'],
                'ticket count')
    require(abs(sum(1/(r+1) for r in ranks)-info['mrr'])<1e-7,'mean reciprocal rank')


def handle(a,header,data,cases,key):
    seal=sha(raw(header))
    out=a.out/(key+'.json.gz')
    if out.exists():
        result=json.loads(gzip.decompress(out.read_bytes()))
        require(result['seal']==seal and result['key']==key,'mismatched checkpoint')
    else:
        start=cpu()
        wall=time.monotonic()
        net,_=restore(a.folder/key/'net.int8.safetensors')
        info,seq=evaluate(net,data,cases,VOLUME)
        entries=details(seq)
        result=dict(seal=seal,key=key,statistics=info,entries=entries,
             cpu=cpu()-start,wall=time.monotonic()-wall,peak_kib=resource.getrusage(0).ru_maxrss)
        verify(entries,info)
        tmp=out.with_suffix('.writing')
        tmp.write_bytes(gzip.compress(raw(result),mtime=0))
        tmp.replace(out)
    info=result['statistics']
    entries=result['entries']
    verify(entries,info)
    require(sorted((i,h) for i,h,r,t in entries)==sorted(cases),'wrong query set')
    print(key,header['arms'][key]['local']['correct'],*[info[k] for k in ('first','three','eight')],
        round(result['cpu'],3),result['peak_kib'],info['stamp'],flush=True)


def main(a):
    boot()
    t=cpu()
    header,data,cases=plan(a)
    print('plan',sha(raw(header)),header['folds'],cpu()-t,flush=True)
    if a.lock:
        a.out.mkdir(parents=True,exist_ok=True)
        install(a.out,'audit.json',header)
        return
    require((a.out/'audit.json').read_bytes()==raw(header)+b'\n','lock before evaluating')
    require(0<=a.shard<a.workers,'shard')
    for key in list(header['arms'])[a.shard::a.workers]:handle(a,header,data,cases,key)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','folder','out'):p.add_argument(k,type=Path)
    for k,v in dict(workers=1,shard=0).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--lock',action='store_true')
    main(p.parse_args())
