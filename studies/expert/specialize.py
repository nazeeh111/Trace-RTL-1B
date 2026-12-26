"""Specialize every conditional feed-forward path with the new shared trunk.

All incoming FFNs are byte-identical to the original scratch origin.
Expert deltas are imported only after the identity check. Development
labels cannot alter training records, the routing tree or its thresholds.
Use continual's exact same optimizer, resumable shards, quantization and
completeness checks. Additional inputs and labels come from separate ledgers.
"""
from fusion import (Path,torch,np,check,sha,file_sha,signature,SPARSE,Policy,restore,sizes,store)
from overlay import Overlay,open_read,code as target_code
from augment import require,paired
from switch_model import parameters
from continual import (INDEX,BASE,weights,LABELS,measure as original_measure)
from contextlib import ExitStack,nullcontext
from horizon import lifetime_labels
from unittest.mock import patch
import continual
import argparse
import json


def code():
    return sha(Path(__file__).read_bytes()+Path(__file__).with_name("horizon.py").read_bytes()+
               (target_code()+signature()+continual.fingerprint()).encode())


def seed(a):
    net,header=restore(a.base)
    _,initial=weights(a.scratch)
    meta,state=weights(a.parent)
    check(meta['base']==file_sha(a.scratch)==header['training']['plan']['base'],'different scratch origin')
    check(meta['kind']=='conditional-ffn-operand-v1' and meta['code']==continual.signature(),
          'initial expert schema')
    check(all(torch.equal(block,initial[k]) for k,block in parameters(net).items()),'changed trunk FFNs')
    k=meta['parameters']['experts']
    params=sizes(net,k)
    check(params['per_expert']==meta['parameters']['per_expert'] and k==1216,'FFN layout')
    parent=file_sha(a.parent)
    cfg=dict(kind=SPARSE,code=signature(),base=file_sha(a.base),parameters=params,parent=parent,
             shards=meta['shards'],source='initial')
    path=a.out/('seed-%02d.safetensors'%a.lane)
    if path.exists():
        existing,router=weights(path)
        check(existing==cfg and torch.equal(router['routing'],state['routing']),'different initial basis')
    else:store(path,{'routing':state['routing']},cfg)
    return path


def tensors(rows):
    features=torch.from_numpy(np.stack([r[1] for r in rows]))
    y,c=[torch.from_numpy(np.stack([r[j] for r in rows])) for j in (2,3)]
    s,d,t=[torch.tensor([r[j] for r in rows]) for j in (4,5,6)]
    return features,y,c,s,d,t


def measure(logits,y,c,s,d,t):
    counts=original_measure(logits,y,c,s,d,t)
    pick=logits.argmax(1,keepdim=True)
    cost=c.gather(1,pick)[:,0]
    cheap=cost==c.min(1).values
    for key,flag in [('fourth',d==4),('fifth',d==5),('six_plus',d>=6),('root_long',(t==0)&(d>=3)),('visited',s==2)]:
        support=flag&(d>=2)
        counts[key]=int(support.sum())
        counts[key+'_hit']=int((support&cheap).sum())
        counts[key+'_feasible']=int((support&(cost<255)).sum())
    return counts


def prepare(a):
    db=open_read(a.data)
    aux=open_read(a.support)
    cfg,manifests=require(db,aux,a.limit)
    check(cfg['index']==file_sha(a.parent),'parent index changed')
    labels={}
    if a.overlay:
        for name in ('dev','fit'):
            if name=='fit' and a.limit:size=a.limit
            else:
                record=db.execute('select summary from splits where fold=?',(name,)).fetchone()
                check(record,'trajectory split missing')
                size=json.loads(record[0])['tasks']
            table=Overlay(a.overlay,a.parent,a.limit,name,size)
            manifests[name]['labels']=table.tag
            manifests[name]['identity']=dict(table.stats)
            labels[name]=table
    manifests['strength']=a.scale
    manifests['parent']=file_sha(a.parent)
    if not a.trial:check(a.overlay and not a.limit,'full training requires the deep ledger')
    db.close()
    def records(db,fold,stripe,limit):
        stream=paired(db,aux,fold,stripe,limit=limit)
        for row in stream:
            if fold in labels:row=labels[fold].apply(row)
            r,n,x,y,c,s,d,t,f=row
            yield r,n,np.concatenate([x,f],axis=1),y,c,s,d,t
    return cfg,manifests,records,labels,aux


def run(a):
    torch.set_num_threads(1)
    check(0<=a.scale<=1,'initial expert strength')
    a.out.mkdir(parents=True,exist_ok=True)
    a.index=seed(a)
    cfg,manifests,records,labels,aux=prepare(a)
    version=code()
    parts=a.parts or a.parent.with_suffix('')
    def start(index,base,capacity):
        return Policy(base,index,capacity=capacity,parts=parts,scale=a.scale)
    # Bind only this in-process invocation. No change to the public trainer
    # or its fingerprint, and no mutable module state survives this scope.
    functions=dict(identity=lambda db,limit,index:(cfg,manifests),fingerprint=lambda:version,
         Policy=start,records=records,tensors=tensors,measure=measure,KIND=SPARSE,signature=signature)
    try:
        with ExitStack() as scope:
            for name,value in functions.items():scope.enter_context(patch.object(continual,name,value))
            continual.run(a)
    finally:aux.close()
    print('labels',{k:dict(v.stats) for k,v in labels.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('data','support','base','out'):p.add_argument(field,type=Path)
    p.add_argument('--overlay',type=Path)
    p.add_argument('--parts',type=Path)
    p.add_argument('--parent',type=Path,default=INDEX)
    p.add_argument('--scratch',type=Path,default=BASE)
    p.add_argument('--label',choices=tuple(LABELS),default='cells')
    p.add_argument('--stripes',type=int,nargs='+')
    for k in ('novisit','trial','merge'):p.add_argument('--'+k,action='store_true')
    for k,v in dict(seed=167,epochs=2,batch=40,every=4,until=0,limit=0,take=32,lanes=1,lane=0,
                    scale=1.,lr=.00018,coverage=.25,soft=.15,exact=1.4,root=1.25).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--lifetime',action='store_true')
    a=p.parse_args()
    with lifetime_labels() if a.lifetime else nullcontext():
        run(a)
