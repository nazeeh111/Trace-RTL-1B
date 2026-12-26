"""Audit the two-stage sparse continuation, inventory and actual changed values.

No optimization, task sampling or validation-time selection occurs here.
--tensors streams both releases, verifying the installed shard bytes.
"""
from fetch_v2 import ROOT,PARAMS,digest,check,metadata,index,Path,HERE
import argparse
import gzip
import json
import math
from collections import Counter

OLD=HERE.parents[1]/'forge'/'weights'/'switch-1b.safetensors'


def raw(data):return json.dumps(data,allow_nan=False,sort_keys=True,separators=(',',':')).encode()


def save(path,data):
    buf=raw(data)
    if path.suffix=='.gz':buf=gzip.compress(buf,compresslevel=5,mtime=0)
    else:buf+=b'\n'
    if path.exists():check(buf==path.read_bytes(),'different existing ledger')
    else:path.write_bytes(buf)


def validate(folder,build=None):
    files=index(folder)
    old=metadata(OLD)
    report=json.loads((folder/'report.json').read_bytes())
    shared=json.loads((folder/'shared.json').read_bytes())
    cfg=report['config']
    check(cfg['dataset']['parent']==digest(OLD),'different parent')
    check(PARAMS['per_expert']==old['parameters']['per_expert'] and
          shared['weights']['best']==shared['weights']['final']==cfg['base'] and
          shared['weights']['initial']==digest(folder/'initial.safetensors') and
          shared['plan']['base']==old['base'] and shared['trainable']==PARAMS['shared'],
          'shared model')
    check(PARAMS['per_expert']+PARAMS['shared']==PARAMS['active'] and
          PARAMS['trainable']==PARAMS['per_expert']*PARAMS['experts'] and
          PARAMS['trainable']+PARAMS['shared']==PARAMS['total'],'inventory')
    path=folder/'ledger.json.gz'
    if build:
        shards=[json.loads((build/f'log-{i:04}.json').read_bytes()) for i in range(38)]
        save(path,shards)
    shards=json.loads(gzip.decompress(path.read_bytes()))
    coverage=json.loads((folder/'coverage.json').read_bytes())
    train=coverage['fit']['totals']
    dev=coverage['dev']['totals']
    after=Counter()
    before=Counter()
    stats=Counter()
    peaks=[]
    rows=[]
    for name,part,record in zip(files,report['shards'],shards,strict=True):
        check(record['config']==cfg and all(record[k]==v for k,v in part.items()),'different recipe')
        check(record['gpu_seconds']==0 and record['cpu']>0 and record['wall']>0,'missing training time')
        for i,info in zip(range(part['lo'],part['hi']),record['experts'],strict=True):
            check(info['index']==i and info['rows']>=1 and info['steps']>=2 and
                  0<info['changed']<=PARAMS['per_expert'] and math.isfinite(info['error']),'untrained slot')
            check(len(info['epochs'])==cfg['epochs'] and info['steps']==sum(r['steps'] for r in info['epochs']),
                  'incomplete epoch')
            check(info['rows']==coverage['fit']['route_counts'][i] and
                  info['before'].get('states',0)==info['after'].get('states',0)==coverage['dev']['route_counts'][i],
                  'unaccounted example')
            rows.append(info['rows'])
            before.update(info['before'])
            after.update(info['after'])
            for r in info['epochs']:
                check(r['examples']==info['rows'] and r['actions']>=r['examples'] and
                      r['literals']>=r['examples']*4 and math.isfinite(r['loss']),'missing training examples')
                stats.update(r)
            stats.update(trained=1,changed=info['changed'],rows=info['rows'])
        stats.update(cpu=record['cpu'],wall=record['wall'])
        peaks.append(record['peak_kib'])
    check(dict(before)==report['summary']['before'] and dict(after)==report['summary']['after'] and
          dict(stats)==report['summary']['total'],'broken totals')
    check(stats['trained']==len(rows)==1216 and train['states']==528015 and
          stats['rows']==train['included']==528015-train['excluded'] and
          stats['examples']==train['included']*2 and stats['actions']==train['trained_actions']*2 and
          stats['literals']==train['trained_literals']*2 and
          before['states']==after['states']==dev['included']==26889,'missing coverage')
    return shards,dict(shards=len(shards),routes=len(rows),parameters=PARAMS,
       least=min(rows),most=max(rows),baseline=digest(OLD),index=report['index'],
       reported_changed=stats['changed'],raw_states=train['states'],excluded=train['excluded'],fit_states=sum(rows),dev_states=before['states'],
       examples=stats['examples'],steps=stats['steps'],literals=stats['literals'],actions=stats['actions'],
       cpu=stats['cpu'],summed_worker_wall=stats['wall'],peak_worker_kib=max(peaks),gpu_seconds=0,
       before=dict(before),after=dict(after))


def tensor_check(folder,shards):
    from fusion import restore,sizes,signature,snapshot,SPARSE,torch
    from continual import weights,expand,part_name,BASE
    import specialize
    torch.set_num_threads(1)
    old,parts=weights(OLD)
    new,fresh=weights(folder/'policy.safetensors')
    # The published run built its targets under the lifetime overlay.
    with specialize.lifetime_labels():
        trainer=specialize.code()
    check(new['kind']==SPARSE and new['code']==signature() and
          new['config']['code']==trainer,'trainer or code version')
    check(torch.equal(parts['routing'],fresh['routing']),'routing changed')
    net,_=restore(folder/'base.safetensors')
    check(sizes(net,1216)==PARAMS,'runtime dimensions')
    _,base=weights(BASE)
    ff=snapshot(net)
    check(all(torch.equal(base[k],v) for k,v in ff.items()),'incompatible initial FFNs')
    total=0
    byte_count=0
    for j,book in enumerate(shards):
        name=part_name(j)
        path=folder/'policy'/name
        previous=OLD.with_suffix('')/name
        check(digest(path)==book['sha'] and digest(previous)==old['shards'][j]['sha'],'bad shard')
        meta,newpart=weights(path)
        _,oldpart=weights(previous)
        check(meta==dict(kind=SPARSE,config=book['config'],lo=book['lo'],hi=book['hi']),'shard binding')
        check(newpart.keys()==oldpart.keys() and
              all(v.shape==oldpart[k].shape and v.dtype==oldpart[k].dtype and v.shape[0]==32
                  for k,v in newpart.items()),'ill-formed projection')
        for i,item in enumerate(book['experts']):
            a=expand({k:v[i] for k,v in oldpart.items()},ff)
            b=expand({k:v[i] for k,v in newpart.items()},ff)
            n=sum(int((a[k]!=b[k]).sum()) for k in ff)
            check(n==item['changed'],'projection values changed')
            total+=n
        byte_count+=path.stat().st_size
        print('verified shard',j,book['hi'],total,flush=True)
    return dict(actual_changed=total,shard_bytes=byte_count)


def run(a):
    shards,record=validate(a.folder,a.build)
    if a.tensors:
        record.update(tensor_check(a.folder,shards))
        check(record['reported_changed']==record['actual_changed'],'export mismatch')
    if a.output:save(a.output,record)
    print({k:v for k,v in record.items() if k not in ('before','after')})
    for x in ('cells','witness','teacher','root','deep','root_long','visited','six_plus'):
        print(x,record['before'].get(x),record['before'].get(x+'_hit'),record['after'].get(x+'_hit'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=ROOT)
    p.add_argument('--build',type=Path)
    p.add_argument('--tensors',action='store_true')
    p.add_argument('--output',type=Path)
    run(p.parse_args())
