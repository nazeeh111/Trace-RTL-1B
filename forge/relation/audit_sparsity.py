"""Count parameters and distinct updates independently of the training loop.

Stream each exported shard. Exclude quantization scales, layer constants,
tree descriptors and the extra reference copy of the base feed-forwards.
With --data, replay every training assignment using the inference tree.
The check is an internal consistency test, not proof of training provenance.
"""
import argparse,hashlib,json,resource,time,math
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from switch_live import Tree,moments

def file_hash(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
    with safe_open(str(path),framework='pt',device='cpu') as s:
        head=json.loads(s.metadata()['trace'])
        return head,{k:s.get_tensor(k) for k in s.keys()}

def histogram(tree,data,split):
    from switch_data import stream
    count=np.zeros(tree.k,dtype=np.int64)
    keys=[]
    tokens=actions=0
    for i,n,tag,x,y in stream(data,split):
        keys.append((i,n,tag,len(x)))
        route=tree(moments(x))
        count+=np.bincount(route,minlength=tree.k)
        tokens+=2*n*len(x);actions+=y.numel()
    prob=count[count>0]/count.sum()
    return dict(manifest=hashlib.sha256(repr(keys).encode()).hexdigest(),states=int(count.sum()),
              tokens=tokens,actions=actions,routes=int(len(prob)),histogram=count.tolist(),
              effective=math.exp(float(-(prob*np.log(prob)).sum())))

@torch.inference_mode()
def audit(index,base,log,data=None):
    torch.set_num_threads(1)
    t=time.process_time();start=time.monotonic()
    report=json.loads(log.read_text())
    meta,route=read(index)
    b,trunk=read(base)
    if (meta['kind']!='conditional-ffn-operand-v1' or b['kind']!='operand-attention-v1' or
            meta['base']!=file_hash(base) or report['index']!=file_hash(index) or
            meta['config']!=report['config'] or meta['config']['permute'] or
            report['router']['base']!=meta['base']):raise ValueError('identity')
    if set(route)!={'routing'}:raise ValueError('unexpected weight')
    k=1+len(route['routing'])
    tree=Tree(route['routing'],k)
    # Derive block shapes directly from released layer names.
    constants={'mu','sigma','columns'}
    p={s:w.numpy() for s,w in trunk.items() if s not in constants}
    f={s:w for s,w in p.items() if '.mlp.1.' in s or '.mlp.3.' in s}
    if not f or any(not s.endswith(('.weight','.bias')) for s in p):raise ValueError('tensor set')
    active=sum(w.size for w in p.values())
    expert=sum(w.size for w in f.values())
    expected=dict(shared=active-expert,active=active,per_expert=expert,experts=k,
                  total=active+(k-1)*expert,trainable=k*expert)
    if not meta['parameters']==report['parameters']==expected:raise ValueError('parameter count')
    required=set(f)|{s+'.scale' for s,w in f.items() if w.ndim==2}
    fingerprints=set();hist=[];changed=[];norms=[];bytes_=0
    for j,entry in enumerate(meta['shards']):
        lo,hi=entry['lo'],entry['hi']
        if lo!=len(hist) or not lo<hi<=min(lo+32,k):raise ValueError('shard range')
        path=index.with_suffix('')/f'experts-{j:04}.safetensors'
        if not file_hash(path)==entry['sha']==report['parts'][j]['sha']:raise ValueError('shard')
        info,raw=read(path)
        if (info!=dict(lo=lo,hi=hi,kind=meta['kind'],config=meta['config']) or set(raw)!=required
                or any(len(x)!=hi-lo for x in raw.values())):raise ValueError('shard layout')
        bytes_+=path.stat().st_size
        for i in range(hi-lo):
            count=0;energy=0.;fingerprint=hashlib.sha256()
            for name,reference in sorted(f.items()):
                delta=raw[name][i].numpy()
                if reference.ndim==2:
                    scales=raw[name+'.scale'][i].numpy()
                    if scales.shape!=(len(reference),) or np.any(scales<=0) or delta.dtype!=np.int8:
                        raise ValueError('int8 array')
                    delta=delta.astype(np.float32)*scales[:,None]
                if delta.dtype!=np.float32 or reference.shape!=delta.shape or not np.isfinite(delta).all():
                    raise ValueError('update')
                actual=reference+delta
                if not np.isfinite(actual).all():raise ArithmeticError('nonfinite')
                count+=int(np.count_nonzero(actual!=reference))
                energy+=float(np.sum(delta*delta,dtype=np.float64))
                fingerprint.update(actual.tobytes(order='C'))
            item=report['experts'][lo+i]
            if (not count or count!=item['changed'] or item['id']!=lo+i or item['updates']<=0 or
                    item['samples']<=0 or len(item['epochs'])!=meta['config']['epochs'] or
                    any(a['n']!=item['samples'] or not a['norm']>0 for a in item['epochs'])):
                raise ArithmeticError('missing training coverage')
            hist.append(item['samples']);changed.append(count);norms.append(math.sqrt(energy))
            fingerprints.add(fingerprint.digest())
        del raw
    if (len(fingerprints)!=k or len(hist)!=k or sum(hist)!=report['router']['states'] or
            bytes_!=report['summary']['compressed_bytes'] or sum(changed)!=report['summary']['changed']):
        raise ArithmeticError('aggregate mismatch')
    def stats(values):
        return dict(min=min(values),median=float(np.median(values)),max=max(values),sum=sum(values))
    replay={}
    if data:
        for fold in ('fit','dev','mixed'):
            replay[fold]=histogram(tree,data,fold)
        a=replay['fit']
        if a['histogram']!=hist or a['manifest']!=report['router']['source']:raise ArithmeticError('wrong routes')
        for epoch in report['summary']['epochs']:
            if (a['states'],a['tokens'],a['actions'])!=(epoch['n'],epoch['tokens'],epoch['actions']):
                raise ArithmeticError('wrong workload')
    return dict(index=file_hash(index),base=file_hash(base),counts=expected,distinct=len(fingerprints),
        samples=stats(hist),changed=stats(changed),distance=stats(norms),shards=len(meta['shards']),
        bytes=bytes_,route_checks=replay,cpu=time.process_time()-t,wall=time.monotonic()-start,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,gpu_seconds=0)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('index','base','log','out'):p.add_argument(name,type=Path)
    p.add_argument('--data',type=Path)
    a=p.parse_args()
    result=audit(a.index,a.base,a.log,a.data)
    tmp=a.out.with_suffix('.pending')
    tmp.write_text(json.dumps(result,allow_nan=False,indent=2,sort_keys=True)+'\n')
    tmp.replace(a.out)
    print({k:v for k,v in result.items() if k!='route_checks'})
    for k,u in result['route_checks'].items():print(k,u['states'],u['routes'],round(u['effective'],1))
