"""Independent checkpoint, initialization pairing and integer-kernel checks.

Only local work checkpoints are opened with weights_only=True. Published
artifacts remain safetensors. The output lists deterministic hashes with
all metadata removed so intervention pairs can be compared directly.
"""
from collections import defaultdict
import math,hashlib
import closed_marginal as mar
import closed_energy as energy
import closed_potential as potential
import editor_fit as editor
from closed_tree import Path,check,cpu,raw,sha,resource,freeze,json,argparse
from closed_potential import torch,bytes_model,safe_open
from policy import Signed


def signature(state):
    h=hashlib.sha256()
    for k,x in sorted(state.items()):
        h.update(raw([k,str(x.dtype),tuple(x.shape)]))
        h.update(x.contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def verify_integer(net):
    tested=0
    rng=torch.Generator().manual_seed(71409)
    for layer in net.modules():
        if not isinstance(layer,Signed):continue
        rows,width=layer.q.shape
        x=torch.randn((7,width),generator=rng)
        x[0]=0.
        value=layer(x)
        scale=x.abs().amax(1,keepdim=True).clamp_min(1.e-9)/127
        signal=(x/scale).round().clamp_(-127,127).int()
        oracle=signal@layer.q.T.int()
        exact=oracle.float()*(scale*layer.s)
        if layer.b is not None:exact+=layer.b
        check(torch.isfinite(value).all() and torch.equal(value,exact),'integer kernel disagreement')
        left=signal[-1].tolist()
        for j in {0,rows-1}:
            check(oracle[-1,j].item()==sum(a*b for a,b in zip(left,layer.q[j].tolist(),strict=True)),
                  'scalar dot disagreement')
        tested+=1
    check(tested>0,'empty integer model')
    return tested


def one(path):
    record=json.loads((path/'training.json').read_bytes())
    initial=path/'initial.safetensors'
    with safe_open(initial,framework='pt') as data:meta=json.loads(data.metadata()['description'])
    kind=meta['kind']
    library={mar.KIND:mar,energy.KIND:energy,editor.KIND:editor,potential.KIND:potential}[kind]
    cfg=record['config']
    body={k:v for k,v in meta.items() if k not in ('format','epoch')}
    check(sha(raw(body))==record['tag'] and cfg==meta['config'] and meta['epoch']==0 and
          all(sha((path/k).read_bytes())==v for k,v in record['files'].items()),'artifact mismatch')
    start,_=library.restore(initial)
    net,header=library.restore(path/'net.safetensors')
    quantized,working=library.restore(path/'net.int8.safetensors')
    check(header['epoch']==working['epoch']==cfg['epochs'] and
          header['config']==working['config']==cfg,'wrong training')
    before=signature(start.state_dict())
    final=signature(net.state_dict())
    packed=signature(quantized.state_dict())
    check(before!=final and signature(bytes_model(net).state_dict())==packed,'export changed')
    direct=verify_integer(quantized)
    state=path/('recover.pt' if library is editor else 'state.pt')
    checkpoint=torch.load(state,weights_only=True,map_location='cpu')
    check(checkpoint['tag']==record['tag'] and checkpoint['initial']==record['files'][initial.name]
          and signature(checkpoint['model'])==final and
          raw(checkpoint['trace'])==raw(record['trace']),'mismatched final checkpoint')
    count=cfg['source']['examples'] if library is energy else cfg['examples']
    trace=record['trace']
    steps=cfg['epochs']*math.ceil(count/cfg['batch'])
    check(trace['updates']==steps and trace.get('examined',trace.get('examples'))==count*cfg['epochs'],
          'missing observations')
    dims=sha(raw([(k,list(v.shape)) for k,v in sorted(net.state_dict().items())]))
    tag=(kind,cfg['seed'],dims)
    return tag,dict(kind=kind,seed=cfg['seed'],mode=cfg['mode'],start=before,trained=final,
                    quantized=packed,verified_layers=direct,updates=steps,parents_or_states=count,
                    files=record['files'])


def run(a):
    freeze()
    t=cpu()
    groups=defaultdict(set)
    report={}
    for folder in a.groups:
        for f in sorted(folder.glob('*/training.json')):
            key,row=one(f.parent)
            label=folder.name+'/'+f.parent.name
            check(label not in report,'same path')
            groups[key].add(row['start'])
            report[label]=row
            print('model',label,row['start'][:16],row['quantized'][:16],row['verified_layers'],
                  round(cpu()-t,4),flush=True)
    check(report and all(len(g)==1 for g in groups.values()),'unmatched initial conditions')
    if a.expected:check(len(report)==a.expected,'model count')
    payload=raw(report)+b'\n'
    if a.output.exists():check(a.output.read_bytes()==payload,'new model set')
    else:a.output.write_bytes(payload)
    print('checked',len(report),len(groups),sha(payload),round(cpu()-t,4),
          resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output',type=Path)
    ap.add_argument('groups',nargs='+',type=Path)
    ap.add_argument('--expected',type=int)
    run(ap.parse_args())
