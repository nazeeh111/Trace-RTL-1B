"""Validate repeated supervision trials and named-tensor exports."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import argparse
import itertools
import torch
from colearn import code as train_code
from racer import check,restore
from package import read,sha


HERE=Path(__file__).resolve().parent
BASE=HERE/'results'/'cofactor'
LABELS=('witness','short','cells')
STAGES=('initial','best','final','int8')


def fingerprint(values):
    h=hashlib.sha256()
    for k,t in sorted(values.items()):
        h.update(repr((k,tuple(t.shape),str(t.dtype))).encode())
        h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def validate(root,seeds,length):
    torch.set_num_threads(1)
    common=None
    sources=defaultdict(set)
    stats=[]
    for seed in seeds:
        starts=set()
        for label in LABELS:
            d=root/(label+'-'+str(seed))
            r=json.loads((d/'report.json').read_bytes())
            meta=r['meta']
            q=meta['recipe'].copy()
            check(q.pop('label')==label and q.pop('seed')==seed and q['limit']==length,'trial')
            fixed=(q,meta['version'],meta['dev'],meta['parameters'],meta['torch'],r['updates'])
            if common is None:common=fixed
            check(common==fixed and meta['version']==train_code(),'version')
            check(meta['training']['priced']==(label!='witness') and
                  meta['training']['counts']['states']==length,'row count')
            sources[meta['training']['priced']].add(meta['training']['sha'])
            check(len(r['history'])==q['epochs'] and len(r['weights'])==len(STAGES),'missing run')
            def rank(row):
                x=row['dev']
                return (x['cells_one'],x['short_one'],-x['cells_nll'])
            best=max(r['history'],key=rank)
            check([list(rank(best)),best['epoch']]==r['best'],'wrong epoch')
            for i,x in enumerate(r['history'],1):
                check(x['epoch']==i and x['train']['rows']==length and
                      x['dev']['rows']==meta['dev']['counts']['states'],'incomplete epoch')
            for key in STAGES:
                file=d/(key+'.safetensors')
                check(sha(file)==r['weights'][key],'weight hash')
                net,info=restore(file)
                epoch={'initial':0,'final':q['epochs']}.get(key,best['epoch'])
                check(info['meta']==dict(meta,epoch=epoch) and (key=='int8')==(info['precision']=='int8'),'metadata')
                if key=='initial':starts.add(fingerprint(net.state_dict()))
                if key=='best':anchor=net.state_dict()
                if key=='int8':
                    from package import quantized
                    _,packed=read(file)
                    for name,v in anchor.items():
                        if name.endswith('.weight'):
                            a,b=quantized(v)
                            check(torch.equal(a,packed[name[:-6]+'int8']) and
                                  torch.equal(b,packed[name[:-6]+'scale']),'quantizer')
                        else:check(torch.equal(v,packed[name]),'changed parameter')
            stats.append(dict(label=label,seed=seed,epoch=best['epoch'],initial=r['initial']['cells_one'],
                        best=best['dev']['cells_one'],short=best['dev']['short_one'],
                        final=r['history'][-1]['dev']['cells_one'],int8=r['quantized']['cells_one'],
                        n=best['dev']['cells'],cpu=r['cpu'],wall=r['wall'],peak_kib=r['peak_kib'],
                        gpu_seconds=r['gpu_seconds']))
        check(len(starts)==1,'initial weights differ')
    check(len(sources)==2 and all(len(x)==1 for x in sources.values()),'unmatched input hashes')
    return stats


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=BASE)
    p.add_argument('--seeds',nargs='+',type=int,default=[663,1189,2731])
    p.add_argument('--length',type=int,default=1920)
    a=p.parse_args()
    for row in validate(a.root,a.seeds,a.length):print(json.dumps(row,sort_keys=True))
