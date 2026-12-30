"""Rerun the INT8 writer diagnostics including all competing reference paths."""
from fitter import Path,boot,Requests,require,cpu,torch,gen,cycle,json,digest,code,sha,raw
from types import SimpleNamespace
from safetensors import safe_open
import argparse


def run(p):
    boot()
    t=cpu()
    material=p/'foundry'
    data=material/'curr91.npz'
    initial=p/'duplex/fork74A/selected.int8.safetensors'
    parent,_=gen.load(initial)
    for name in ('fit91A','fit91B'):
        folder=material/name
        job=json.loads((folder/'training.json').read_bytes())
        metrics=json.loads((folder/'metrics.json').read_bytes())
        require(job['engine']==code() and job['data']==digest(data) and job['parent']==digest(initial)
             and sha(raw(job))==metrics['job'],'unrecognized training run')
        options=SimpleNamespace(**job['options'])
        requests=Requests(data,options.mode)
        require([len(v) for v in requests.folds]==[2874,540],'incorrect number of parent masks')
        file=folder/'final.int8.safetensors'
        net,meta=gen.load(file)
        require(digest(file)==metrics['int8'] and digest(folder/'final.safetensors')==metrics['fp32']
             and meta['precision']=='int8' and meta['info']['job']==metrics['job']
             and gen.describe(net)==metrics['parameters']==340714,'checkpoint')
        for arm,actor in [('before',parent),('signed',net)]:
            with torch.no_grad():got=cycle(actor,requests.batches(1,options,0),options.mode,options)
            names=['requests','programs','tokens','constrained','grammar','violations','first','best']
            for k in names:require(got[k]==metrics[arm][k],f'{name} {arm} changed {k}')
            print(name,arm,{k:got[k] for k in names},flush=True)
    forecast=json.loads((material/'grid100.json').read_bytes())
    require(len(forecast['checkpoints'])==30 and len(forecast['cohort'])==16,'outcome lock')
    for label,expected in forecast['checkpoints'].items():
        f=material/'ref94'/(label+'.safetensors')
        require(digest(f)==expected,'changed pricing weights')
        with safe_open(str(f),framework='pt',device='cpu') as stream:
            meta=json.loads(stream.metadata()['experiment'])
            require(meta['engine']==forecast['engine'] and meta['data']['records']==forecast['training'],
                  'mismatched transfer target')
    for record in forecast['predictions'].values():
        require(len(record['order'])==16 and all(sorted(row)==list(range(8)) for row in record['order']),
              'incomplete ordering')
    print('checked predictions',len(forecast['predictions']),cpu()-t,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--store',type=Path,default=Path(__file__).resolve().parent/'results')
    run(p.parse_args().store)
