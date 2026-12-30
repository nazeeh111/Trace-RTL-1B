"""Rebuild the 31-policy registration and check the 14 additional writers."""
from pathlib import Path
from types import SimpleNamespace
from fitter import boot,gen,require,torch,cpu,raw,sha,digest,Requests,json,code,cycle
from auction import playoff,patch,version
import importlib.util

# Other study directories on the import path also contain lessons.py.
_spec=importlib.util.spec_from_file_location('foundry_lessons',Path(__file__).with_name('lessons.py'))
lessons=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lessons)
import argparse


def verify(data,all_metrics):
    boot()
    t=cpu()
    f=data/'foundry'
    base=data/'duplex/fork74A/selected.int8.safetensors'
    book=playoff.read(Path(__file__).resolve().parent.parent/'microcode/banks52.json.gz')
    with patch.object(playoff,'version',version):
        body=raw(playoff.plan(SimpleNamespace(material=data),book,playoff.ALL))+b'\n'
    require(body==playoff.LOCK.read_bytes(),'changed plans')
    plan=json.loads(body)
    subjects=plan['subjects']
    require(len(plan['arms'])==31 and set(subjects)=={'transfer','selection'} and
          len(set(subjects['transfer']+subjects['selection']))==512,'allocation')
    print('locked',sha(body),flush=True)
    for letter in 'ABCDEF':
        name='fit88'+letter
        sub=f/name
        job=json.loads((sub/'training.json').read_bytes())
        r=json.loads((sub/'metrics.json').read_bytes())
        require(job['data']==digest(f/'curr88.npz') and job['engine']==code() and
                job['parent']==digest(base) and sha(raw(job))==r['job'],'training lineage')
        args=SimpleNamespace(**job['options'])
        src=Requests(f/'curr88.npz',args.mode)
        file=sub/'final.int8.safetensors'
        net,meta=gen.load(file)
        require(meta['precision']=='int8' and meta['info']['job']==r['job'] and
               digest(file)==r['int8'] and digest(sub/'final.safetensors')==r['fp32'],'writer')
        if all_metrics:
            with torch.no_grad():got=cycle(net,src.batches(1,args,0),args.mode,args)
            for k in ('requests','programs','tokens','constrained','grammar','violations','first','best'):
                require(got[k]==r['signed'][k],name+' '+k)
        print(name,args.mode,list(map(len,src.folds)),r['signed']['best'],flush=True)
    choices=lessons.Lessons(f/'choices91.npz')
    print('implementation records',list(map(len,choices.split)),len(choices.d['groups']),flush=True)
    names=sorted({s['writer']['model'].split('/')[2] for s in plan['arms'].values()
                        if s['writer']['model'].startswith('foundry/learn92/')})
    require(len(names)==8,'expected physical lessons')
    for name in names:
        folder=f/'learn92'/name
        r=json.loads((folder/'report.json').read_bytes())
        cfg=r['run']
        require(cfg['parent']==digest(base) and cfg['engine']==lessons.code() and
                cfg['data']==digest(f/'choices91.npz'),'implementation data')
        args=SimpleNamespace(**cfg['options'])
        file=folder/'final.int8.safetensors'
        net,meta=gen.load(file)
        require(meta['precision']=='int8' and meta['info']['adaptation']==cfg and
               digest(folder/'final.safetensors')==r['fp32'] and digest(file)==r['int8'],'policy')
        if all_metrics:
            initial,_=gen.load(base)
            if args.mode=='no_evidence':initial.spec['view']='root'
            prior=lessons.reference(initial,choices,args)
            got=lessons.cycle(net,choices,args,args.epochs)
            for k in ('cases','programs','ties','late','pair_correct','pair_distinct'):
                require(got[k]==r['after'][k] and prior[k]==r['before'][k],name+' '+k)
        print(name,r['after']['ties'],r['after']['pair_correct'],flush=True)
    print('checked',len(plan['arms']),cpu()-t,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--store',type=Path,default=Path(__file__).resolve().parent/'results')
    p.add_argument('--metrics',action='store_true')
    a=p.parse_args()
    verify(a.store,a.metrics)

