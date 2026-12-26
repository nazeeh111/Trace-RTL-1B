"""Repackage synthetic-run metrics and neural weights and verify their hashes.

This command never copies RTL, tool working directories or training state.
"""
from pathlib import Path
import argparse
import hashlib
import json
import gzip
import re

HERE=Path(__file__).resolve().parent


def check(ok,why):
    if not ok:raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tensor(raw):
    n=int.from_bytes(raw[:8],'little')
    check(2<=n<=min(1<<20,len(raw)-8),'invalid tensor header')
    d=json.loads(raw[8:8+n])
    check('__metadata__' in d,'missing tensor metadata')
    return d


def encode(data):
    return (json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()


def stamp(path,raw):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.is_file():
        check(sha(path.read_bytes())==sha(raw),'cannot replace '+path.name)
        return
    tmp=path.with_suffix(path.suffix+'.part')
    tmp.write_bytes(raw)
    tmp.replace(path)


def bundle(root,a):
    folder=a.out
    reports=folder/'results'
    graphs=(root/'lineage.json.gz').read_bytes()
    json.loads(gzip.decompress(graphs))
    stamp(reports/'lineage.json.gz',graphs)
    for key in (*a.fit,*a.compare,*a.receipt):check(re.fullmatch(r'[a-z0-9-]+',key),'run key')
    for key in a.fit:
        data=json.loads((root/key/'fit.json').read_bytes())
        for name,h in data['config']['software'].items():
            check(Path(name).name==name and sha((HERE/name).read_bytes())==h,'changed training file '+name)
        for name,h in data['weights'].items():
            check(name in ('initial','best','direct','final'),'checkpoint name')
            f=key+'/'+name+'.safetensors'
            raw=(root/f).read_bytes()
            tensor(raw)
            check(sha(raw)==h,'changed checkpoint')
            stamp(folder/'weights'/f,raw)
        stamp(reports/'training'/(key+'.json'),encode(data))
    raw=(root/'price643-int8.safetensors').read_bytes()
    stamp(folder/'weights'/'price643-int8.safetensors',raw)
    for key in a.compare:
        report=json.loads((root/key/'report.json').read_bytes())
        cases=[json.loads(f.read_bytes()) for f in sorted((root/key).glob('[0-9]*.json'),key=lambda p:int(p.stem))]
        check(len(cases)==report.get('cases',report.get('count')),'incomplete report')
        result=encode(dict(report=report,records=cases))
        stamp(reports/'evaluation'/(key+'.json.gz'),gzip.compress(result,compresslevel=9,mtime=0))
    for key in a.receipt:
        data=json.loads((root/key/'report.json').read_bytes())
        stamp(reports/'delivery'/(key+'.json'),encode(data))
    checks=folder/'CHECKSUMS'
    files=sorted(f for tree in ('weights','results') for f in (folder/tree).rglob('*') if f.is_file())
    check(all(not f.is_symlink() and f.suffix in ('.safetensors','.gz','.json') for f in files),'artifact types')
    checks.write_text(''.join(sha(f.read_bytes())+'  '+f.relative_to(folder).as_posix()+'\n' for f in files))


def verify(folder):
    approved={}
    for row in (folder/'CHECKSUMS').read_text().splitlines():
        expected,name=row.split('  ')
        f=folder/name
        check(f.resolve().is_relative_to(folder.resolve()) and not f.is_symlink(),'path')
        check(name not in approved and sha(f.read_bytes())==expected,'artifact checksum '+name)
        approved[name]=expected
    check({f.relative_to(folder).as_posix() for k in ('weights','results')
           for f in (folder/k).rglob('*') if f.is_file()}==set(approved),'incomplete checksums')
    known=set()
    reports=folder/'results'
    for path in (reports/'training').glob('*.json'):
        d=json.loads(path.read_bytes())
        check(d['gpu_seconds']==0 and d['cpu']>0 and d['best_epoch']<=len(d['history']),'training counters')
        for name,h in d['weights'].items():
            f=f'weights/{path.stem}/{name}.safetensors'
            check(approved[f]==h,'weights')
            weights=tensor((folder/f).read_bytes())
            header=json.loads(weights['__metadata__']['config'])
            check(header['arch']==d['config']['arch'],'architecture')
            known.add(h)
    head=tensor((folder/'weights/price643-int8.safetensors').read_bytes())
    q=json.loads(head['__metadata__']['trace'])
    check(q['origin']==approved['weights/price643/best.safetensors'] and
          q['precision']=='int8' and any('.int8' in k and v['dtype']=='I8'
                                      for k,v in head.items()),'incorrect quantization source')
    known.add(approved['weights/price643-int8.safetensors'])
    rows=0
    for path in (reports/'evaluation').glob('*.json.gz'):
        d=json.loads(gzip.decompress(path.read_bytes()))
        cfg=d['report']['config']
        for model in cfg.get('weights',cfg.get('models',{})).values():
            h=model['sha'] if isinstance(model,dict) else model
            check(h in known,'missing evaluation model')
        cases=d['records']
        check(len(cases)==len({r['seed'] for r in cases})==d['report'].get('cases',d['report'].get('count')),
              'case count')
        rows+=len(cases)
    for path in (reports/'delivery').glob('deploy*.json'):
        item=json.loads(path.read_bytes())
        if not item['accepted']:
            check(item['source']==item['result'],'retention')
            continue
        if item.get('replay'):
            original=json.loads(path.with_name(path.name.replace('-replay','')).read_bytes())
            for name in ('source','result','measured_area','slack','saving','accepted'):
                check(item[name]==original[name],'changed replay')
        else:check(item['saving']>0 and item['slack']>=0,'invalid acceptance')
    print(json.dumps(dict(files=len(approved),evaluation_records=rows,unique_checkpoints=len(known))))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=HERE)
    p.add_argument('--from-runs',type=Path)
    for name in ('fit','compare','receipt'):p.add_argument('--'+name,nargs='*',default=[])
    a=p.parse_args()
    if a.from_runs:bundle(a.from_runs,a)
    verify(a.out)
