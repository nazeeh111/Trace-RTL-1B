"""Copy inference assets alone, without evaluation data or processor inputs.

The deployment directory contains only frozen scalar tables, safetensors
and a digest manifest. The scripts remain part of the surrounding project.
Verification requires only the Python standard library. There is no file
search outside the named asset directory and the local source files below.
"""
from pathlib import Path
import hashlib
import argparse
import json
import math


HERE=Path(__file__).resolve().parent
SOURCES=('alu_choices.py','processor_study.py','variants.py','signed_rows.py','motion.py',
         'response_basis.py','comparison.py','exhaust.py','cohort.py','dual_word.py',
         'ballot.py','joint_error.py','surrogate.py','potential_cost.py','estimator.py',
         'approx.cpp','rtl_replay.py','remap_controls.py','cpu_receipt.py','freeze_inference.py')
HEADS=('aig','cuts','linear','kernel','statistics','affine','shuffle')
GROUPS=('policy','joint','scramble')
NAMES=HEADS+tuple(name+'-'+str(k) for name in GROUPS for k in (5171,6513,3571))


def require(ok,why):
    if not ok:raise ValueError(why)


def sha(b):return hashlib.sha256(b).hexdigest()


def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'


def inspect(name,b):
    n=int.from_bytes(b[:8],'little')
    require(0<n<1_000_000 and 8+n<len(b),'bad checkpoint header')
    h=json.loads(b[8:8+n])
    cfg=json.loads(h.pop('__metadata__')['trace'])['data']['config']
    require(cfg.get('history') is None and cfg['fit_parents']==160 and cfg['dev_parents']==36,
            'unexpected fitting population')
    require(cfg['shuffle']==name.startswith(('shuffle','scramble')),'label treatment')
    if '-' in name:require(cfg['seed']==int(name.split('-')[-1]),'wrong seed')
    end=0
    for item in sorted(h.values(),key=lambda v:v['data_offsets'][0]):
        a,z=item['data_offsets']
        require(item['dtype']=='F32' and a==end and z-a==4*math.prod(item['shape']),'tensor shape')
        end=z
    require(end+8+n==len(b),'tensor length')
    return dict(bytes=len(b),sha256=sha(b),fit=cfg['fit'],dev=cfg['dev'])


def identify(folder,fixed):
    files={}
    for name in NAMES:
        file=name+'.safetensors'
        files['weights/'+file]=inspect(name,(folder/file).read_bytes())
    require(len({(v['fit'],v['dev']) for v in files.values()})==1,'different training sets')
    table=fixed.read_bytes()
    values=json.loads(table)
    require(values['config']['part']=='fit' and values['start']==160 and values['stop']==192
            and set(values)=={'config','optimizer','policies','signature','start','stop'},'portfolio source')
    files['fixed.json']=dict(bytes=len(table),sha256=sha(table))
    return dict(format=1,source={name:sha((HERE/name).read_bytes()) for name in SOURCES},
       files=files,total_bytes=sum(v['bytes'] for v in files.values()))


def verify(root):
    root=Path(root)
    actual=identify(root/'weights',root/'fixed.json')
    manifest=(root/'manifest.json').read_bytes()
    require(manifest==canonical(actual),'different code or assets')
    files=[p for p in root.rglob('*') if p.is_file()]
    require(all(not p.is_symlink() for p in files) and
           {p.relative_to(root).as_posix() for p in files}==set(actual['files'])|{'manifest.json'},
           'extra files in deployment directory')
    return actual


def install(folder,fixed,out):
    require(not out.exists() or not any(out.iterdir()),'use an empty deployment directory')
    lock=identify(folder,fixed)
    (out/'weights').mkdir(parents=True,exist_ok=True)
    for name,info in lock['files'].items():
        src=fixed if name=='fixed.json' else folder/Path(name).name
        b=src.read_bytes()
        require(sha(b)==info['sha256'],'changed during packaging')
        with (out/name).open('xb') as f:f.write(b)
    with (out/'manifest.json').open('xb') as f:f.write(canonical(lock))
    return verify(out)


def load(root,policy='linear',*,panel=None,auxiliary='keep'):
    """Return a prepared Constructor after validating the deployment."""
    from alu_choices import Constructor
    verify(root)
    return Constructor(policy,Path(root)/'weights',panel=panel,auxiliary=auxiliary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='task',required=True)
    i=sub.add_parser('stage')
    for k in ('weights','fixed','out'):i.add_argument(k,type=Path)
    q=sub.add_parser('verify')
    q.add_argument('out',type=Path)
    a=p.parse_args()
    if a.task=='stage':doc=install(a.weights,a.fixed,a.out)
    else:doc=verify(a.out)
    print('frozen',len(NAMES),'models',doc['total_bytes'],'bytes',sha(canonical(doc)))

