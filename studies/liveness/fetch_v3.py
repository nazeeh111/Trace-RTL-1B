"""Install or verify V3 without executing or unpickling model files.

The public index pins all 38 groups. The reporting package additionally
pins the source of the earlier expert initialization and the exact set of
updated paths. An inherited path remains part of the inference network.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import re

HERE=Path(__file__).resolve().parent
ROOT=HERE/'results'/'v3'
TAG='trace-sparse-v3'
REPO='nazeeh111/Trace-RTL-1B'
PARAMS=dict(experts=1216,per_expert=822400,shared=486606,active=1309006,
            trainable=1000038400,total=1000525006)
BASE='dadc8b794627955e872513d7e9f51dfc2ce68d1325876f3c7908390e3013ed7d'
MODEL='8a9604d5eaaf0affbb2d86981c2a1242a41ff3886372aecec47a765ab1bb83f5'
PARENT='6d570a5463722513b061ee33f2e1c7858b59f95b0ca89f21d9680637a5a9f549'


def require(ok,why):
    if not ok:raise ValueError(why)


def digest(path):
    require(path.is_file() and not path.is_symlink(),'expected a regular file')
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def header(path):
    with path.open('rb') as f:
        size=int.from_bytes(f.read(8),'little')
        require(0<size<1<<20,'metadata length')
        return json.loads(json.loads(f.read(size))['__metadata__']['trace'])


def index(folder,name='policy'):
    require(name=='policy','unknown model')
    cover=json.loads((folder/'coverage.json').read_bytes())
    path=folder/'policy.safetensors'
    require(cover['index']==MODEL==digest(path) and digest(folder/'base.safetensors')==BASE,'model identity')
    doc=header(path)
    cfg=doc['config']
    require(doc['kind']=='conditional-liveness-v1' and doc['parameters']==PARAMS and
       doc['code']==cfg['code'] and cfg==cover['config'] and
       cfg['base']==doc['base']==BASE and cfg['prior']==PARENT and
       not cfg['trial'] and cfg['epochs']==3,'wrong training run')
    counts=doc['summary']['counts']
    require({k:v for k,v in cover['counts'].items() if k not in ('cpu','wall')}==counts and
       counts['trained']+counts['inherited']==1216 and counts['trained']>0 and
       counts['changed']>0 and counts['rows']==181342 and
       cover['before']['states']==cover['after']['states']==12877,'coverage mismatch')
    files={}
    for i,part in enumerate(doc['shards']):
        require((part['lo'],part['hi'])==(32*i,32*(i+1)) and
                re.fullmatch('[a-f0-9]{64}',part['sha']),'incorrect range or checksum')
        files[f'experts-{i:04}.safetensors']=part['sha']
    require(len(files)==len(set(files.values()))==38,'incomplete model')
    return files


def install(directory=ROOT,*,source='hf',local=None,check=False):
    require(source in ('hf','github'),'unknown source')
    spec=importlib.util.spec_from_file_location('expert_download',HERE.parents[1]/'forge/weights/fetch.py')
    impl=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl)
    impl.index=index
    impl.GH='https://github.com/'+REPO+'/releases/download/'+TAG+'/'
    impl.HF='https://huggingface.co/'+REPO+'/resolve/main/studies/liveness/results/v3/'
    return impl.install(directory,name='policy',source=source,local=local,check=check)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',choices=['hf','github'],default='hf')
    p.add_argument('--local',type=Path)
    p.add_argument('--check',action='store_true')
    print(len(install(**vars(p.parse_args()))),'verified V3 shards')
