"""Install or fully verify the released support-conditioned expert tensors.

Only the public checkpoint index in this release defines the expected
filenames, sizes and hashes. No Torch import, cache or login is required.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import re

HERE=Path(__file__).resolve().parent
ROOT=HERE/'results'/'sparse2'
TAG='trace-sparse-v2'
REPO='nazeeh111/Trace-RTL-1B'
PARAMS=dict(experts=1216,per_expert=822400,shared=471489,active=1293889,
            trainable=1000038400,total=1000509889)


def check(ok,message):
    if not ok:raise ValueError(message)


def digest(path):
    check(path.is_file() and not path.is_symlink(),'expected a regular file')
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def metadata(path):
    check(path.is_file() and not path.is_symlink(),'missing index')
    with path.open('rb') as f:
        n=int.from_bytes(f.read(8),'little')
        check(0<n<1<<20,'header size')
        return json.loads(json.loads(f.read(n))['__metadata__']['trace'])


def index(folder,name='policy'):
    file=folder/(name+'.safetensors')
    check(name=='policy','unknown policy')
    r=json.loads((folder/'report.json').read_bytes())
    t=metadata(file)
    check(t['kind']=='signed-support-conditional-v1' and r['index']==digest(file)
        and r['parameters']==t['parameters']==PARAMS,'wrong policy')
    cfg=t['config']
    check(r['config']==cfg and not cfg['trial'] and not cfg['limit'] and cfg['take']==32 and
          cfg['dataset']['strength']==1 and cfg['epochs']==2 and
          cfg['dataset']['fit']['states']==528015,'partial run')
    check(digest(folder/'base.safetensors')==t['base']==cfg['base'],'wrong base')
    check(t['shards']==r['shards'] and len(t['shards'])==38,'missing shard')
    files={}
    for i,part in enumerate(t['shards']):
        check(part['lo']==32*i and part['hi']==32*(i+1) and re.fullmatch('[0-9a-f]{64}',part['sha']),
              'index range or hash')
        files[f'experts-{i:04}.safetensors']=part['sha']
    check(len(set(files.values()))==38,'duplicate shard')
    return files


def install(directory=ROOT,*,source='hf',local=None,check=False):
    # The V1 downloader already validates storage, sizes, hashes, temporary
    # download ownership and existing destinations. Customize a private copy.
    spec=importlib.util.spec_from_file_location('v2_download',HERE.parents[1]/'forge/weights/fetch.py')
    impl=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl)
    impl.index=index
    impl.GH='https://github.com/'+REPO+'/releases/download/'+TAG+'/'
    impl.HF='https://huggingface.co/'+REPO+'/resolve/main/studies/expert/results/sparse2/'
    if source not in ('hf','github'):raise ValueError('source')
    return impl.install(directory,name='policy',source=source,local=local,check=check)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',choices=['hf','github'],default='hf')
    p.add_argument('--local',type=Path)
    p.add_argument('--check',action='store_true')
    print(len(install(**vars(p.parse_args()))),'verified expert shards')
