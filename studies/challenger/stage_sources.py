"""Pin the project source dependencies of the frozen ALU proposal API.

Prepare a separate, source-only checkout. stage copies the pinned models,
their table and manifest too, but no generated native libraries, datasets,
measurement ledgers or prior proposals. Native dependencies are rebuilt in
the checkout. The lock supplements the existing immutable deployment.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
LOCK=HERE/'allowlist.json'
DEPLOYMENT='2c0c6ff03c0fae093cb4748b6a815b506d159a090c974bf0c0e99edcba662ac1'
LIBERTY='8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1'
SUFFIXES={'.py','.h','.cpp','.cc','.c','.hpp'}
BUILD=('studies/arrival/Makefile','studies/arrival/path.cpp',
       'studies/tiles/Makefile','studies/tiles/basis.cpp',
       'studies/challenger/Makefile','studies/challenger/approx.cpp','studies/challenger/basis_control.py')


def require(ok,msg):
    if not ok:raise ValueError(msg)


def sha(data):return hashlib.sha256(data).hexdigest()


def raw(record):return json.dumps(record,sort_keys=True,separators=(',',':')).encode()+b'\n'


def file_at(base,key):
    f=Path(key)
    require(not f.is_absolute() and '..' not in f.parts and 'holdout' not in f.parts,'path')
    path=base/f
    require(path.resolve().is_relative_to(base.resolve()) and not path.is_symlink(),'indirect path')
    return path


def source(project,key):
    f=file_at(project,key)
    require(f.suffix in SUFFIXES or f.name=='Makefile','expected source code')
    return f


def assets(folder):
    from freeze_inference import verify
    manifest=folder/'manifest.json'
    require(sha(manifest.read_bytes())==DEPLOYMENT,'unexpected inference assets')
    doc=verify(folder)
    return dict({'manifest.json':DEPLOYMENT},**{k:v['sha256'] for k,v in doc['files'].items()})


def identify(files,folder):
    code={k:sha(source(PROJECT,k).read_bytes()) for k in sorted(files)}
    return dict(version=1,source=code,assets=assets(folder),liberty=LIBERTY)


def verify(folder,lock=LOCK):
    doc=json.loads(lock.read_bytes())
    require(raw(identify(doc['source'],folder))==lock.read_bytes(),'source or asset mismatch')
    return doc


def stage(folder,out,lock=LOCK):
    doc=verify(folder,lock)
    require(not out.exists(),'use a fresh checkout')
    for root,target,name in ((PROJECT,out,'source'),(folder,out/'inference','assets')):
        for key,digest in doc[name].items():
            b=file_at(root,key).read_bytes()
            require(sha(b)==digest,'concurrent change')
            q=file_at(target,key)
            q.parent.mkdir(parents=True,exist_ok=True)
            with q.open('xb') as f:f.write(b)
    with (out/'studies'/'challenger'/LOCK.name).open('xb') as f:f.write(lock.read_bytes())
    return doc


def trace(folder,source_rtl,output):
    """Development maintenance only. Rebuild on a known canonical example."""
    require(not output.exists(),'never overwrite an existing lock')
    opened=set(BUILD)
    opened.add(Path(__file__).resolve().relative_to(PROJECT).as_posix())
    def audit(event,args):
        if event=='ctypes.dlopen' and isinstance(args[0],str):
            f=Path(os.path.abspath(args[0]))
            if f.is_relative_to(PROJECT):
                name=f.relative_to(PROJECT).as_posix()
                require('holdout' not in f.parts,'excluded native library')
                opened.add(f.with_name('Makefile').relative_to(PROJECT).as_posix())
                print('native dependency',name,flush=True)
            return
        if event!='open' or not isinstance(args[0],str):return
        f=Path(os.path.abspath(args[0]))
        if not f.is_relative_to(PROJECT):return
        if f.suffix=='.pyc':
            try:f=Path(importlib.util.source_from_cache(str(f)))
            except ValueError:return
        if f.suffix in SUFFIXES:
            key=f.relative_to(PROJECT).as_posix()
            require('holdout' not in f.parts,'excluded location')
            if f.is_file():opened.add(key)
        elif f.suffix in ('.json','.gz','.pt','.bin','.safetensors','.sqlite'):
            require(f.is_relative_to(folder),'dataset dependency')
    sys.addaudithook(audit)
    from freeze_inference import load
    from alu_choices import library,Site,processor,torch
    torch.set_num_threads(1)
    lib=library()
    rec,taps,proof=processor(source_rtl.read_bytes())
    site=Site.recovered(rec,taps)
    chooser=load(folder,'policy')
    results=chooser.submit(site,lib,normalizations=proof.get('rewrites',0))
    require(len(results)==3 and all(text for text,tr in results),'example generation')
    print('proposal hashes',*[tr['rtl'] for text,tr in results])
    for mod in tuple(sys.modules.values()):
        name=getattr(mod,'__file__',None)
        if not isinstance(name,str):continue
        f=Path(os.path.abspath(name))
        # Some frameworks set relative, synthetic __file__ names that do
        # not exist in the project. Include only actual project files.
        if f.suffix=='.py' and f.is_relative_to(PROJECT) and f.is_file():
            opened.add(f.relative_to(PROJECT).as_posix())
    doc=identify(opened.copy(),folder)
    with output.open('xb') as f:f.write(raw(doc))
    return doc


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='task',required=True)
    for action in ('stage','verify','trace'):
        q=sub.add_parser(action)
        q.add_argument('assets',type=Path)
        if action!='trace':q.add_argument('--lock',type=Path,default=LOCK)
        if action=='trace':q.add_argument('example',type=Path)
        if action!='verify':q.add_argument('out',type=Path)
    a=p.parse_args()
    root=a.assets.resolve()
    if a.task=='stage':doc=stage(root,a.out,a.lock)
    elif a.task=='trace':doc=trace(root,a.example,a.out)
    else:doc=verify(root,a.lock)
    print('source files',len(doc['source']),'assets',len(doc['assets']),'sha256',sha(raw(doc)))

