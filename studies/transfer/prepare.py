"""Rebuild the public file layout for all registered interventions.

This only arranges local, released weights. It never opens candidate RTL.
It creates directory links to the larger expert stores, so retain the
installation in place. Create the output in a new, private scratch folder.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent


def check(value,message):
    if not value:raise ValueError(message)


def body(path):
    with path.open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


def make(out):
    from importlib.util import module_from_spec,spec_from_file_location
    item=spec_from_file_location('registry',STUDY/'foundry/registry.py')
    module=module_from_spec(item)
    sys.modules[item.name]=module
    item.loader.exec_module(module)
    plans=json.loads((HERE/'frozen.json').read_bytes())
    out.mkdir(parents=True,exist_ok=False)
    used=set()
    # Every device-executable writer refers to the same content in the
    # source checkout and a portable training directory.
    for arm,entries in plans.items():
        if not arm.startswith('cell_'):continue
        choice=entries[0]['extension']
        config=module.catalogue()[arm[5:]]
        for k,rel in [('store',config.model),('estimate',config.estimate)]:
            if not rel:continue
            primary=STUDY/'foundry/results'/rel
            expected=choice['measurements'][k]
            check(primary.resolve()==primary and body(primary)==expected,'changed '+rel)
            f=out/rel
            check(f.resolve().is_relative_to(out.resolve()),'invalid writer asset')
            if rel not in used:
                f.parent.mkdir(parents=True,exist_ok=True)
                with f.open('xb') as dst:dst.write(primary.read_bytes())
                used.add(rel)
            check(body(f)==expected,'copy failed')
    for name,src in [('outcomes','outcomes/results'),('forest/crit85','forest/results/crit85'),
                     ('liveness/common56/policy','liveness/results/v3/policy'),
                     ('experts/v2/policy','expert/results/sparse2/policy')]:
        d=out/name
        where=STUDY/src
        check(where.is_dir(),'missing model data in '+src)
        d.parent.mkdir(exist_ok=True,parents=True)
        d.symlink_to(where.resolve(),target_is_directory=True)
    base=STUDY/'challenger'
    panel=out/'challenger/inference'
    subprocess.run([sys.executable,str(base/'freeze_inference.py'),'stage',
                  str(base/'results/weights'),str(base/'results/fixed.json'),str(panel)],check=True)
    for rel,expect in json.loads((base/'allowlist.json').read_bytes())['assets'].items():
        check(body(panel/rel)==expect,'panel data '+rel)
    print('staged',len(used),'distinct cell assets and the independent control weights')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    make(p.parse_args().out)
