"""Stage a clean snapshot of trained research exports without local caches."""
import argparse,hashlib,subprocess,sys
import importlib.util
from pathlib import Path
def stage(out,experts=None,second=None,third=None,fourth=None):
    root=Path(__file__).resolve().parent
    out.mkdir(parents=True,exist_ok=False)
    names=subprocess.check_output(['git','ls-tree','--name-only','-r','-z','HEAD'],cwd=root).decode().strip('\0').split('\0')
    for name in names:
        if name.endswith(('.pt','.log','.mp4')) or name.startswith('results/comparator8/'):continue
        b=subprocess.check_output(['git','show','HEAD:'+name],cwd=root)
        if name=='.gitignore':
            # Keep local inference downloads out of Git. The same files
            # form the public model payload on the Hub.
            b=b.replace(b'studies/outcomes/results/*/experts-*.safetensors\n',b'')
        if name=='README.md':
            b=b'''---
license: mit
tags:
- verilog
- logic-synthesis
- experimental
- quantized
---
'''+b.replace(b'](parity/walkthrough.mp4)',b'](https://github.com/nazeeh111/Trace-RTL-1B/blob/main/parity/walkthrough.mp4)').replace(b'](demo.mp4)',b'](https://github.com/nazeeh111/Trace-RTL-1B/blob/main/demo.mp4)')
            b=b.replace(b'](cover/walkthrough.mp4)',b'](https://github.com/nazeeh111/Trace-RTL-1B/blob/main/cover/walkthrough.mp4)')
            b=b.split(b'## Earlier CPU experiments')[0]+b'Full logs, earlier experiments, prerequisites and releases are on [GitHub](https://github.com/nazeeh111/Trace-RTL-1B). Use the full Git checkout to reproduce all experiments.\n\n'+subprocess.check_output(['git','show','HEAD:parity/README.md'],cwd=root)
        dest=out/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(b)
    dst=out/'forge/weights'
    if (dst/'switch-1b.safetensors').is_file():
        if experts is None:raise ValueError('provide --experts with the verified shard directory')
        spec=importlib.util.spec_from_file_location('verified_shards',root/'forge/weights/fetch.py')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # Never alter inode metadata on shards that may be in use by
        # an integrity-checking inference process.
        module.install(dst,local=experts)
    elif experts is not None:raise ValueError('missing committed model index')
    dst=out/'studies/expert/results/sparse2'
    if (dst/'policy.safetensors').is_file():
        if second is None:raise ValueError('provide --second with the verified V2 shard directory')
        spec=importlib.util.spec_from_file_location('second_shards',root/'studies/expert/fetch_v2.py')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.install(dst,local=second)
    elif second is not None:raise ValueError('missing committed V2 index')
    dst=out/'studies/liveness/results/v3'
    if (dst/'policy.safetensors').is_file():
        if third is None:raise ValueError('provide --third with the verified V3 shard directory')
        spec=importlib.util.spec_from_file_location('third_shards',root/'studies/liveness/fetch_v3.py')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.install(dst,local=third)
    elif third is not None:raise ValueError('missing committed V3 index')
    dst=out/'studies/outcomes/results'
    if (dst/'archives.json').is_file():
        if fourth is None:raise ValueError('provide --fourth with the verified V4 update directories')
        spec=importlib.util.spec_from_file_location('fourth_shards',root/'studies/outcomes/fetch_v4.py')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for arm in module.TREATMENTS:module.install(dst,arm,local=fourth)
    elif fourth is not None:raise ValueError('missing committed V4 archive metadata')
    files=sorted(p for p in out.rglob('*') if p.is_file())
    (out/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(out))+'\n' for p in files))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--experts',type=Path)
    p.add_argument('--second',type=Path)
    p.add_argument('--third',type=Path)
    p.add_argument('--fourth',type=Path)
    stage(**vars(p.parse_args()))
