"""Reconstruct the original reference-free, unspecialized public test lists.

Run after freezing. Never read solution variants. The historical byte
hash list pins the two earlier public benchmark screens. This script
does not grant any input access to the trusted normalization path.
"""
from pathlib import Path
from lock import REPO,digest,verify
from proof import write
import argparse,re,json

def top_name(source):
    # The optimizer checks syntax and calls hierarchy -check. An absent
    # or ambiguous name leaves the design in the table and cannot cause a
    # multi-module design to be optimized through a convenient submodule.
    text=re.sub(rb'//[^\r\n]*|/\*.*?\*/',b' ',source,flags=re.S)
    names=re.findall(rb'\bmodule\s+([A-Za-z_]\w*)\b',text)
    return names[0].decode('ascii') if len(names)==1 else 'unresolved_top'

def index(base):
    rows=json.loads((REPO/'results/external.json').read_bytes())
    keys=set();counts={}
    cases=[]
    for row in rows:
        group=row['group']
        stem=Path(row['file']).stem
        if not stem or Path(row['file']).name!=row['file']:raise ValueError('expected a file name')
        if group=='RTL-OPT':
            folder=Path('rtl-opt',stem)
            key='rtlopt'
            if stem.endswith('_ref'):raise ValueError('solution excluded')
        elif group=='yosys-simple':
            folder=Path('yosys-simple')
            key='simple'
        else:raise ValueError('public group')
        source=base/folder/row['file']
        raw=source.read_bytes()
        sig=digest(raw)
        if sig!=row['sha256']:raise ValueError('source drift '+row['file'])
        counts[key]=counts.get(key,0)+1
        name=key+'-%03d'%counts[key]
        cases.append(dict(group=group,id=name,repository=group,family=stem,
                          top=top_name(raw),benchmark=False,sha256=sig,
                          file=str(folder/row['file']),duplicate=sig in keys))
        keys.add(sig)
    if counts!={'rtlopt':40,'simple':86}:raise ValueError('changed roster')
    return cases

def copy(raw,rtl,yosys,output):
    if not output.is_dir():raise ValueError('create a fresh staging directory')
    for item in raw:
        name=item['file']
        if Path(name).name!=name:raise ValueError('unsafe name')
        if item['group']=='RTL-OPT':
            path=Path(Path(name).stem)/name
            if path.parent.name.endswith('_ref'):raise ValueError('reference')
            src=rtl/path
            dst=output/'rtl-opt'/path
        elif item['group']=='yosys-simple':
            src=yosys/name
            dst=output/'yosys-simple'/name
        else:raise ValueError('group')
        data=src.read_bytes()
        if digest(data)!=item['sha256']:raise ValueError('benchmark revision '+name)
        dst.parent.mkdir(exist_ok=True,parents=True)
        with dst.open('xb') as f:f.write(data)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('rtl_opt','simple','output'):p.add_argument(n,type=Path)
    a=p.parse_args()
    seal=verify()
    a.output.mkdir(parents=True,exist_ok=False)
    copy(json.loads((REPO/'results/external.json').read_bytes()),a.rtl_opt,a.simple,a.output)
    rows=index(a.output)
    write(a.output/'cases.json',rows)
    print(seal['identity'],len(rows),'public sources,',sum(x['duplicate'] for x in rows),'byte duplicates')
