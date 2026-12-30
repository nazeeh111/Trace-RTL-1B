"""Verify the supplemental processor roster without reading a target file."""
from pathlib import Path,PurePosixPath
from collections import Counter
import hashlib,json,re

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
PIN='3fe404fe6748c58858fc40cd2b90c21dc3bdea4e6bee3b33b4dfb9ff1bd808ee'
NAMES={'MIT','BSD-3-Clause','BSD-2-Clause','Apache-2.0','ISC'}


def check(ok,message):
    if not ok:raise ValueError(message)


def prior():
    old=set((STUDY/'transfer/previous.txt').read_text().splitlines())
    for name in ('holdout/subjects','transfer/subjects','independent/cases','parameter-cases','cpu-cases'):
        for d in json.loads((STUDY/(name+'.json')).read_bytes()):
            old.add(d.get('project',d.get('repository')))
    return sorted({n.lower() for n in old})


def verify():
    b=(HERE/'subjects.json').read_bytes()
    check(hashlib.sha256(b).hexdigest()==PIN,'changed roster')
    data=json.loads(b)
    old=prior()
    owners={n.split('/')[0] for n in old}
    records={}
    seen=set()
    counts=Counter()
    for x in data:
        name=x['project']
        key=name.lower()
        f=PurePosixPath(x['file'])
        check(re.fullmatch(r'[\w.-]+/[\w.-]+',name) and key not in old and
              key.split('/')[0] not in owners,'prior project or owner')
        check(f.as_posix()==x['file'] and not f.is_absolute() and '..' not in f.parts and
              f.suffix in ('.v','.sv') and 0<x['bytes']<262144 and (key,f) not in seen,'source')
        seen.add((key,f))
        check(re.fullmatch('[0-9a-f]{40}',x['commit']) and x['license_hint'] in NAMES,'metadata')
        j,sha=records.setdefault(key,(len(records)+1,x['commit']))
        counts[key]+=1
        check(x['commit']==sha and x['id']=='trail%02d_%d'%(j,counts[key]) and
              x['category']==('datapath' if counts[key]==1 else 'additional') and
              x['group']=='processor','identity')
    check(len(data)==39 and len(records)==18 and list(records)==sorted(records) and
          len(set(v.split('/')[0] for v in records))==len(records),'incomplete selection')
    return data


if __name__=='__main__':
    rows=verify()
    print(PIN,len(prior()),dict(Counter(r['category'] for r in rows)),sum(r['bytes'] for r in rows))
