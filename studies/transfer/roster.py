"""Check prospective metadata without opening any target RTL."""
from pathlib import Path,PurePosixPath
import hashlib
import re
import json
from collections import Counter

HERE=Path(__file__).resolve().parent
STUDIES=HERE.parent
PIN='d37ede401acb2a837ca576371ff15487cae6de52e7972ecef752ba933cb2fb95'
NAMES={'Apache-2.0','MIT','BSD-2-Clause','BSD-3-Clause','ISC'}


def require(ok,message):
    if not ok:raise ValueError(message)


def verify(path=HERE/'subjects.json'):
    pin=path.read_bytes()
    require(hashlib.sha256(pin).hexdigest()==PIN,'wrong subjects')
    rows=json.loads(pin)
    prior={r['project'].lower() for r in json.loads((STUDIES/'holdout/subjects.json').read_bytes())}
    for k in ['cpu-cases.json','parameter-cases.json','independent/cases.json']:
        prior.update(r['repository'].lower() for r in json.loads((STUDIES/k).read_bytes()))
    prior.update(r.lower() for r in (HERE/'previous.txt').read_text().splitlines())
    projects={}
    used=set()
    numbers=Counter()
    counts=Counter()
    for row in rows:
        project=row['project']
        file=PurePosixPath(row['file'])
        require(re.fullmatch(r'[\w.-]+/[\w.-]+',project) and project.lower() not in prior,'prior project')
        require(file.as_posix()==row['file'] and not file.is_absolute() and '..' not in file.parts and
                file.suffix.lower() in ('.v','.sv') and 0<row['bytes']<=256*1024,'document')
        require(row['license_hint'] in NAMES,'license hint')
        require(re.fullmatch(r'[0-9a-f]{40}',row['commit']),'unfixed revision')
        group=row['group']
        record=projects.setdefault(project.lower(),(len(projects)+1,row['commit'],group))
        require(record[1:]==(row['commit'],group),'mixed origins')
        numbers[project]+=1
        j=numbers[project]
        require(row['id']==f'chip{record[0]:02d}_{j}','entry order')
        require(row['category']==('datapath' if j==1 else 'additional'),'selection order')
        require((project,file) not in used,'repeated source')
        used.add((project,file))
        counts[group,row['category']]+=1
    require(len(projects)==38 and counts=={('processor','datapath'):34,('processor','additional'):31,
            ('lineage','datapath'):3,('lineage','additional'):1,('gpu','datapath'):1,
            ('gpu','additional'):1},'sample sizes')
    return rows


if __name__=='__main__':
    print(PIN,len(verify()),'prospective sources')
