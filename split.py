"""Split audited source records before expansion. One JSON line per source.
Fields: repo, family, path, sha256, license. Use canonical upstream repo IDs.
"""
import hashlib,json,sys
from pathlib import Path

def partition(rows):
    parent={}
    def find(x):
        parent.setdefault(x,x)
        while x!=parent[x]:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    for row in rows:
        if row['license'] not in {'MIT','Apache-2.0','BSD-2-Clause','BSD-3-Clause','ISC'}:
            raise ValueError('unreviewed license')
        keys=[(k,row[k].strip()) for k in ['repo','family','sha256']]
        if not all(v for k,v in keys): raise ValueError('missing provenance')
        if hashlib.sha256(Path(row['path']).read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError('source changed')
        roots=[find(k) for k in keys]
        for r in roots: parent[r]=min(roots)
    unique={}
    for row in sorted(rows,key=lambda r:(r['repo'],r['path'])):
        root=find(('sha256',row['sha256']))
        bucket=int(hashlib.sha256(repr(root).encode()).hexdigest(),16)%10
        fold='test' if bucket==0 else 'validation' if bucket==1 else 'train'
        unique.setdefault(row['sha256'],dict(row,split=fold))
    return list(unique.values())

if __name__=='__main__':
    for row in partition([json.loads(line) for line in sys.stdin]):
        print(json.dumps(row,sort_keys=True))
