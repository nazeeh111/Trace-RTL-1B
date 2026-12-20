"""Conservative rejection of equivalent two-root specifications.

Each channel encodes rows on which one joint two-bit code is legal.
Complementing or permuting either output permutes the four channels.
Permuting and complementing inputs preserves Hamming weights and the
multiset of per-axis influences. Reject on signature equality, including
collisions between inequivalent relations. Only digests are released.
"""
from pathlib import Path
from functools import lru_cache
import argparse,gzip,hashlib,json,sqlite3

DEFAULT=Path(__file__).with_name('excluded.txt.gz')

@lru_cache(None)
def masks(n):
    if not 1<=n<=12:raise ValueError('arity')
    mask=(1<<(1<<n))-1
    return mask,tuple((1<<j,mask//((1<<(1<<j))+1)) for j in range(n))

def invariant(n,codes):
    mask,axes=masks(n)
    a,b,c,d=codes
    if min(codes)<0 or (a|b|c|d)!=mask:raise ValueError('incomplete relation')
    def features(y):
        return y.bit_count(),tuple(sorted((((y>>shift)^y)&low).bit_count() for shift,low in axes))
    # Include all pairwise intersections. No output orientation is chosen.
    singles=tuple(sorted(map(features,codes)))
    pairs=tuple(sorted(features(y&z) for i,y in enumerate(codes) for z in codes[i+1:]))
    data=repr((n,singles,pairs)).encode('ascii')
    return hashlib.sha256(data).hexdigest()[:24]

def read_index(path=DEFAULT):
    with gzip.open(path,'rt',encoding='ascii') as f:
        return set(s.strip() for s in f)

def build(inputs,out):
    keys=set()
    for source in inputs:
        count=0
        with sqlite3.connect('file:'+str(source)+'?mode=ro',uri=True) as db:
            for body, in db.execute('select body from examples'):
                n,r,_,_=json.loads(body)
                keys.add(invariant(n,r))
                count+=1
        print(source.name,count,len(keys),flush=True)
    text=''.join(k+'\n' for k in sorted(keys)).encode('ascii')
    if out.exists():
        if gzip.decompress(out.read_bytes())!=text:raise ValueError('different index')
    else:out.write_bytes(gzip.compress(text,compresslevel=4,mtime=0))
    if read_index(out)!=keys:raise ValueError('index')
    print('signatures',len(keys),'content',hashlib.sha256(text).hexdigest(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('sources',type=Path,nargs='+')
    p.add_argument('--out',type=Path,default=DEFAULT)
    a=p.parse_args()
    build(a.sources,a.out)
