"""A conditional word language without a global list of allowed operations.

Every operation is a pair of truth tables over data bit A, data bit B and
state S. Renaming S to its complement exchanges the two halves of each
table and complements the next state. Orient each pair canonically. Obtain
new training examples by asking what other operations a successful program
could already implement under a different assignment of its control pins.
"""
from pathlib import Path
from collections import defaultdict,Counter
import sys,json,itertools,random,os,argparse
HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
sys.path.insert(0,str(STUDY/'foundry'))
from choices import (Path,sha,raw,require,np,cpu,boot,resource,gen,torch,digest,Decoder,
            read,restore,signature,pack,normalize,strata)
from curriculum import load as corpus
from capabilities import truth,Spectrum,unpack
from twoport import Program,Instantiated
from workloads import Rule,invert
from seeds import challenge
from fork import Writer
import beam

MAX=32


def code():return sha(Path(__file__).read_bytes()+gen.code().encode())


def reverse_state(pair):
    a,b=pair
    return ((a>>4)|((a&15)<<4),255^((b>>4)|((b&15)<<4)))


def represent(y,n):
    """Canonicalize both state orientations. Stateless uses a separate rule."""
    if n in (0,255) or n&15&~(n>>4):return
    return min((y,n),reverse_state((y,n)))


def additional(key,blocked):
    table=truth(key)
    result=set()
    for item in set(map(int,table)):
        t=represent(item&255,item>>8)
        if t is not None and t not in blocked:result.add(t)
    return sorted(result)


def demand(mask,base):
    return tuple(pair for j,pair in enumerate(base) if (int(mask)>>j)&1)


def orient(book):
    return {name:{challenge(t) for row in bank for t in restore(row)}
            for name,bank in book['parts'].items()}


def partition(book,vocab):
    """Reserve all novel truth pairs and all reserved operation sets."""
    # Only use this to remove data. No target from these sets goes to the writer.
    blocks=orient(book)
    ban=set().union(*blocks.values())
    banned_sets={tuple(sorted({challenge(t) for t in restore(row)}))
               for name in ('selection','transfer') for row in book['parts'][name]}
    require(set(vocab)==blocks['train'],'incompatible training alphabet')
    return ban,banned_sets


def decode_key(tokens):
    r=gen.decode([int(x) for x in tokens if x!=gen.END])
    return pack(r)


def seeds(a):
    d,c=corpus(a.teachers)
    book=read(a.book)
    require(c['book']==sha(raw(book)),'wrong parent bank')
    vocab=tuple(map(tuple,c['modes']))
    banned,mask=partition(book,vocab)
    groups=defaultdict(dict)
    reserved=set()
    # Preserve each original selector task before taking program variants.
    for m,fold,arm,rank,ref,fee in d['requests'].tolist():
        if fold:
            reserved.add(m)
            continue
        if arm!=1:continue
        q=demand(m,vocab)
        require(q not in mask,'reserved parent')
        groups[m][ref]=(fee,rank)
    require(not set(groups)&reserved,'overlap')
    candidate=set().union(*(set(r) for r in groups.values()))
    inventory={}
    for idx in sorted(candidate):
        key=decode_key(d['x'][idx])
        x=unpack(key)
        unknown=additional(key,banned)
        inventory[idx]=(key,unknown)
    masses=Counter(v for _,h in inventory.values() for v in h)
    print('orphans',len(inventory),len(masses),sum(bool(h) for _,h in inventory.values()),
          sum(masses.values()),len(groups),flush=True)
    return d,c,vocab,groups,inventory,banned,mask


def inspect(a):
    boot()
    t=cpu()
    d,c,vocab,g,inventory,ban,mask=seeds(a)
    novel=Counter(u for k,forms in inventory.values() for u in forms)
    print('coverage',sum(any(inventory[idx][1] for idx in v) for v in g.values()),
          len(g),len(ban),len(mask),len(vocab))
    print('frequency quartiles',np.percentile(list(novel.values()) or [0],[0,25,50,75,100]))
    print('cost',round(cpu()-t,4),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('teachers','book'):p.add_argument(k,type=Path)
    inspect(p.parse_args())
