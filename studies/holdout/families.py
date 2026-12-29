"""Conservative operation-family checks beyond exact source and AIG matching.

For each recovered bus, drop repeated opcodes and
operand names. Simulate each recovered recurrence at width four and use
the existing exchange-invariant tag. An operation such as addition alone
is not a duplicate. Compare sets of operations, including the directions
and fill semantics of variable shifts. Also test the arithmetic and logic
projection after ignoring flags on other buses, operand routing, variable
shifts, extensions and auxiliary functions. This can reject unrelated
blocks and can miss other decompositions. Never use it as equivalence.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
STUDIES=HERE.parent
sys.path.insert(0,str(STUDIES/'interleave'))
from splice_bus import (raw,sha,require,read,Path,json,cpu,time,Counter,argparse,code as algorithms)
from adapt_word import (discover,module,code as recovery)
from workloads import identity,load
from qualification import save
import gc


def code():return sha(Path(__file__).read_bytes()+(recovery()+algorithms()).encode())


def key(operations,motions):
    return sha(raw([operations,sorted(set(motions))]))


def training():
    seen={}
    first=load(STUDIES/'invent/parents46.json.gz')
    second=read(STUDIES/'microcode/banks52.json.gz')
    for label,bank in [('relations',first),('instructions',second)]:
        for fold,rows in bank['parts'].items():
            for i,row in enumerate(rows):
                name=label+'/'+fold+'/'+str(i)
                sig=key(row['tag'],[])
                require(sig not in seen,'synthetic overlap')
                seen[sig]=name
                if label=='instructions':
                    seen[key(row['tag'],[(0,'zero'),(1,'zero'),(1,'sign')])]='interleaved/'+name
    return seen


def relation(rec):
    s=rec.subject
    t=s.primary
    c=t.word.c
    if (len(c.operands)!=2 or len(c.result)!=len(s.g.out) or any(rec.tails) or
        any(t.high) or any(t.narrow) or any(z.shift or z.gate!=1 for z in s.modes)):
        return
    # A per-opcode operand swap could change the repertoire. Limit this
    # conservative check to uniform input bindings, including unused pins.
    if any(len(set(v))!=1 for v in rec.keys) or rec.keys[0][0]==rec.keys[1][0]:return
    motions=[(row.move.direction,row.move.method) for row in t.rows if row.move]
    values=[q.rule for q,row in zip(s.modes,t.rows,strict=True) if not row.move]
    if not values:return
    return key(identity(values),motions)


def profile(src,top):
    try:
        name,mod=module(src)
        require(top==name,'wrong source')
        labels=set()
        for rec,_ in discover(name,mod):
            s=rec.subject
            # A projected overlap is grounds to exclude, even when the
            # whole operators need not agree. Keep all bits and
            # opcodes in the actual equivalence and timing experiments.
            arithmetic=[q.rule for q,row in zip(s.modes,s.primary.rows,strict=True) if not row.move]
            if arithmetic and any(t.transition for t in arithmetic):
                labels.add(key(identity(arithmetic),[]))
            sig=relation(rec)
            if sig:labels.add(sig)
        return sorted(labels)
    except (ValueError,ArithmeticError,StopIteration,RecursionError):
        return []


def group(root,manifest,work):
    for r in json.loads(manifest.read_bytes()):
        ident=r['id']
        src=(root/r['file']).read_bytes()
        require(sha(src)==r['sha256'],'source hash')
        dest=work/(ident+'.json')
        if not dest.exists():
            t=cpu()
            labels=profile(src,r['top'])
            save(dest,dict(version=code(),input=r['sha256'],labels=labels,cpu=cpu()-t))
            gc.collect()
        record=json.loads(dest.read_bytes())
        require(record['version']==code() and record['input']==r['sha256'],'stale checkpoint')
        print(ident,len(record['labels']),round(record['cpu'],3),flush=True)
        yield ident,record['labels']


def build(a):
    roots=[(a.cpu,STUDIES/'cpu-cases.json'),(a.parameters,STUDIES/'parameter-cases.json'),
           (a.previous,STUDIES/'independent/cases.json')]
    known=training()
    by={}
    for root,manifest in roots:
        for ident,labels in group(root,manifest,a.out/'screen'):
            require(ident not in by,'identifier collision')
            by[ident]=labels
    save(a.out/'previous.json',dict(version=code(),training=sha(raw(known)),prior=by))
    print('done',len(known),len(by),sum(map(bool,by.values())),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cpu','parameters','previous','out'):p.add_argument(k,type=Path)
    build(p.parse_args())

