"""Rebuild every measured program in the public steering study.

Keep only decisions, opaque mapped-netlist digests and measured scalar
outcomes in the compressed training ledger. Restore features exclusively
by replay. Optional remapping invokes the external implementation tools.
"""
from sequence_data import (open_sequence,open_db,dump,read,restore,fetch,sha,raw,check,Path,
                           emit,verify,graph_profile,path,zlib,cpu,Counter,argparse)
from tablegen import write
from collect_bus import execute
from hashlib import sha256
import math

HOME=Path(__file__).resolve().parent/'results'
LIMITS={'train':840,'selection':140}


def pack(book,path):
    db,meta=open_sequence(path,book)
    parts={}
    for split,limit in LIMITS.items():
        grouped=[]
        for r in book['parts'][split][:limit]:
            entry=fetch(db,r)
            rows=[[q['plan'],q['graph'],q['mapped']] for q in entry['rows']]
            grouped.append([r['hash'],entry['inputs'],rows,sha(raw(entry))])
        parts[split]=grouped
    return dict(config=meta,parts=parts)


def rebuild(t,rows,measure):
    seen={}
    result=[]
    plans={}
    for j,(plan,h,triple) in enumerate(rows):
        g=verify(t,emit(t,plan))
        check(h==sha(g.binary()) and seen.setdefault(h,triple)==triple,'implementation identity')
        price,slack,net=triple
        check(price>0 and math.isfinite(price) and -100<slack<=2 and len(net)==64,'price')
        features=path(t,plan).astype('<f4')
        result.append(dict(plan=plan,graph=h,mapped=triple,features=graph_profile(g),
                           states=zlib.compress(features.tobytes(),3).hex()))
        plans[j]=plan
    if measure:
        fresh=execute(t,plans)
        for j,v in enumerate(result):
            check(list(fresh['impl'][j]['mapped'])==v['mapped'],'remap mismatch')
    return result


def run(a):
    book=read(HOME/'manifest.json.gz')
    dest=HOME/'measured.json.gz'
    if a.build:
        check(not dest.exists(),'refusing to overwrite the release')
        write(dest,pack(book,a.build))
        if not a.out:return
    bundle=read(dest)
    reference=read(HOME/'rollcost29/report.json')['config']
    check(bundle['config']==reference['teacher'],'wrong sources')
    db=open_db(a.out,bundle['config']) if a.out else None
    stats=Counter()
    start=cpu()
    for split,n in LIMITS.items():
        digest=sha256()
        for j,(rec,entry) in enumerate(zip(book['parts'][split][:n],bundle['parts'][split],strict=True)):
            name,inputs,plans,key=entry
            check(rec['hash']==name,'changed parent')
            item=fetch(db,rec) if db else None
            if item is None or a.remap:
                table=restore(rec)
                rows=rebuild(table,plans,a.remap)
                item=dict(record=rec,inputs=inputs,rows=rows)
                check(key==sha(raw(item)),'reconstruction')
                if db:
                    with db:db.execute('insert or ignore into trials values(?,?,?,?)',
                                       (name,split,j,dump(item)))
            check(key==sha(raw(item)),'interrupted replay')
            digest.update(raw(item))
            stats.update(parents=1,programs=len(plans),graphs=len({h for p,h,r in plans}),
                         late=sum(y[1]<0 for p,h,y in plans))
            if j%80==0:print(split,j,dict(stats),round(cpu()-start,2),flush=True)
        split_id='train' if split=='train' else 'dev'
        check(digest.hexdigest()==reference[split_id]['identity'],'split identity')
    check(stats==Counter(parents=980,programs=13296,graphs=12893,late=41),'totals')
    if db:db.close()
    print('replayed',dict(stats),cpu()-start)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--remap',action='store_true')
    run(p.parse_args())
