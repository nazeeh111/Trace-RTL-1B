"""Independently count actual training examples before checking the export.

Suffix labels alter only source-zero root targets. They cannot change
routing or the exclusion of off-policy examples with a censored depth.
"""
from fetch_v2 import check,Path,PARAMS
import sqlite3
import struct
import hashlib
import zlib
import json
import argparse
from collections import Counter


def scan(db):
    conn=sqlite3.connect('file:'+str(db.resolve())+'?mode=ro',uri=True)
    results={}
    for fold in ('fit','dev'):
        split=json.loads(conn.execute('select summary from splits where fold=?',(fold,)).fetchone()[0])
        kept=Counter()
        sizes=[0]*PARAMS['experts']
        h=hashlib.sha256()
        query='select stripe,digest,buf from blocks where fold=? order by source,i,stripe'
        for stripe,tag,compressed in conn.execute(query,(fold,)):
            check(hashlib.sha256(compressed).hexdigest()==tag,'block changed')
            h.update(bytes.fromhex(tag))
            buf=memoryview(zlib.decompress(compressed))
            i=0
            while i<len(buf):
                r,n,src,d,t=struct.unpack_from('<HBBbB',buf,i)
                actions=n*(n-1)*5//2
                i+=6+actions*82
                check(0<=r<len(sizes) and r//32==stripe and 2<=n<=12 and 0<=src<=2,'bad routing')
                kept.update(states=1,actions=actions,literals=2*n)
                kept['source'+str(src)]+=1
                if fold=='fit' and src==2 and d<0:
                    kept.update(excluded=1)
                    continue
                sizes[r]+=1
                kept.update(included=1,trained_actions=actions,trained_literals=2*n)
            check(i==len(buf),'damaged stream')
        check(all(kept[k]==split[k] for k in ('states','actions','literals','source0','source1','source2')),
              'incomplete corpus')
        check(sum(sizes)==kept['included'] and kept['excluded']+kept['included']==kept['states'],'inclusion')
        print(fold,dict(kept),flush=True)
        results[fold]=dict(digest=h.hexdigest(),totals=dict(kept),route_counts=sizes,summary=split)
    conn.close()
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('db',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    report=scan(a.db)
    if a.output.is_file():check(json.loads(a.output.read_bytes())==report,'coverage changed')
    else:a.output.write_text(json.dumps(report,sort_keys=True,separators=(',',':'))+'\n')
