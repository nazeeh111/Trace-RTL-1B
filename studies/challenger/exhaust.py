"""Exhaustive fixed-policy baseline and dense development panels.

Every graph from every constructor in the original panel gets measured
on these disjoint fitting parents. Exhaustively enumerate all 34,220
possible triples (including aliases). In a second control choose the
best triple separately per width. Both tables stay fixed across future
designs. This script never accepts transfer inputs.
"""
from cohort import (Field,Site,Path,sha,raw,require,read,parents,cpu,resource,time,
    json,Counter,np,torch,argparse,library,outcome,stamp,db_open,save,zlib,gc,
    CAP,recipes,code as compiler)
from itertools import combinations
import math


def code():return sha(Path(__file__).read_bytes()+compiler().encode())


# This version finished all 32 source panels before a removed NumPy
# row_stack alias failed in postprocessing. A read-only resume can reuse
# that complete capture, and reports the capture and optimizer separately.
ORIGINAL_CAPTURE='9263114d81982dd8d1f79ff818a09c2bf45ff00f531d274cad71a79fd31f5a62'


def reference(field):
    h=next(h for p,h in field.history if p==dict(cell='static',tree='bk'))
    return h


def case(i,r,lib):
    start=cpu()
    d=Field(Site.synthetic(r),lib).explore()
    proof=dict(d.check(list(d.graph)))
    ts=cpu()
    metrics=outcome(d.graph)
    require(set(metrics)==set(d.graph)==proof.keys() and all('area' in v for v in metrics.values()),
            'incomplete maps')
    item=dict(i=i,parent=r['digest'],family=r['family'],width=r['width'],
              reference=reference(d),panel=d.seal(),history=[h for p,h in d.history],
              plans=d.plan,proof=proof,metrics=metrics,chosen=list(d.graph),generation=ts-start,cpu=cpu()-start)
    return item,d.graph


def distances(x):
    base=x['metrics'][x['reference']]
    def gain(v):
        if base['slack']<0 or v['slack']<0:return 0.
        return max(0.,100*(1.-v['area']/base['area']))
    return [gain(x['metrics'][h]) for h in x['history']]


def optimize(data):
    scores=np.asarray([distances(x) for x in data])
    width=np.array([x['width'] for x in data])
    choices=np.asarray(list(combinations(range(CAP),3)))
    require(choices.shape==(math.comb(CAP,3),3),'missing triples')
    # Avoid materializing the full design x triplet x slot array at once.
    best=np.vstack([np.max(row[choices],axis=1) for row in scores])
    def table(sel):
        avg=best[sel].mean(0)
        which=int(avg.argmax())
        cards=list(choices[which].tolist())
        cards.sort(key=lambda j:-scores[sel,j].mean())
        return dict(cards=cards,parents=int(sel.sum()),mean=float(avg[which]),
              ceiling=float(scores[sel].max(1).mean()))
    return dict(all=table(width>0),sizes={str(w):table(width==w) for w in sorted(set(width))})


def train(a):
    rows=parents(a.book,a.part)
    require(0<=a.start<a.stop<=len(rows) and a.part!='transfer','range')
    setup=dict(engine=code(),parents=sha(raw(rows)),part=a.part,tech=stamp())
    archived=False
    if a.out.exists():
        old=db_open(a.out)
        prior=json.loads(old.execute('select meta from job').fetchone()[0])
        if prior==dict(setup,engine=ORIGINAL_CAPTURE):
            require(a.part=='fit' and a.start==160 and a.stop==192 and
                    old.execute('select count(*) from records').fetchone()[0]==32,
                    'archived capture must be complete')
            setup=prior
            archived=True
        old.close()
    db=db_open(a.out,None if archived else setup)
    ts=cpu()
    wall=time.monotonic()
    lib=library()
    values=[]
    for i,r in rows[a.start:a.stop]:
        old=db.execute('select parent,item from records where idx=?',(i,)).fetchone()
        if old:
            require(old[0]==r['digest'],'parent changed')
            rec=json.loads(zlib.decompress(old[1]))
        else:
            require(not archived,'missing archived row')
            rec,pool=case(i,r,lib)
            save(db,i,rec,pool)
        if archived:
            f=Field(Site.synthetic(r),lib).explore()
            require(rec['panel']==f.seal() and rec['history']==[h for p,h in f.history]
                    and rec['metrics'].keys()==rec['proof'].keys()==f.graph.keys(),'changed panel')
            for h in f.graph:
                blob=db.execute('select g from graphs where h=?',(h,)).fetchone()[0]
                require(sha(zlib.decompress(blob))==h,'missing archived implementation')
        values.append(rec)
        print(i,r['family'],r['width'],len(values),len(rec['metrics']),round(cpu()-ts,3),
              round(time.monotonic()-wall,3),resource.getrusage(0).ru_maxrss,flush=True)
        gc.collect()
    db.close()
    table=optimize(values)
    print(table,flush=True)
    if a.export:
        require(a.part=='fit','fixed tables fit only')
        source=sha(raw([(v['i'],v['parent'],v['panel'],distances(v)) for v in values]))
        receipt=dict(config=setup,optimizer=code(),signature=source,start=a.start,stop=a.stop,policies=table)
        a.export.write_bytes(raw(receipt)+b'\n')


def read_tables(file):
    doc=json.loads(file.read_bytes())
    require(doc['config']['engine'] in (code(),ORIGINAL_CAPTURE) and doc['optimizer']==code()
            and doc['config']['tech']==stamp()
            and doc['config']['part']=='fit','wrong fixed study')
    return doc['policies']


def fixed(history,width,tables):
    def lookup(v):
        ids=v['cards']
        require(len(set(ids))==len(ids)==3 and 0<=min(ids)<=max(ids)<CAP,'fixed cardinality')
        return [history[i] for i in ids]
    common=tables['all']
    size=tables['sizes'].get(str(width),common)
    return dict(fixed=lookup(common),per_width=lookup(size))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--part',choices=('fit','dev'),default='fit')
    p.add_argument('--export',type=Path)
    for k,v in dict(start=160,stop=192).items():p.add_argument('--'+k,type=int,default=v)
    torch.set_num_threads(1)
    train(p.parse_args())

