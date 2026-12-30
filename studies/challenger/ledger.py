"""Export or restore compact synthetic observations without processor inputs.

The lossless ledger stores parent indices, graph hashes, isolated mapping
observations and BDD sizes. Rebuilding computes the implementation panel
from each specification again, checks each membership decision and can
repeat all functional checks. Label import never constitutes a new map.
Use an empty scratch directory for restoration.
"""
from cohort import (Path,sha,raw,require,db_open,parents,library,Field,Site,sampled,
    save,cpu,json,zlib,gc,stamp,torch,argparse,code as generation)
from comparison import code as ranking
import exhaust
import gzip

DATASETS={'train':('fit',0,160),'dev':('dev',0,36),'fixed':('fit',160,192),'transfer':('transfer',0,99)}


def validate(key,cfg,pool):
    group,start,stop=DATASETS[key]
    if key in ('train','dev'):
        require(cfg['code']==generation() and cfg['limit']==(12 if key=='train' else 18),'sampler')
    elif key=='fixed':require(cfg['engine'] in (exhaust.code(),exhaust.ORIGINAL_CAPTURE),'fixed engine')
    else:require(cfg['engine']==ranking(),'search engine')
    require(cfg['parents']==sha(raw(pool)) and cfg.get('part',cfg.get('split'))==group and
            cfg['tech']==stamp(),'population or technology')


def package(a):
    ledgers={}
    for name,(part,start,stop) in DATASETS.items():
        if name=='transfer' and a.train_only:continue
        db=db_open(a.scratch/(name+'.sqlite'))
        cfg=json.loads(db.execute('select meta from job').fetchone()[0])
        pool=parents(a.book,part)
        validate(name,cfg,pool)
        expected=pool[start:stop]
        rows=[]
        for b, in db.execute('select item from records order by idx'):
            item=json.loads(zlib.decompress(b))
            i,r=expected[len(rows)]
            require(item['parent']==r['digest'] and item['i']==i,'wrong source')
            require(item['proof'].keys()==item['metrics'].keys(),'proof or measurement')
            for h in item['metrics']:
                packed=db.execute('select g from graphs where h=?',(h,)).fetchone()[0]
                require(sha(zlib.decompress(packed))==h,'invalid AIG')
            keys=['i','parent','metrics','proof','panel']
            keys+=['chosen'] if name in ('train','dev') else []
            keys+=['forecast','nominated'] if name=='transfer' else []
            rows.append({k:item[k] for k in keys})
        require(len(rows)==len(expected),'incomplete measurements')
        ledgers[name]=dict(config=cfg,records=rows)
        db.close()
    doc=dict(format=1,datasets=ledgers,tables=json.loads((a.scratch/'fixed.json').read_bytes()))
    out=gzip.compress(raw(doc),mtime=0)
    a.archive.write_bytes(out)
    print(sha(out),len(out),list(ledgers),flush=True)


def rebuild(key,v,row,lib,proof):
    f=Field(Site.synthetic(row),lib).explore()
    require(f.seal()==v['panel'],'panel changed')
    nominated=set(v['metrics'])
    require(nominated==v['proof'].keys() and nominated<=f.graph.keys(),'graph set')
    if proof:
        verified=dict(f.check(sorted(nominated)))
        require(all(verified[h]>0 and v['proof'][h]>0 for h in nominated),'functional proof')
    x=dict(v,plans=f.plan,width=row['width'],family=row['family'])
    if key in ('train','dev'):
        order=sampled(f,row,12 if key=='train' else 18)
        require(order==v['chosen'] and set(order)==nominated,'sampler mismatch')
    else:
        x['reference']=exhaust.reference(f)
        if key=='fixed':
            require(nominated==f.graph.keys(),'incomplete exploration')
            x.update(history=[h for p,h in f.history],chosen=list(f.graph))
        else:
            due={x['reference']}|{h for values in x['nominated'].values() for h in values}
            require(due==nominated,'observation budget')
            x.update(queries=f.queries,unique=len(f.graph))
    return x,{h:f.graph[h] for h in sorted(nominated)}


def restore(a):
    t=cpu()
    require(not any((a.scratch/(k+'.sqlite')).exists() for k in DATASETS),'use an empty scratch directory')
    with gzip.open(a.archive,'rb') as f:
        payload=f.read(64000001)
    require(len(payload)<=64000000,'ledger size')
    doc=json.loads(payload)
    require(doc['format']==1 and set(doc['datasets']) in (set(DATASETS),set(DATASETS)-{'transfer'}),
            'unknown ledger')
    a.scratch.mkdir(exist_ok=True,parents=True)
    lib=library()
    for key,track in doc['datasets'].items():
        part,start,stop=DATASETS[key]
        cfg=track['config']
        pool=parents(a.book,part)
        validate(key,cfg,pool)
        db=db_open(a.scratch/(key+'.sqlite'),cfg)
        for j,((i,r),v) in enumerate(zip(pool[start:stop],track['records'],strict=True)):
            require(v['parent']==r['digest'] and v['i']==i,'wrong specification')
            x,graphs=rebuild(key,v,r,lib,a.proof)
            save(db,i,x,graphs)
            if j%8==0:
                print(key,j+1,round(cpu()-t,2),flush=True)
                gc.collect()
        db.close()
    (a.scratch/'fixed.json').write_bytes(raw(doc['tables'])+b'\n')
    print('reconstructed panels from archived observations',round(cpu()-t,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    q=p.add_subparsers(dest='task',required=True)
    for k in ('export','restore'):
        s=q.add_parser(k)
        for name in ('book','scratch','archive'):s.add_argument(name,type=Path)
        if k=='export':s.add_argument('--train-only',action='store_true')
        else:s.add_argument('--proof',action='store_true')
    torch.set_num_threads(1)
    a=p.parse_args()
    if a.task=='export':package(a)
    else:restore(a)

