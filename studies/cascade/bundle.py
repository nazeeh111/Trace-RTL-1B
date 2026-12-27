"""Round-trip the measured labels and blind-to-mapping proposal logs.

The archive contains no circuit source. Rebuild all graphs from the
generator and edit vectors with --graphs. Reexecuting the external EDA
tools is a separate experiment described in README.md.
"""
from interventions import (load,db_open,validate,config,raw,sha,require,Path,cpu,zlib,json,
            argparse,specification,replay as replay_edits)
from encode import examples
from panel import main as score
from types import SimpleNamespace
import gzip,tempfile,sqlite3

HERE=Path(__file__).resolve().parent
DATA=HERE/'results'
SPLITS=dict(labels=dict(train=384,selection=138),programs=dict(selection=138))
PAIRS=['mapped.joint,cold.joint','mapped.joint,fixed.joint','mapped.joint,proxy.joint',
         'future,path','future,shuffled','mapped.joint,mip']


def ids(book,name):
    for part,n in SPLITS[name].items():
        for j in range(n):
            yield part,j,book['parts'][part][j]


def publish(path,value):
    b=raw(value)
    require(not any(v in b for v in (b'/home/',b'/tmp/',b'/Users/')),'unexpected local metadata')
    path.write_bytes(gzip.compress(b,mtime=0))


def store(book,name,db,out):
    d=db_open(db)
    cfg=json.loads(d.execute('select config from header where idx=0').fetchone()[0])
    require(cfg['manifest']==sha(raw(book)),'unexpected parent set')
    rows=[]
    for part,j,row in ids(book,name):
        key=(row['digest'],part,j)
        item=d.execute('select item from attempts where parent=? and fold=? and idx=?',key).fetchone()
        require(item,'missing measurement')
        rec=json.loads(zlib.decompress(item[0]))
        rows.append([part,j,rec,sha(raw(rec))])
    publish(out,dict(setup=cfg,rows=rows))


def restore(book,name,path,src,graphs):
    require(not path.exists(),'use a new path')
    data=json.loads(gzip.decompress(src.read_bytes()))
    cfg=data['setup']
    require(cfg['manifest']==sha(raw(book)),'manifest')
    if name=='labels':
        require(cfg==specification(book,SimpleNamespace(first=32,second=512)),'measurement protocol')
    else:
        require(cfg['part']=='selection' and cfg['limit']==138,'wrong cohort')
        if graphs:
            from tournament import code,replay
            require(cfg['protocol']==code(),'changed implementation')
    d=db_open(path,cfg)
    n=cases=0
    with d:
        for (fold,i,row),(part,j,rec,key) in zip(ids(book,name),data['rows'],strict=True):
            require((fold,i)==(part,j) and rec['parent']==row['digest'] and sha(raw(rec))==key,'corrupt record')
            d.execute('insert into attempts values(?,?,?,?)',
                     (row['digest'],part,j,zlib.compress(raw(rec),3)))
            if graphs:
                if name=='labels':
                    c=config(row)
                    feature,report=examples(c)
                    if feature is None:
                        require('reason' in rec,'missing chart label')
                        continue
                    replay_edits(c,feature,rec)
                    n+=len(rec['arms'])
                else:
                    require(set(replay(row,rec))==set(rec['metrics']),'missing program')
                    n+=len(rec['proposals'])
            cases+=1
    d.close()
    print(name,'records',len(data['rows']),'eligible or unchecked',cases,'reconstructed',n,flush=True)


def main(a):
    t=cpu()
    book=load(DATA/'parents.json.gz')
    a.output.mkdir(parents=True,exist_ok=False)
    for name in SPLITS:
        src=DATA/(name+'.json.gz')
        if a.capture:store(book,name,a.capture[0 if name=='labels' else 1],src)
        restore(book,name,a.output/(name+'.sqlite'),src,a.graphs)
    result=score(SimpleNamespace(book=DATA/'parents.json.gz',input=a.output/'programs.sqlite',
                                 part='selection',sequence=[],compare=PAIRS,partial=False))
    summary={k:v for k,v in result.items() if k not in ('details','configuration')}
    summary.update(ledger=sha(raw(result)))
    path=DATA/'study.json'
    if a.capture:path.write_text(json.dumps(summary,sort_keys=True,indent=2,allow_nan=False)+'\n')
    require(raw(json.loads(path.read_bytes()))==raw(summary),'score changed')
    (a.output/'report.json').write_bytes(raw(result))
    print('PASS',summary['ledger'],'CPU',round(cpu()-t,3))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--capture',nargs=2,type=Path,metavar=('LABELS','PROGRAMS'))
    p.add_argument('--graphs',action='store_true')
    main(p.parse_args())
