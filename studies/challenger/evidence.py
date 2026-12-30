"""Recompute actions, identities and paired comparisons from local measurements.

Drop nondeterministic wall times and memory peaks from the certificate.
No training graph, model, estimator or static schedule may see a transfer
report during replay, except through its own in-budget feedback path.
"""
from comparison import (Path,sha,raw,require,argparse,json,zlib,db_open,stamp,parents,
    library,Field,Site,Jurors,decisions,advisors,Counter,torch,cpu,np,aggregate,
    passed,best,paired,code as ranking)
from potential_cost import Cache,material,signature
from cohort import decode
from joint_error import tensors
import exhaust
import gzip
import itertools
import gc
import os
import sys
import subprocess


def tools():
    versions=dict(python=sys.version.split()[0],torch=torch.__version__,numpy=np.__version__,
        liberty_sha256=sha(Path(os.environ['LIB']).read_bytes()),labels=stamp())
    for name,arg in (('yosys','-V'),('openroad','-version'),('sta','-version'),('g++','--version')):
        lines=subprocess.check_output([name,arg],text=True,stderr=subprocess.STDOUT).strip().splitlines()
        require(lines,'no tool version')
        versions[name]=lines[0]
    return versions


def load_rows(path):
    d=db_open(path)
    cfg=json.loads(d.execute('select meta from job').fetchone()[0])
    results=[json.loads(zlib.decompress(b)) for b, in d.execute('select item from records order by idx')]
    d.close()
    return cfg,results


def training(a):
    cache=Cache(None if a.fresh else a.scratch/'cache.sqlite')
    expected={}
    tags=set()
    for part,n,labels in [('fit',160,12),('dev',36,18)]:
        pool=parents(a.book,part)
        path=a.scratch/('train.sqlite' if part=='fit' else 'dev.sqlite')
        rows=material(path,dict(pool),cache)
        require(len(rows)==n and [q.idx for q in rows]==[i for i,v in pool[:n]],'missing parents')
        require(all(len(q.hashes)==labels and len(set(q.hashes))==labels for q in rows),'missing labels')
        key='fit' if part=='fit' else 'dev'
        expected[key]=signature(rows)
        for i,v in pool[:n]:
            require(v['tag'] not in tags,'training overlap')
            tags.add(v['tag'])
    cache.close()
    ref=a.scratch/'fixed.json'
    doc=json.loads(ref.read_bytes())
    cfg,history=load_rows(a.scratch/'fixed.sqlite')
    subset=parents(a.book,'fit')[160:192]
    require(cfg==doc['config'] and cfg['part']=='fit' and doc['start']==160 and doc['stop']==192,
            'fixed controls')
    require([v['i'] for v in history]==[i for i,r in subset] and
            [v['parent'] for v in history]==[r['digest'] for i,r in subset],'changed fixed population')
    for i,v in subset+parents(a.book,'transfer'):
        require(v['tag'] not in tags,'fixed or transfer overlap')
        tags.add(v['tag'])
    for v in history:
        require(set(v['history'])==v['metrics'].keys()==v['proof'].keys(),'incomplete fixed measurements')
    require(doc['signature']==sha(raw([(v['i'],v['parent'],v['panel'],exhaust.distances(v)) for v in history])),
            'fixed labels')
    require(exhaust.optimize(history)==doc['policies'],'wrong fixed triples')
    return dict(panels=expected,fixed=doc,tag_count=len(tags),
              calls=dict(fit=1920,tune=648,fixed=sum(len(q['metrics']) for q in history)))


def models(a,cfg,train):
    paths={sha(q.read_bytes()):q for q in (a.scratch/'final').glob('*.safetensors')}
    inputs=[]
    info={}
    for name,hashes in cfg['models'].items():
        for h in hashes:
            file=paths[h]
            inputs.append((name,file))
            if h in info:continue
            note,_=tensors(file)
            data=note['data']
            config=data['config']
            for key,value in train['panels'].items():
                require(config[key]==value,'different labels')
            require(config['fit_parents']==160 and config['dev_parents']==36 and
                    not config.get('history'),'unexpected training data')
            info[h]=dict(name=file.name,metadata=note)
    trained,hashes=advisors(inputs)
    require(hashes==cfg['models'],'checkpoint mismatch')
    for k in ('joint','scramble'):
        group=[info[h]['metadata']['data']['config'] for h in hashes[k]]
        require([v['seed'] for v in group]==[5171,6513,3571] and
                all(v['shuffle']==(k=='scramble') for v in group),'matched shuffle ablation')
    return trained,info


def replay(q,r,db,lib,nets,tables,cfg):
    require(q['parent']==r['digest'] and q['family']==r['family'] and q['width']==r['width'],
            'test identity')
    field=Field(Site.synthetic(r),lib).explore()
    voter=Jurors.explore(field,nets)
    require(field.seal()==q['panel'] and raw(field.plan)==raw(q['plans']) and voter.signature()==q['forecast'],
            'predictor or panel changed')
    require(q['queries']==60 and q['unique']==len(field.graph),'graph accounting')
    names,responsive,ablate=cfg['actions']
    def query(keys):return {h:q['metrics'][h] for h in keys}
    picks,_=decisions(voter,names,responsive,query,ablate)
    ordered=[h for p,h in field.history]
    picks.update(exhaust.fixed(ordered,field.w,tables))
    ref=exhaust.reference(field)
    require(picks==q['nominated'] and ref==q['reference'],'decision mismatch')
    known={ref}|set(itertools.chain.from_iterable(picks.values()))
    require(known==q['metrics'].keys()==q['proof'].keys(),'extra observations')
    proof=dict(field.check(sorted(known)))
    for h in known:
        blob=db.execute('select g from graphs where h=?',(h,)).fetchone()[0]
        require(sha(zlib.decompress(blob))==h==sha(field.graph[h].binary()),'changed circuit')
        require(proof[h]>0 and q['proof'][h]>0 and len(q['metrics'][h]['net'])==64,'missing evidence')


def correction(stats):
    """Holm-adjusted two-sided sign tests over the compared arms."""
    ordered=sorted((v['target_minus_this']['signp'],k) for k,v in stats['methods'].items())
    prev=0.
    # The target's comparison with itself has no hypothesis.
    m=len(ordered)-1
    for j,(p,key) in enumerate(ordered):
        prev=max(prev,min(1.,p*max(1,m-j)))
        stats['methods'][key]['target_minus_this']['holm']=prev


def first(rows,headline):
    """Savings with just the first nomination and the same external fallback."""
    per={}
    for k in rows[0]['nominated']:
        values=[]
        for r in rows:
            b=r['metrics'][r['reference']]
            proposal=r['metrics'][r['nominated'][k][0]]
            x=0.
            if passed(b) and passed(proposal):x=max(0.,100.*(1-proposal['area']/b['area']))
            values.append(x)
        per[k]=np.asarray(values)
    return {k:dict(mean=float(v.mean()),target_minus_this=paired(per[headline],v)) for k,v in per.items()}


def changes(rows):
    total=Counter()
    for r in rows:
        a,b=(r['nominated'][k] for k in ('joint_adapt','joint'))
        require(a[0]==b[0],'feedback at first slot')
        ha,hb=(best(r['metrics'],p) for p in (a,b))
        total.update(second=a[1]!=b[1],third=a[2]!=b[2],set=set(a)!=set(b),winner=ha!=hb)
    return dict(total)


def run(a):
    t=cpu()
    train=training(a)
    path=a.scratch/'transfer.sqlite'
    cfg,rows=load_rows(path)
    public=parents(a.book,'transfer')
    require(cfg['engine']==ranking() and cfg['tech']==stamp() and cfg['split']=='transfer'
            and cfg['parents']==sha(raw(public)) and cfg['fixed']==sha((a.scratch/'fixed.json').read_bytes()),
            'comparison configuration')
    require(len(rows)==len(public)==99 and cfg['target']=='joint_adapt','transfer population')
    nets,meta=models(a,cfg,train)
    tables=exhaust.read_tables(a.scratch/'fixed.json')
    lib=library()
    db=db_open(path)
    for j,(q,(i,r)) in enumerate(zip(rows,public,strict=True)):
        require(i==q['i'],'source order')
        replay(q,r,db,lib,nets,tables,cfg)
        if j%10==0:
            print('replayed',j+1,round(cpu()-t,2),flush=True)
            gc.collect()
    db.close()
    keys=('i','parent','width','family','panel','forecast','reference','queries','unique','metrics',
          'nominated','proof','plans')
    records=[{k:r[k] for k in keys} for r in rows]
    receipt=dict(parameters=cfg,checkpoints=meta,training=train,records=records)
    stats=aggregate(rows,cfg['target'])
    correction(stats)
    stats.update(feedback=changes(rows),first=first(rows,cfg['target']),receipt=sha(raw(receipt)))
    stats['by_family']={f:aggregate([r for r in rows if r['family']==f],cfg['target'])
                         for f in sorted({q['family'] for q in rows})}
    stats['by_width']={str(w):aggregate([r for r in rows if r['width']==w],cfg['target'])
                        for w in sorted({q['width'] for q in rows})}
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/'toolchain.json').write_bytes(raw(tools())+b'\n')
    (a.out/'evidence.json.gz').write_bytes(gzip.compress(raw(receipt),mtime=0))
    (a.out/'analysis.json').write_bytes(raw(stats)+b'\n')
    print(stats['receipt'],stats['count'],stats['implementations'],stats['feedback'],round(cpu()-t,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','scratch','out'):p.add_argument(k,type=Path)
    p.add_argument('--fresh',action='store_true')
    torch.set_num_threads(1)
    run(p.parse_args())

