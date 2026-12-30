"""Free-running cell writers with first-attempt and three-ticket accounting.

The diagnostics use previously accessible synthetic training parents. The
two prospective partitions can run only under a published plan. Every
arm nominates its batch before any measurements. Exact duplicate graphs
may share a measurement, but still consume a ticket for each submission.
We report graph-level ABC + STA prices separately from RTL and routing.
"""
from wordcraft import (Author,Policy,boot,cpu,Path,require,read,raw,digest,torch,Counter,
          json,sha,restore,validate,np,time,resource,asdict,tree,signature,beam)
from registry import catalogue
from rollouts import outcome,stamp,all_codes,library,bind,unpack
from curriculum import strata,Decoder
import gzip,sqlite3,zlib,argparse,os,itertools
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
MAIN=('posterior_routed','classical_routed','posterior_mapped','posterior_shuffle',
       'imitation_routed','predecessor_routed','direct_routed','best_routed','posterior_scale',
       'classical_scale','posterior_timing','blind_routed')
DIRECT=('posterior_scale','imitation_scale','predecessor_scale','classical_scale',
       'train88A_scale','train88B_scale','train88C_scale','train88D_scale','train88E_scale','train88F_scale',
       'blind_scale','uniform_scale','flip_scale')
FEEDBACK=('direct_scale','delta_scale','prices_only_scale','shuffled_scale',
          'best_scale','raw_scale','no_evidence_scale','symbolic_scale')
ALL=tuple(dict.fromkeys(MAIN+DIRECT+FEEDBACK))
REFERENCE=('flat1','flat2','static')
LOCK=HERE/'locked.json'


def version():
    import refinement
    return sha(raw([beam.code(),refinement.code(),*(digest(HERE/f) for f in
       ('wordcraft.py','playoff.py','registry.py','lessons.py','fitter.py'))]))


def describe(root,name):
    s=catalogue()[name]
    return dict(writer=asdict(s),model=digest(root/s.model),
           estimator=digest(root/s.estimate) if s.estimate else '')


def engine(root,name,record):
    s=catalogue()[name]
    require(describe(root,name)==record,'unregistered weights')
    p=asdict(s)
    del p['model'],p['estimate']
    policy=Policy(**p,estimation=record['estimator'])
    return Author(root/s.model,policy,root/s.estimate if s.estimate else None)


def diagnostic(data,root):
    # One internal family, avoid all early measured words, include
    # only distinct masks that were also withheld from cell fitting.
    model=Decoder(root/'duplex/fork74A/selected.int8.safetensors')
    goals,counts=strata(data,model)
    seen=set()
    order=[]
    for i,r in enumerate(data['parts']['train']):
        target=model.target(restore(r))
        if target in seen:continue
        seen.add(target)
        if i>=256 and r['family']=='pass' and goals.get(target)==1:order.append(i)
    return order


def plan(a,data,all_names):
    require(len(all_names)==len(set(all_names)) and set(all_names)<=set(catalogue()),'writer list')
    return dict(arms={k:describe(a.material,k) for k in all_names},book=sha(raw(data)),
          subjects={t:[r['digest'] for r in data['parts'][t]] for t in ['transfer','selection']},
          reference=list(REFERENCE),engine=version(),technology=stamp(),ticket_limit=3,
          first='one greedy completion or abstain',primary='transfer',designated='posterior_routed',
          comparison=['classical_routed','posterior_mapped','imitation_routed','predecessor_routed'],
          score='average all-task mapped area reduction against feasible static reference',
          limit=180.)


def config(a,data):
    if a.register:
        require(not a.db and not a.split and not a.arms and not a.count,'no inputs')
        body=raw(plan(a,data,ALL))+b'\n'
        if not LOCK.exists():
            with LOCK.open('xb') as f:f.write(body)
        require(LOCK.read_bytes()==body,'immutable registration')
        print('registration',sha(body),len(ALL),flush=True)
        return
    require(a.db and a.split and a.arms,'population')
    names=a.arms
    cfg=plan(a,data,names)
    if a.split=='train':
        order=diagnostic(data,a.material)
        if a.count:order=order[:a.count]
        cfg['subjects']=dict(train=order)
    else:
        require(not a.count and a.split in ('transfer','selection'),'fixed size')
        sealed=json.loads(LOCK.read_bytes())
        require(set(names)<=set(sealed['arms']) and
          raw({**sealed,'arms':{k:sealed['arms'][k] for k in names}})==raw(cfg),'changed competition')
        order=list(range(len(data['parts'][a.split])))
    require(0<=a.shard<a.workers<=len(order),'work partition')
    cfg.update(split=a.split,scope=order)
    return cfg,order


def connect(path,config):
    d=sqlite3.connect(path,timeout=120)
    d.executescript('''
        pragma journal_mode=wal;
        create table if not exists authority(idx int primary key,protocol blob);
        create table if not exists games(idx int primary key,parent text unique,item blob);
    ''')
    with d:d.execute('insert or ignore into authority values(0,?)',(raw(config),))
    require(d.execute('select protocol from authority where idx=0').fetchone()[0]==raw(config),
           'different game')
    return d


def nominees(writer,offers,values,w):
    result=[]
    for entry in offers:
        if entry is None:
            result.append(None)
            continue
        block,shape,graph,desc=entry
        key=sha(graph.binary())
        result.append(dict(handle=key,raw=list(graph.score()),choice=desc))
    require(len(result)==3,'ticket count')
    return result


def sample(r,policies,late,lib):
    values=restore(r)
    width=r['width']
    graphs={}
    groups={}
    costs={}
    t=cpu()
    wall=time.monotonic()
    book=dict(all_codes(values,width,'free',lib))
    anchor=[]
    for arm in REFERENCE:
        g=book[arm].graph(width,tree(width-1,'2'))
        key=sha(g.binary())
        graphs[key]=g
        anchor.append(dict(handle=key,raw=list(g.score()),choice=dict(arm=arm)))
    groups['reference']=anchor
    costs['reference']=dict(total=cpu()-t)
    for name,author in policies.items():
        start=cpu()
        offers,properties=author.candidates(values,width,verify=True)
        used=cpu()-start
        if used>late:
            groups[name]=[None]*3
            costs[name]=dict(total=used,excluded='late')
            continue
        for item in offers:
            if item is None:continue
            g=item[2]
            graphs[sha(g.binary())]=g
        groups[name]=nominees(author,offers,values,width)
        costs[name]=dict(total=used,graphs=properties['graphs'],cells=properties['words'],
             first=properties['first_cpu'],pool=properties['program_pool'])
    # All decisions have now been made.
    p=cpu()
    proof=validate(values,width,graphs)
    q=cpu()
    measurements=outcome(graphs)
    return dict(parent=r['digest'],family=r['family'],width=width,choices=groups,costs=costs,
        fingerprints=sha(raw(groups)),prices=measurements,proof=proof,propose=p-t,validate=q-p,
        map=cpu()-q,total=cpu()-t,wall=time.monotonic()-wall)


def restore_checked(record,row,cfg):
    require(record['parent']==row['digest'] and record['family']==row['family']
           and record['width']==row['width'] and sha(raw(record['choices']))==record['fingerprints']
           and set(record['choices'])==set(cfg['arms'])|{'reference'}
           and set(record['costs'])==set(record['choices']) and
           all(len(g)==3 for g in record['choices'].values()) and
           set(record['prices'])=={z['handle'] for choices in record['choices'].values()
                       for z in choices if z is not None},'invalid competition record')
    return record


def run(a):
    boot()
    data=read(a.book)
    task=config(a,data)
    if not task:return
    cfg,order=task
    chosen=order[a.shard::a.workers]
    d=connect(a.db,cfg)
    begin=cpu()
    lib=library()
    policies={k:engine(a.material,k,v) for k,v in cfg['arms'].items()}
    print('prepared',sha(raw(cfg)),a.arms,len(chosen),cpu()-begin,flush=True)
    tally=Counter()
    for i in chosen:
        row=data['parts'][a.split][i]
        rec=d.execute('select item from games where idx=?',(i,)).fetchone()
        if rec:
            job=restore_checked(json.loads(zlib.decompress(rec[0])),row,cfg)
        else:
            job=sample(row,policies,cfg['limit'],lib)
            restore_checked(job,row,cfg)
            with d:d.execute('insert into games values(?,?,?)',(i,row['digest'],zlib.compress(raw(job))))
        tally.update(rows=1,total=job['total'],map=job['map'],proposals=job['propose'],
             measured=len(job['prices']),late=sum(r.get('slack',-1.)<0 for r in job['prices'].values()))
        print(i,dict(tally),resource.getrusage(0).ru_maxrss,flush=True)
    print('complete',dict(tally),cpu()-begin,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('book','material'):p.add_argument(key,type=Path)
    p.add_argument('--split',choices=('train','selection','transfer'))
    p.add_argument('--db',type=Path)
    p.add_argument('--register',action='store_true')
    for key,v in dict(shard=0,workers=1,count=0).items():p.add_argument('--'+key,type=int,default=v)
    p.add_argument('--arms',nargs='+')
    run(p.parse_args())
