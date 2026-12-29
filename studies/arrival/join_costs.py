"""Recover pre-mapping graphs and join independently measured consequences.

Input is always the reachable graph before either mapper. Never give a
predictor a parent id, operation name, search rank, instrument, acceptance
decision, optimizer, implementation, seed, variant or technology report.
One parent partition applies to all instruments and their descendants.
"""
from pathlib import Path
import sys,math,sqlite3,base64
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'readout'))
from foldout import (PATHS,Task,Relation,Program,static,arm,baselines,read,sha,raw,
        Counter,gc,time,cpu,json,require,db_open,zlib,resource,argparse,library,
        restore,reference,stamp,np,code as production)
import lab
import placement_data
import algebra
from processor_shift import Graph,base,cells
from collections import defaultdict


def code():
    return sha(Path(__file__).read_bytes()+(production()+lab.code()+placement_data.code()).encode())


def recollect(r,x,lib,tree):
    """Reconstruct only the observed pure programs, excluding model calls."""
    w=r['width']
    rel=Relation(restore(r),x['style'])
    task=Task(rel,lib)
    pool={}
    net=base(w-1,tree)
    weights=cells(net,'mux',lab.random.Random(270))
    for item in x['actions'].values():
        h=item['graph']
        if h in pool:continue
        _,b,_,_=lab.program(task,w,item['path'])
        g=b.graph(w,net,weights)
        require(sha(g.binary())==h and sha(raw([b.cols,b.witness]))==item['seal'],'lost program')
        pool[h]=g
    return pool


def readouts(r,x,lib,tree):
    require(sha(raw(x['actions']))==x['seal'],'plans changed')
    u=restore(r)
    w=r['width']
    pool={sha(g.binary()):g for _,b in baselines(u,w,arm(r),lib) for g in [b.graph(w,tree)]}
    tasks={}
    for act in x['actions'].values():
        h=act['graph']
        if h in pool:continue
        k,j=act['encoding'],act['index']
        if k not in tasks:tasks[k]=Program(u,k,lib)
        p=tasks[k]
        path=PATHS[act['command']]
        z=p.run([j],[path])[0][0]
        b=p.lower(j,path,z)
        g=b.graph(w,tree)
        require(sha(g.binary())==h,'wrong inverse')
        pool[h]=g
    return pool


def data(tag,r,x,lib,cfg):
    if tag=='lab':
        pool=recollect(r,x,lib,cfg['tree'])
        obs={h:dict(proxy=m,rtl=x['emitted'][h]['metrics']) for h,m in x['proxy'].items()}
    elif tag=='place':
        pool=recollect(r,x['meta'],lib,x['meta']['tree'])
        obs={}
        for h,s in x['observations'].items():
            obs[h]={}
            if s.get('mapped',{}).get('cec'):obs[h]['rtl']=s['mapped']
            if not s.get('physical'):continue
            t=s['physical']
            stages=t['stages']
            early,late=t['placement_slack']
            obs[h].update(placed=dict(area=stages['placed']['area'],slack=late),
                          padded=dict(area=stages['initial']['area'],slack=early))
    elif tag=='arith':
        meta,pool,_=algebra.alternatives(r,lib,argparse.Namespace(**cfg))
        require(sha(raw(meta))==x['seal'],'arith plan')
        obs={h:dict(proxy=m) for h,m in x['metrics'].items()}
    elif tag=='readout':
        pool=readouts(r,x,lib,cfg['tree'])
        obs={h:dict(proxy=m) for h,m in x['metrics'].items()}
    else:raise ValueError(tag)
    require(set(pool)==set(obs),'measurements and action ids differ')
    return pool,obs


def value(t):
    a,s=float(t['area']),float(t['slack'])
    require(0<a<10000 and -100<s<2,'nonsensical label')
    return [a,round(2-s,7)]


def fold(p):
    # Immutable internal holdout, defined on the raw synthetic source.
    return 'dev' if int(p[:10],16)%7==0 else 'fit'


def inputs(path,tag,book):
    d=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=60)
    cfg=json.loads(d.execute('select config from header').fetchone()[0])
    ident=cfg.get('book',cfg.get('file',cfg.get('source',{}).get('data')))
    require(ident==sha(raw(book)),'parent file')
    for i,p,part,blob in d.execute('select idx,parent,fold,item from attempts order by idx'):
        require(part=='train' and p==book['parts'][part][i]['digest'],'public fold')
        x=json.loads(zlib.decompress(blob))
        require(x.get('parent',x.get('source'))==p,'record key')
        yield cfg,i,p,x


def table(path):
    db=sqlite3.connect(path,timeout=60)
    db.execute('pragma journal_mode=wal')
    db.execute('create table if not exists list(tag text primary key,settings blob)')
    db.execute('create table if not exists circuits(idx integer,parent text,part text,h text primary key,g blob)')
    db.execute('create table if not exists labels(h text,signal text,data blob,primary key(h,signal))')
    db.execute('create table if not exists seen(tag text,idx integer,receipt blob, primary key(tag,idx))')
    return db


def append(db,tag,i,p,pool,obs,stats):
    with db:
        for h,g in pool.items():
            binary=g.binary()
            require(h==sha(binary),'altered graph')
            old=db.execute('select parent,g from circuits where h=?',(h,)).fetchone()
            if old:
                require(old[0]==p and zlib.decompress(old[1])==binary,'cross-parent duplicate')
            else:
                db.execute('insert into circuits values(?,?,?,?,?)',(i,p,fold(p),h,zlib.compress(binary,5)))
                stats['created']+=1
            for kind,m in obs[h].items():
                if 'area' not in m:
                    stats['missing']+=1
                    continue
                v=raw(value(m))
                old=db.execute('select data from labels where h=? and signal=?',(h,kind)).fetchone()
                if old:
                    require(old[0]==v,'conflicting measurements')
                    stats['equal']+=1
                else:
                    db.execute('insert into labels values(?,?,?)',(h,kind,v))
                    stats[kind]+=1
        pairs=sorted([h,k,value(m)] for h,lst in obs.items() for k,m in lst.items() if 'area' in m)
        db.execute('insert into seen values(?,?,?)',(tag,i,raw([p,sha(raw(pairs))])))


def run(a):
    lab.torch.set_num_threads(1)
    db=table(a.out)
    lib=library()
    b=read(a.book)
    for tag,src,n in a.input:
        t=cpu()
        z=Counter()
        for cfg,i,p,x in inputs(Path(src),tag,b):
            if i<int(a.begin) or i>=int(n):continue
            if not z:
                settings=raw([code(),cfg])
                with db:db.execute('insert or ignore into list values(?,?)',(tag,settings))
                require(db.execute('select settings from list where tag=?',(tag,)).fetchone()[0]==settings,
                        'changed settings')
            z['parents']+=1
            if db.execute('select 1 from seen where tag=? and idx=?',(tag,i)).fetchone():continue
            row=b['parts']['train'][i]
            pool,obs=data(tag,row,x,lib,cfg)
            append(db,tag,i,p,pool,obs,z)
            if z['parents']<=2 or z['parents']%64==0:
                print(tag,i,dict(z),round(cpu()-t,3),flush=True)
                gc.collect()
        print('end',tag,dict(z),round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--input',nargs=3,action='append',required=True,metavar=('TAG','RUN','STOP'))
    p.add_argument('--begin',type=int,default=0)
    run(p.parse_args())
