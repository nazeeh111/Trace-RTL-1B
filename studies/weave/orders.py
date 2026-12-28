"""Screen and route the intervention, single edits and their permutations.

These are post-selection training diagnostics. Re-solving a prefix or
permuting it can change the complete terminal expressions. A result
compares programs under a common compiler and floorplan. It cannot show
that no other program could reach the same circuit more directly.
"""
from consequence import (Task,Relation,analysis,protocol,source,fetch,library,proposal,
          raw,sha,restore,read_path,Path,require,load,measure,stamp,db_open,equivalence,
          random,cpu,time,Counter,json,argparse,zlib,code as search)
from realize import measure as physical,environment,approved,result_db,code as implementation
from itertools import permutations


def code():return sha(Path(__file__).read_bytes()+(search()+implementation()).encode())


def setup(a):
    book=load(a.book)
    cfg,t=source(book,a.traces)
    d=db_open(a.outcomes)
    conf=protocol(cfg,'bk')
    require(json.loads(d.execute('select config from header where idx=0').fetchone()[0])==conf,
            'wrong mapper')
    return book,t,d,dict(code=code(),source=conf)


def prepare(r,t,label,lib):
    q=t['data']
    info,pool=proposal(r,q,lib,'bk')
    require(sha(raw(q))==label['source']==t['seal'] and raw(info)==raw(label['data'])
          and sha(raw(info))==label['seal'] and equivalence(r,pool)==label['nodes'],'changed case')
    path=tuple(info['traced'])
    require(2<=len(path)<=4,'length')
    task=Task(Relation(restore(r),q['style']),lib)
    tests=list(dict.fromkeys([(),path]+[(k,) for k in path]+
                [s for n in range(2,len(path)+1) for s in permutations(path,n)]))
    y,_=task.run(tests)
    anchor=info['actions']['classic']['graph']
    graphs={anchor:pool[anchor]}
    programs=[dict(path=None,graph=anchor)]
    for p,row in zip(tests,y,strict=True):
        if row[0]<0:
            programs.append(dict(path=p,error='unsatisfiable'))
            continue
        b=task.lower(p,row)
        g=b.graph(r['width'],'bk')
        h=sha(g.binary())
        if path[:len(p)]==p:require(h==info['actions'][str(len(p))]['graph'],'wrong prefix')
        programs.append(dict(path=p,graph=h,price=int(row[0])))
        graphs[h]=g
    nodes=equivalence(r,graphs)
    return graphs,dict(parent=r['digest'],original=anchor,programs=programs,path=path,nodes=nodes)


def screen(a):
    book,t,d,cfg=setup(a)
    lib=library()
    out=db_open(a.output,cfg)
    counts=Counter()
    for i,r in enumerate(book['parts']['train'][:a.end]):
        if i<a.start:continue
        key=r['digest'],'train',i
        label=fetch(d,key)
        require(label is not None,'missing measurement '+str(i))
        if not analysis(label)['barriers']:continue
        v=fetch(out,key)
        if not v:
            start=cpu()
            clock=time.monotonic()
            graphs,q=prepare(r,fetch(t,key),label,lib)
            metrics=measure(graphs)
            v=dict(program=q,metrics=metrics,seal=sha(raw(q)),cpu=cpu()-start,wall=time.monotonic()-clock)
            with out:out.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
        prog=v['program']
        require(v['seal']==sha(raw(prog)) and prog['parent']==r['digest'],'input identity')
        displayed=[]
        for p in prog['programs']:
            z=v['metrics'].get(p.get('graph'),{})
            displayed.append((p['path'],z.get('area') if z.get('slack',-1.)>=0 else None))
        print(i,displayed,flush=True)
        counts.update(n=1,graphs=len(v['metrics']),cpu=v['cpu'])
    print('total',dict(counts))


def layouts(a):
    b,t,d,cfg=setup(a)
    labels=db_open(a.output)
    require(json.loads(labels.execute('select config from header where idx=0').fetchone()[0])==cfg,'identity')
    lib=library()
    target=result_db(a.routes,dict(form=cfg,mode='native',env=environment(a.platform)))
    count=Counter()
    for j in range(a.repeats):
        for i in a.indices:
            r=b['parts']['train'][i]
            token=r['digest']
            key=token,'train',i
            visited=fetch(labels,key)
            require(visited,'screen missing')
            pool,q=prepare(r,fetch(t,key),fetch(d,key),lib)
            require(visited['seal']==sha(raw(q)) and set(pool)==set(visited['metrics']),'different implementation')
            anchor=pool[q['original']]
            for k,(h,g) in enumerate(pool.items()):
                bind=token,h,j
                z=target.execute('select payload from vertices where parent=? and graph=? and trial=?',bind).fetchone()
                if z:u=json.loads(zlib.decompress(z[0]))
                else:
                    u=physical(anchor,g,a.platform)
                    u.update(seal=visited['seal'],slot=k,index=i,trial=j)
                    with target:target.execute('insert into vertices values(?,?,?,?)',(*bind,zlib.compress(raw(u),5)))
                require(u['source']==q['original'] and u['graph']==h and u['seal']==visited['seal'] and
                        (u['slot'],u['index'],u['trial'])==(k,i,j),'receipt')
                x=u.get('physical',{})
                print(i,j,[v['path'] for v in q['programs'] if v.get('graph')==h],h[:10],approved(u),
                    visited['metrics'][h].get('area'),u.get('result_impl',{}).get('area'),
                    x.get('area'),x.get('slack'),round(u['cpu'],3),u.get('codes',''),flush=True)
                count.update(n=1,valid=int(approved(u)),cpu=u['cpu'])
    print('total',dict(count))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','traces','outcomes','output'):p.add_argument(k,type=Path)
    for k in ('routes','platform'):p.add_argument('--'+k,type=Path)
    for k,v in dict(start=0,end=96,repeats=2).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--indices',type=int,nargs='+')
    a=p.parse_args()
    if a.routes:layouts(a)
    else:screen(a)

