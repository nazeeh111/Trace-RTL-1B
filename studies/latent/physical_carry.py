"""Repeat the same four programs on consecutive training specifications.

Construct all four before looking at any mapped outcomes. A layout result
is ineligible unless the newly written RTL, mapped netlist and routed
netlist all pass. Every implementation uses the side chosen by the same
static program. Caches are indexed by parent, graph and separate repeat.
"""
from algebra import (cpu,raw,sha,require,Counter,time,Path,json,resource,read,stamp,db_open,
       fetch,zlib,argparse,reference,library,alternatives,code as generator)
from realize import measure,environment,approved,result_db,code as backend

PROGRAMS=('static','catalogue','select','suppress')


def code():return sha(Path(__file__).read_bytes()+(generator()+backend()).encode())


def valid(r):
    m=r.get('result_impl',{})
    q=r.get('physical',{})
    return bool(approved(r) and m.get('met') and m.get('cec') and m['sha']==q['mapped'] and
           m.get('slack',-1)>=0 and q.get('area',0)>0)


def open_case(r,i,d,lib,header):
    prior=fetch(d,(r['digest'],'train',i))
    require(prior is not None and r['digest']==prior['parent'],'parent')
    meta,pool,values=alternatives(r,lib,argparse.Namespace(**header))
    require(raw(meta)==raw(prior['meta']) and sha(raw(meta))==prior['seal'],'witness mismatch')
    graphs={tag:meta['actions'][tag]['graph'] for tag in PROGRAMS}
    u,y=reference(values,r['width'])
    require(all(u.load(pool[h])==y for h in graphs.values()),'output mismatch')
    return pool,graphs,prior['seal']


def check(v,j,tag,h,root,test,seal):
    require(v['index']==j and v['source']==root and v['seal']==seal and
            v['graph']==h and v['trial']==test and tag in v['programs'],'invalid receipt')


def run(a):
    lib=library()
    book=read(a.book)
    data=db_open(a.inputs)
    spec=json.loads(data.execute('select config from header').fetchone()[0])
    require(spec['engine']==generator() and spec['technology']==stamp() and
            spec['file']==sha(raw(book)) and not spec['skip'],'origin')
    cfg=dict(engine=code(),source=spec,env=environment(a.platform),programs=PROGRAMS)
    d=result_db(a.out,cfg)
    z=Counter()
    for j in range(a.start,a.end,a.stride):
        r=book['parts']['train'][j]
        pool,choice,seal=open_case(r,j,data,lib,spec)
        root=choice['static']
        for trial in range(a.repeats):
            for h in dict.fromkeys(choice.values()):
                key=r['digest'],h,trial
                tags=[k for k,v in choice.items() if h==v]
                prior=d.execute('select payload from vertices where parent=? and graph=? and trial=?',key).fetchone()
                if prior:v=json.loads(zlib.decompress(prior[0]))
                else:
                    v=measure(pool[root],pool[h],a.platform)
                    v.update(index=j,trial=trial,programs=tags,seal=seal)
                    with d:d.execute('insert into vertices values(?,?,?,?)',(*key,zlib.compress(raw(v),6)))
                for tag in tags:check(v,j,tag,h,root,trial,seal)
                z.update(n=1,valid=valid(v),cpu=v['cpu'])
                m=v.get('result_impl',{})
                out=v.get('physical',{})
                print(j,trial,tags,h[:9],valid(v),m.get('area'),m.get('slack'),out.get('area'),
                        out.get('slack'),round(v['cpu'],3),out.get('error',''),flush=True)
    print(dict(z),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','inputs','platform','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=3200,end=3204,stride=1,repeats=2).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
