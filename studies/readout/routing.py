"""Replay whole paths, including the losing intermediate circuit."""
from foldout import (sha,raw,Path,resource,zlib,json,cpu,Counter,require,fetch,read,library,
          checked,db_open,create,validate,stamp,argparse,code as program)
from physical_carry import check,valid,measure,result_db,environment,code as physical


def code():return sha(Path(__file__).read_bytes()+(program()+physical()).encode())


def cases(path,a):
    b=read(a.book)
    archive,spec=checked(b,a.archive)
    d=db_open(a.measured)
    header=json.loads(d.execute('select config from header').fetchone()[0])
    require(header==dict(engine=program(),source=spec,tree='bk',technology=stamp()),'maps')
    cfg=dict(engine=code(),source=header,env=environment(a.platform),programs=sorted(a.tags))
    lib=library()
    results=result_db(path,cfg)
    for i in a.cases:
        r=b['parts']['train'][i]
        key=r['digest'],'train',i
        cmd=fetch(archive,key)
        ref=fetch(d,key)
        require(ref['parent']==key[0] and ref['source']==cmd['seal'],'replay')
        actions,data,words=create(r,cmd,lib,header['tree'])
        seal=sha(raw(actions))
        require(raw(actions)==raw(ref['actions']) and seal==ref['seal'],'witness')
        src=actions['static']['graph']
        names={}
        for name in a.tags:names.setdefault(actions[name]['graph'],[]).append(name)
        proof=validate(words,r['width'],{h:data[h] for h in {src,*names}})
        schedule=[(t,h) for t in range(a.repeats) for h in names]
        for t,h in schedule[a.start::a.stride]:
            pk=key[0],h,t
            q=results.execute('select payload from vertices where parent=? and graph=? and trial=?',pk).fetchone()
            if q:v=json.loads(zlib.decompress(q[0]))
            else:
                v=measure(data[src],data[h],a.platform)
                v.update(index=i,trial=t,programs=names[h],seal=seal,proof_nodes=proof)
                with results:results.execute('insert into vertices values(?,?,?,?)',(*pk,zlib.compress(raw(v),6)))
            for tag in names[h]:check(v,i,tag,h,src,t,seal)
            yield v


def run(a):
    require(0<=a.start<a.stride and len(set(a.tags))==len(a.tags) and 'static' in a.tags,'schedule')
    z=Counter()
    for v in cases(a.out,a):
        q=v.get('result_impl',{})
        out=v.get('physical',{})
        print(v['index'],v['trial'],v['programs'],valid(v),q.get('area'),q.get('slack'),out.get('area'),
              out.get('slack'),out.get('error',''),round(v['cpu'],3),flush=True)
        z.update(n=1,cpu=v['cpu'],accepted=valid(v))
    print(dict(z),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','archive','measured','platform','out'):p.add_argument(k,type=Path)
    p.add_argument('--cases',nargs='+',type=int,required=True)
    p.add_argument('--tags',nargs='+',default=['static','catalogue','flat0','flat2','1.initial','1.extend',
                   '1.entry','1.settle','2.initial','2.extend','2.entry','2.settle'])
    for k,v in dict(repeats=2,start=0,stride=1).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
