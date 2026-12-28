"""Measure a complete paired intervention and the best mapped uniform reference.

Pick the first specified set of training indices before starting layouts.
Do not pool the chosen interactions with held-out estimates. Floorplans
are derived only from each parent's prosaic mux realization.
"""
from probe import (library,load,setup,protocol,equivalence,raw,sha,require,json,zlib,db_open,
           Path,argparse,Counter,code as proposer)
from realize import (measure,environment,result_db,approved,code as builder)


def code():return sha(Path(__file__).read_bytes()+(proposer()+builder()).encode())


def selection(z):
    actions=z['item']['actions']
    def metric(name):return z['metrics'][actions[name]['graph']]
    valid=[name for name in ('mux','generate','all.0','all.1','all.2','all.3')
              if metric(name).get('slack',-1.)>=0]
    branches=['pair.'+str(i) for i in range(4)]
    if valid:branches.append(min(valid,key=lambda name:metric(name)['area']))
    return branches


def build(a):
    b=load(a.book)
    lib=library()
    d=db_open(a.mapped)
    cfg=json.loads(d.execute('select config from header where idx=0').fetchone()[0])
    args=argparse.Namespace(**cfg)
    require(protocol(b,args)==cfg,'campaign changed')
    target=result_db(a.output,dict(method=code(),source=cfg,env=environment(a.platform),mode='native'))
    total=Counter()
    for j in range(a.repeats):
        for i in a.indices:
            r=b['parts']['train'][i]
            key=r['digest']
            prev=d.execute('select item from attempts where idx=? and fold=? and parent=?',(i,'train',key)).fetchone()
            require(prev,'missing mapped receipt')
            z=json.loads(zlib.decompress(prev[0]))
            item,pool=setup(r,lib,args)
            require(sha(raw(item))==z['seal'] and equivalence(r,pool)==z['nodes'],'wrong replay')
            acts=item['actions']
            source=pool[acts['mux']['graph']]
            graphs={}
            for name in selection(z):
                graphs.setdefault(acts[name]['graph'],[]).append(name)
            print('parent',i,j,[(names,z['metrics'][h].get('area')) for h,names in graphs.items()],flush=True)
            for h,names in graphs.items():
                bind=(key,h,j)
                hit=target.execute('select payload from vertices where parent=? and graph=? and trial=?',bind).fetchone()
                if hit:q=json.loads(zlib.decompress(hit[0]))
                else:
                    q=measure(source,pool[h],a.platform)
                    q.update(parent=key,names=names,idx=i,trial=j,seal=z['seal'])
                    with target:target.execute('insert into vertices values(?,?,?,?)',(*bind,zlib.compress(raw(q),4)))
                require(q['source']==sha(source.binary()) and q['graph']==h and q['names']==names
                    and q['seal']==z['seal'] and q['trial']==j and q['idx']==i,'wrong vertex')
                x=q.get('physical',{})
                print(i,j,names,h[:10],approved(q),q.get('result_impl',{}).get('area'),
                       x.get('area'),x.get('slack'),q.get('codes',''),round(q['cpu'],2),flush=True)
                total.update(n=1,cpu=q['cpu'],approved=int(approved(q)))
    print('total',dict(total))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','mapped','platform','output'):p.add_argument(k,type=Path)
    p.add_argument('--indices',nargs='+',type=int,required=True)
    p.add_argument('--repeats',type=int,default=2)
    build(p.parse_args())
