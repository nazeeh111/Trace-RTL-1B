"""Matched placement, routing and extracted timing of all four vertices.

This is diagnostic feedback. It uses the exact local truth on every
output, plus source SAT and independent ABC CEC. The deployment audit
separately requires defined-output checks, EQY and simulation.
"""
from conflict import (code as intervention,Path,Counter,raw,sha,load,require,identify,
                      instance,library,quartet,json,zlib,argparse,time,ORDER,contrasts)
from routes import run,approved,result_db,environment,cpu


def code():return sha(Path(__file__).read_bytes()+intervention().encode())


def settings(book,platform):
    return dict(engine=code(),environment=environment(platform),manifest=sha(raw(book)))


def check(result,graph,key):
    require(result['graph']==key==sha(graph.binary()),'implementation mismatch')


def read(db,tag,key,j):
    value=db.execute('select payload from vertices where parent=? and graph=? and trial=?',
                    (tag,key,j)).fetchone()
    if value:return json.loads(zlib.decompress(value[0]))


def stage(db,tag,vertices,graphs,platform,repeats,level,stop):
    g0=graphs[vertices['base']['hash']]
    summaries=[]
    for j in range(repeats):
        trial={}
        for k in ORDER:
            key=vertices[k]['hash']
            q=read(db,tag,key,j)
            if q is None:
                if stop:return
                q=run(g0,graphs[key],platform)
                check(q,graphs[key],key)
                with db:db.execute('insert into vertices values(?,?,?,?)',
                              (tag,key,j,zlib.compress(raw(q),3)))
            check(q,graphs[key],key)
            trial[k]=q
            y=q.get('physical',{})
            print(level,j,k,approved(q),q.get('result_impl',{}).get('area'),
                  y.get('area'),y.get('slack'),round(q.get('cpu',0),2),
                  y.get('error') or q.get('reason',''),flush=True)
        summaries.append(trial)
    return summaries


def assess(trials):
    if not trials or any(not approved(v) for row in trials for v in row.values()):return 'unverified'
    for k,r in trials[0].items():
        for other in trials[1:]:
            for attr in ['area','slack','source','side','mapped','routed.v','routed.def','extraction']:
                if r['physical'][attr]!=other[k]['physical'][attr]:return 'inconsistent'
    return contrasts([trials[0][k]['physical']['area'] for k in ORDER])


def execute(a):
    book=load(a.book)
    lib=library()
    db=result_db(a.db,settings(book,a.platform))
    start=cpu()
    for f in a.fold:
        n=0
        costs=Counter()
        for i,r in enumerate(book['parts'][f][:a.end]):
            if i<a.start or (a.take and i not in a.take):continue
            c=instance(r)
            witness=identify(c,lib)
            if not witness:continue
            n+=1
            if (n-1)%a.lanes!=a.lane:continue
            info,group=quartet(c,r['width'],witness,lib)
            trial=stage(db,r['digest'],info,group,a.platform,a.repeats,f+' '+str(i),a.stop)
            if not trial:continue
            m=assess(trial)
            print('result',f,i,m,flush=True)
            if isinstance(m,dict):
                costs.update(verified=1,strict=int(m['strict']),gain=m['gain']*100)
            else:costs.update({m:1})
            costs.update(pairs=1)
        print('completed',f,dict(costs),round(cpu()-start,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','db','platform'):p.add_argument(k,type=Path)
    p.add_argument('--fold',choices=['train','selection'],nargs='+',default=['selection'])
    p.add_argument('--stop',action='store_true')
    p.add_argument('--take',type=int,nargs='+')
    for k,v in dict(lane=0,lanes=1,repeats=1,start=0,end=32).items():
        p.add_argument('--'+k,type=int,default=v)
    execute(p.parse_args())
