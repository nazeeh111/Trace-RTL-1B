"""Roll out paired reconstructions and measure the unpruned first step.

Use V4's original question split, one start per distinct root. The start
is the cheapest static cut cover in its prior library, with no access to
the paid area of any member. Each treatment can see the starts. Unroll the
first two transformations, then measure all visited vertices including
the start. This is training by exhaustive costs within a sampled action
tree. No reinforcement update, policy or outcome is used to select rows.
"""
from circuits import (Path,sha,raw,check,cpu,resource,Counter,freeze,argparse,json,
    open_source,task,digest,obtain,sqlite3,solution,portable,zlib)
from proposals import tools,prices,verify_word,create,commit,read,graph
from local_moves import branches,neighbors,token
from cutmap import mapcuts
import circuits,cutmap,local_moves
from contextlib import closing
from collections import defaultdict


def code():
    return sha(Path(__file__).read_bytes()+(local_moves.code()+cutmap.code()+circuits.code()).encode())


def roots(path,fold):
    c=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    with closing(c):
        cfg=json.loads(c.execute('select body from config where i=0').fetchone()[0])
        check(cfg['source']==circuits.code(),'changed archive')
        rows=[]
        for i in range(0,cfg['stop'],8):
            block=obtain(c,i)
            check(block is not None,'missing slice')
            if (i//8%5==4)!=(fold=='dev'):continue
            for r in block['rows']:
                sig,parent,t,x,y,items=r
                if t!=0:continue
                check(sig==parent==sha(raw([x,y])) and items and
                      all(it[-1]==0 for it in items),'not an original question')
                m=y[0]|y[1]|y[2]|y[3]
                check(m%15==0 and x[:2]==[10*(m//15),12*(m//15)] and
                      all(not ((q^(q>>1))&(7*(m//15))) for q in x[2:]),'invalid word replication')
                rows.append([sig,i,x,y,[a[0] for a in items]])
        check(rows and len(rows)==len(set(r[0] for r in rows)),'duplicate or empty fold')
        return sorted(rows,key=lambda r:sha(raw(['two-hole',r[0]]))),digest(c)


def grow(data,a):
    vertices={}
    stats=Counter()
    rows=[]
    def forward(t):
        key=sha(t.binary())
        vertices[key]=t
        return key
    def record(p,w):
        verify_word(p,w,p.inputs[:2])
        g=graph(len(p.inputs),w,4)
        return forward(g) if g is not None else None
    for key,group,x,y,progs in data:
        p=task((x,y))[1]
        n=len(x)
        start=[solution(r) for r in progs]
        static=mapcuts([(n,w) for w in start])
        i=min(range(len(start)),key=lambda j:(static[j,0],start[j].charge(),token(n,start[j])))
        w=start[i]
        original=record(p,w)
        options=neighbors(p,w,mapcuts,a.cap,stats=stats)
        frontier=[]
        all_first={token(n,z.child) for z in options}
        for name,action in branches(w,options,a.first):
            z=action.child
            root=record(p,z)
            second=neighbors(p,z,mapcuts,a.cap,exclude=(token(n,w),),stats=stats)
            desc=[]
            for kind,b in branches(z,second,a.second):
                goal=record(p,b.child)
                desc.append(dict(b.record(),method=kind,graph=goal,
                        off_first=int(b.tag not in all_first)))
            frontier.append(dict(action.record(),method=name,graph=root,children=desc))
        check(len(frontier)==min(a.first,len(options)),'branch cardinality')
        rows.append(dict(key=key,group=group,pins=x,allowed=y,program=portable(w),source=original,
              start=i,base_flow=static[i].tolist(),alternatives=len(options),actions=frontier))
    return rows,vertices,stats


def parents(record):
    for r in record['rows']:
        def area(g):
            if g is None:return 0.
            v=record['price'][g]
            return v[0] if v[1]>=0 else float('inf')
        a=area(r['source'])
        yield r,a,[(q,area(q['graph']),[area(w['graph']) for w in q['children']])
                   for q in r['actions']]


def tally(record):
    count=Counter(graphs=len(record['price']),cpu=record['cpu'],mapping=record['map_cpu'])
    for r,a,opts in parents(record):
        check(a<float('inf'),'late base')
        direct=min([a,*[b for q,b,ys in opts]])
        best=min([direct,*[v for q,b,ys in opts for v in ys]])
        gain=lambda v:0 if a<=0 else 100*(1-v/a)
        count.update(n=1,active=int(bool(opts)),wins=int(best<a),direct=int(direct<a),
                lower=int(best<direct),immediate_gain=gain(direct),two_gain=gain(best),
                branches=len(opts),tested=r['alternatives'])
        escape=False
        for q,b,ys in opts:
            count.update(extended=len(ys),worse=int(a<b<float('inf')),
                jointly_required=int(q['move'][-1]&3==3))
            for child,v in zip(q['children'],ys,strict=True):
                found=(a<b<float('inf') and v<direct)
                count.update(outside=int(child['off_first']),escaped=int(found))
                escape|=found
        count.update(detours=int(escape))
    return count


def run(a):
    freeze()
    t=cpu()
    tasks,stamp=roots(a.data,a.fold)
    check(1<=a.cap<=16 and 2<=a.first<=12 and 1<=a.second<=8 and
          0<=a.shard<a.stride<=16 and a.batch in (4,8,16,32) and a.stop>=0,'rollout configuration')
    cfg=dict(code=code(),data=stamp,fold=a.fold,questions=sha(raw(tasks)),items=len(tasks),
              tools=tools(),cap=a.cap,first=a.first,second=a.second,batch=a.batch)
    print('setup',sha(raw(cfg)),len(tasks),round(cpu()-t,3),flush=True)
    db=create(a.out,cfg)
    total=Counter()
    try:
        for i in range(a.batch*a.shard,len(tasks),a.batch*a.stride):
            if a.stop and i>=a.stop:break
            group=tasks[i:i+a.batch]
            keys=sha(raw(group))
            r=read(db,i)
            if r is None:
                start=cpu()
                rows,graphs,stats=grow(group,a)
                mid=cpu()
                price=prices(graphs,48)
                r=dict(i=i,source=keys,rows=rows,stats=dict(stats),price=price,
                       cpu=cpu()-start,map_cpu=cpu()-mid)
                commit(db,i,r)
            check(r['i']==i and keys==r['source'],'different start or slice')
            total.update(tally(r))
            if i<64 or (i//a.batch//a.stride)%8==7:
                print(i,{k:round(v,4) for k,v in total.items()},round(cpu()-t,4),
                      resource.getrusage(0).ru_maxrss,flush=True)
        print('done',dict(total),round(cpu()-t,4),flush=True)
    finally:db.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('data','out'):ap.add_argument(k,type=Path)
    ap.add_argument('--fold',choices=['fit','dev'],required=True)
    for k,v in dict(cap=2,first=4,second=2,batch=8,shard=0,stride=1,stop=0).items():
        ap.add_argument('--'+k,type=int,default=v)
    run(ap.parse_args())

