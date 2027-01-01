"""Counterfactual pairs with a common decoder and fully specified outputs.

Tighten the training relation to the exact two output functions of the
static starting program. Deduplicate by the set of operation functions
before expanding any rewrite. Charge both isolated and decoded versions
of the very same trajectory. Never expose either measurement at search.
"""
import journeys
from journeys import (roots,task,sha,raw,Path,check,cpu,resource,Counter,freeze,argparse,
        json,solution,portable,verify_word,tools,prices,create,read,commit,grow,tally,mapcuts,token)
import lift_word
from map_cost import axes,validate,stamp
from copy import deepcopy
from functools import lru_cache


def code():
    return sha(Path(__file__).read_bytes()+(journeys.code()+lift_word.code()+stamp()).encode())


def deterministic(src):
    sig,group,x,y,progs=src
    p=task((x,y))[1]
    n=len(x)
    z=[solution(prog) for prog in progs]
    cost=mapcuts([(n,w) for w in z])
    i=min(range(len(z)),key=lambda j:(cost[j,0],z[j].charge(),token(n,z[j])))
    w=z[i].verify(p)
    u,v=w.run(p)
    truth=[(p.mask^u)&(p.mask^v),u&(p.mask^v),(p.mask^u)&v,u&v]
    check(sum(truth)==p.mask and p.mask==(1<<p.mask.bit_length())-1 and
          p.mask.bit_length()%4==0,'specification')
    family=tuple(sorted(set(((u>>j)&15,(v>>j)&15) for j in range(0,p.mask.bit_length(),4))))
    return family,[sha(raw([x,truth])),group,x,truth,[portable(w)]],sig


def prepare(data,target,n,m):
    digest=None
    families=set()
    out={}
    seen=Counter()
    for fold,count in [('fit',n),('dev',m)]:
        rows,s=roots(data,fold)
        check(not digest or digest==s,'moving data')
        digest=s
        dest=[]
        for row in rows:
            family,q,sig=deterministic(row)
            if family in families:
                seen[fold+'_duplicate']+=1
                continue
            if len(family)<2 or len(q[4][0][0])<2:
                seen[fold+'_small']+=1
                continue
            families.add(family)
            dest.append([family,q,sig])
            if len(dest)==count:break
        check(len(dest)==count,'insufficient independent tasks')
        out[fold]=dest
    result=dict(data=digest,engine=code(),counts=seen,folds=out)
    encoded=raw(result)
    check(not target.exists() or target.read_bytes()==encoded,'changed roster')
    tmp=target.with_suffix('.part')
    tmp.write_bytes(encoded)
    tmp.replace(target)
    print('roster',sha(encoded),len(families),dict(seen),flush=True)


def roster(file,digest,fold):
    b=file.read_bytes()
    book=json.loads(b)
    check(sha(b)==digest and book['engine']==code(),'unknown closed roster')
    used=set()
    for name,items in book['folds'].items():
        for family,(key,i,x,y,progs),source in items:
            k=raw(family)
            check(k not in used and key==sha(raw([x,y])) and len(progs)==1 and
                  (i//8%5==4)==(name=='dev') and len(source)==64,'overlap or split')
            used.add(k)
            check(raw(deterministic((key,i,x,y,progs))[:2])==raw([family,[key,i,x,y,progs]]),
                  'source reference')
    return [row for _,row,_ in book['folds'][fold]]


@lru_cache(128)
def truth_tables(u,v,plan):
    # Each opcode occupies a full 256-row block of input assignments.
    _,cols=axes(8)
    out=[]
    for lane in range(4):
        a,b=cols[2*lane:2*lane+2]
        masks=((((1<<256)-1)^a)&~b,a&~b,b&~a,a&b)
        for y in (u,v):
            column=0
            for op,idx in enumerate(plan):
                part=sum(val for j,val in enumerate(masks) if (y>>(4*idx+j))&1)
                column|=part<<(op*256)
            out.append(column)
    return tuple(out)


def close_graph(p,w,reference):
    """Verify every external assignment before reducing output aliases."""
    verify_word(p,w,p.inputs[:2])
    check(w.run(p)==reference,'observable mismatch')
    g,plan=lift_word.generate(p,w,4)
    expected=truth_tables(*reference,tuple(plan))
    mask,cols=axes(g.n)
    state=[0,*cols]
    def get(x):return state[x>>1]^(mask if x&1 else 0)
    for a,b in g.gates[g.n+1:]:state.append(get(a)&get(b))
    check(tuple(map(get,g.out))==expected,'failed external assignment')
    original=sha(g.binary())
    # Keep every primary port in the proved version. Only the surrogate
    # measurement ignores constants, wires and repeated output functions.
    costs={}
    trivial={0,mask,*cols}
    for value,output in zip(expected,g.out,strict=True):
        if value not in trivial:costs.setdefault(value,output)
    g.out=list(costs.values())
    return (validate(g.prune(),tuple(costs)) if costs else None),original,len(plan)*256


def fresh(record):
    isolated=deepcopy(record)
    graphs={}
    count=Counter()
    def put(src,w,q,where):
        g,key,n=close_graph(p,w,ref)
        count.update(programs=1,assignments=n)
        q['full']=key
        q['open']=src
        q[where]=None
        if g is not None:
            h=sha(g.binary())
            graphs[h]=g
            q[where]=h
    for r in isolated:
        p=task((r['pins'],r['allowed']))[1]
        w=solution(r['program'])
        ref=w.run(p)
        put(r['source'],w,r,'source')
        for q in r['actions']:
            for change in [q,*q['children']]:
                put(change['graph'],solution(change['gate']),change,'graph')
    return isolated,graphs,count


def execute(a):
    freeze()
    t=cpu()
    if a.prepare:
        prepare(a.input,a.output,a.n,a.dev)
        print('cpu',cpu()-t,resource.getrusage(0).ru_maxrss,flush=True)
        return
    check(a.identity and a.fold in ('fit','dev') and a.local and a.local!=a.output and
          a.batch in (4,8,16) and 0<=a.shard<a.stride<=8 and a.stop>=0,'inputs')
    group=roster(a.input,a.identity,a.fold)
    cfg=dict(code=code(),data=a.identity,fold=a.fold,questions=sha(raw(group)),items=len(group),
             tools=tools(),cap=2,first=4,second=2,batch=a.batch)
    a.cap,a.first,a.second=2,4,2
    plans=[dict(cfg,decoder=flag) for flag in (False,True)]
    print('setup',*[sha(raw(z)) for z in plans],len(group),round(cpu()-t,3),flush=True)
    db=[create(f,k) for f,k in zip((a.local,a.output),plans)]
    stats=[Counter(),Counter()]
    try:
        for i in range(a.shard*a.batch,len(group),a.batch*a.stride):
            if a.stop and i>=a.stop:break
            chunk=group[i:i+a.batch]
            key=sha(raw(chunk))
            for j,c in enumerate(db):
                result=read(c,i)
                if result is None:
                    start=cpu()
                    if j==0:rows,graphs,extra=grow(chunk,a)
                    else:rows,graphs,extra=fresh(original['rows'])
                    mid=cpu()
                    values=prices(graphs,48)
                    result=dict(i=i,source=key,rows=rows,price=values,cpu=cpu()-start,
                                map_cpu=cpu()-mid,stats=dict(extra))
                    tally(result)
                    commit(c,i,result)
                check(result['i']==i and result['source']==key,'group')
                if j==0:original=result
                stats[j].update(tally(result))
            if i<64 or (i//a.batch//a.stride)%4==3:
                print('slice',i,[{k:round(v[q],5) for k,q in (
                        ('n','n'),('win','wins'),('worse','worse'),('detour','detours'),
                        ('best','two_gain'),('direct','immediate_gain'),('cpu','cpu'))}
                        for v in stats],round(cpu()-t,3),resource.getrusage(0).ru_maxrss,flush=True)
        print('done',[dict(v) for v in stats],round(cpu()-t,4),flush=True)
    finally:
        for c in db:c.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('input','output'):ap.add_argument(k,type=Path)
    ap.add_argument('--prepare',action='store_true')
    ap.add_argument('--fold',choices=('fit','dev'))
    ap.add_argument('--identity')
    ap.add_argument('--local',type=Path)
    for k,v in dict(n=1024,dev=256,batch=8,stop=0,stride=1,shard=0).items():
        ap.add_argument('--'+k,type=int,default=v)
    execute(ap.parse_args())
