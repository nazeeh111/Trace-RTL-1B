"""Build and verify conditional action traces from complete measured trees.

Each source question contributes one tree, including a stop alternative
at each state. Missing descendants are not padded into apparent wins.
A retained byte-identical design stays available at the second step.
"""
from program_state import (describe,action,Path,Problem,Solution,check,hashlib,
                Counter,np,encode_expr,decode_expr,openings,PAIRS)
import program_state
import two_holes
import json,sqlite3,zlib,argparse,time
from collections import defaultdict
from contextlib import closing

WIDTH=4


def sha(data):return hashlib.sha256(data).hexdigest()


def raw(data):return json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def code():return sha(Path(__file__).read_bytes()+program_state.code().encode())


def sol(z):return Solution(tuple(map(tuple,z[0])),tuple(z[1]))


def checked(source,expected=None):
    db=sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True,timeout=60.)
    blob=db.execute('select stamp from settings where i=0').fetchone()[0]
    info=json.loads(blob)
    check(info['first']==4 and info['second']==2 and info['cap']==2 and
          info['fold'] in ('fit','dev') and (not expected or sha(raw(info))==expected),
          'wrong intervention archive')
    return db,info


def records(db,info,limit):
    stop=info['items'] if limit==0 else limit
    step=info['batch']
    check(0<stop<=info['items'] and (stop==info['items'] or stop%step==0),'sample size')
    seen=set()
    for i in range(0,stop,step):
        hit=db.execute('select hash,payload from batches where i=?',(i,)).fetchone()
        check(hit is not None,'incomplete trace group '+str(i))
        h,body=hit
        check(sha(body)==h,'trace digest')
        rec=json.loads(zlib.decompress(body))
        check(rec['i']==i and len(rec['rows'])==min(step,stop-i),'batch range')
        for row in rec['rows']:
            sig=row['key']
            check(sig==sha(raw([row['pins'],row['allowed']])) and sig not in seen and
                  ((row['group']//8%5==4)==(info['fold']=='dev')),'split identity')
            seen.add(sig)
            yield row,rec['price']
    check(len(seen)==stop,'coverage')


def value(price,handle):
    area,slack,key=price[handle] if handle else (0.,2.,'-')
    check(0<=area<2000 and -100<slack<=2 and (not handle or len(key)==64),'invalid measurement')
    return area if slack>=0 else -1.


def one(p,w,base,choices,price,level,audit=True):
    info=describe(p,w)
    links={(h.i,h.j):j for j,h in enumerate(info.rows)}
    check(len(links)==len(info.rows) and 1<=len(choices)<=WIDTH,'arity')
    # Costs are separate from the representation and only used for supervision.
    labels=np.full(WIDTH,-1,np.int8)
    steps=np.full((WIDTH,3,4),-1,np.int8)
    utility=np.zeros((WIDTH,4),np.float32)
    changed=np.zeros((WIDTH,4),np.int8)
    for i,z in enumerate(choices):
        j=links[tuple(z['at'])]
        h=info.rows[j]
        rule=tuple(z['move'])
        program=sol(z['gate'])
        check((h.removed,h.freedom,h.coupled)==(z['removed'],z['free'],z['joint']) and
              two_holes.splice(p,w,h,rule)==program,'trajectory broke')
        if audit:
            check(rule in two_holes.joined(h,cap=2,seed=9187)[0],'edit outside neighborhood')
        labels[i]=j
        steps[i]=action(rule)
        check(tuple(map(encode_expr,steps[i]))==rule[:3],'representation round trip')
        measured=value(price,z['graph'])
        descendants=[value(price,e['graph']) for e in z.get('children',())]
        best=min((v for v in [measured,*descendants] if v>=0),default=-1.)
        check(level==0 or not descendants,'unexpected horizon')
        utility[i]=[measured,best,z['flow'][0]*.266,program.charge()]
        changed[i]=[rule[3],int(rule[0]!=two_holes.ABSENT),len(program.gates)-len(w.gates),
                    len(descendants)]
    check(base>=0,'unqualified baseline')
    return dict(**info.data(),labels=labels,steps=steps,utility=utility,change=changed,
                base=np.float32(base),level=np.int8(level))


def contexts(row,price,audit):
    x,y=tuple(row['pins']),tuple(row['allowed'])
    p=Problem(x,y,y[0]|y[1]|y[2]|y[3])
    z=sol(row['program']).verify(p)
    choices=row['actions']
    base=value(price,row['source'])
    if not choices:return
    yield one(p,z,base,choices,price,0,audit)
    for i,q in enumerate(choices):
        if not q['children']:continue
        cost=value(price,q['graph'])
        if cost<0:continue
        yield one(p,sol(q['gate']),cost,q['children'],price,1,audit)


def pack(rows):
    data={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    for name in ('nodes','pair'):data[name]=data[name].astype('<f2')
    return data


def report(group):
    A=group['labels']>=0
    old=group['base'][:,None]
    direct,late=group['utility'][:,:,0],group['utility'][:,:,1]
    valid=A&(direct>=0)
    followed=valid&(late>=0)
    best=np.where(valid,direct,old).min(1,keepdims=True)
    root=(group['level']==0)[:,None]
    detour=followed&(old<direct)&(late<np.minimum(old,best))
    return dict(examples=len(A),actions=int(A.sum()),roots=int(root.sum()),
            ineligible=int((A&~valid).sum()),eligible=int(valid.sum()),
            strict=int(((group['change'][:,:,0]&3)==3).sum()),
            delayed=int((followed&(late<direct)).sum()),
            pivotal=int((followed&(late<np.minimum(old,best))).any(1).sum()),
            detours=int(detour.any(1).sum()))


def checksum(data):
    h=hashlib.sha256()
    for key,d in sorted(data.items()):
        h.update(raw([key,str(d.dtype),list(d.shape)]))
        h.update(d.tobytes())
    return h.hexdigest()


def bundle(a):
    t=time.process_time()
    db,info=checked(a.source,a.identity)
    check(1<=a.block<=512,'block')
    audit=a.audit
    header=dict(source=info,size=a.n or info['items'],engine=code(),block=a.block,audit=audit)
    print('header',sha(raw(header)),sha(raw(info)),flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    pending=[]
    prefix=[]
    counts=Counter()
    paths={}
    def save():
        k=len(paths)
        key=f'block-{k:05d}.npz'
        name=a.out/key
        if pending:
            group=pack(pending)
            fees=report(group)
        else:
            group={}
            fees={}
        matrix=checksum(group)
        meta=dict(questions=prefix,config=header,fees=fees,matrix=matrix)
        data=raw(meta)
        if name.exists():
            archive,old=load(name)
            check(data==raw(old) and checksum(archive)==matrix,'different reconstruction')
        else:
            tmp=name.with_suffix('.writing')
            with tmp.open('wb') as f:np.savez_compressed(f,header=np.frombuffer(data,np.uint8),**group)
            tmp.replace(name)
        paths[key]=sha(name.read_bytes())
        counts.update(fees)
        pending.clear()
        prefix.clear()
        if k%4==0:print('stored',k,dict(counts),round(time.process_time()-t,4),flush=True)
    with closing(db):
        for row,price in records(db,info,a.n):
            cases=list(contexts(row,price,audit))
            pending.extend(cases)
            prefix.append([row['key'],len(cases)])
            if len(prefix)==a.block:save()
        if prefix:save()
    config=raw(dict(header=header,counts=counts,files=paths))+b'\n'
    index=a.out/'manifest.json'
    check(not index.exists() or index.read_bytes()==config,'different data manifest')
    if not index.exists():
        tmp=index.with_suffix('.pending')
        tmp.write_bytes(config)
        tmp.replace(index)
    print('summary',sha(config),dict(counts),time.process_time()-t,flush=True)


def load(path):
    with np.load(path,allow_pickle=False) as obj:
        header=json.loads(obj['header'].tobytes())
        group={k:obj[k] for k in obj.files if k!='header'}
    check(header['config']['engine']==code() and checksum(group)==header['matrix'] and
          (report(group) if group else {})==header['fees'],'corrupt state data')
    return group,header


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--identity',required=True)
    ap.add_argument('--block',type=int,default=64)
    ap.add_argument('--n',type=int,default=0)
    ap.add_argument('--audit',action='store_true')
    bundle(ap.parse_args())

