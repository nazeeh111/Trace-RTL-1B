"""Reconstruct fixed two-stage edit trees and audit their paired implementation labels.

The plan file contains every sampled action but no outcome. Its keys and
ordering are reconstructed from the sealed roster and the grammar. Local
and decoder-inclusive costs are separate files with the same manifest.
"""
import enclose as enc
from enclose import (read,raw,sha,Path,check,task,solution,freeze,Counter,resource,
                     json,cpu,argparse,token)
from types import SimpleNamespace
from contextlib import closing
import gzip,sqlite3,os


ROSTER='2837cb28d6cb8b8630873b3cd64b209ca6f180b32ae7201a3afa37271772a792'
ARCHIVES={
    'fit':('175e6601367c242525a437f83006942354b8233b5e3cea9512ceffc610dc33e4',
           'a540afa5df2254d952e2114454571f089c5ea99a686a4fbd2faf7f9de78fe0dd'),
    'dev':('3c077bbce434ba422f56c5b2cf9963b0c7aec047db34582dca407a3dc901a34e',
           'b5cb4bfdc466d4b1d0a5c7112dc9f89c1d90c6009bc4acbc9b450e76ca914a38')}
N={'fit':1024,'dev':256}
CONFIG=SimpleNamespace(cap=2,first=4,second=2)


def code():
    return sha(Path(__file__).read_bytes()+enc.code().encode())


def dump(path,body):
    data=raw(body)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        check(gzip.decompress(path.read_bytes())==data,'changed archive '+path.name)
    else:
        tmp=path.with_suffix('.'+str(os.getpid())+'.writing')
        with tmp.open('wb') as f:f.write(gzip.compress(data,6,mtime=0))
        tmp.replace(path)
    return sha(data)


def load(path):
    b=gzip.decompress(path.read_bytes())
    return json.loads(b),sha(b)


def tree(r):
    # Only structural keys and stimulus information survive. No cost or
    # label can reach a policy. Preserve duplicate reached states for
    # attribution but never sell an identical complete graph twice.
    p=task((r['pins'],r['allowed']))[1]
    w=solution(r['program'])
    u,v=w.run(p)
    check(sum(r['allowed'])==p.mask and p.valid(u,v),'deterministic outputs')
    cells=[]
    def put(parent,z,program,graph):
        if parent>=0:choice={k:z[k] for k in ('at','move','method','flow','joint','free','removed')}
        else:choice=dict(flow=r['base_flow'])
        gate=solution(program).verify(p)
        check(gate.run(p)==(u,v),'changed output')
        cells.append(dict(**choice,parent=parent,gate=program,isolated=z['open'],
                          graph=graph,full=z['full']))
    put(-1,r,r['program'],r['source'])
    for action in r['actions']:put(0,action,action['gate'],action['graph'])
    for j,action in enumerate(r['actions'],1):
        for c in action['children']:put(j,c,c['gate'],c['graph'])
    return dict(key=r['key'],origin=r['group'],x=r['pins'],y=r['allowed'],cells=cells)


def edges(row):
    previous=[q['parent'] for q in row['cells']]
    return [[j for j,h in enumerate(previous) if h==i] for i in range(len(previous))]


def plan(folder,fold):
    obj,h=load(folder/('plan-'+fold+'.json.gz'))
    check(obj['engine']==code() and obj['fold']==fold and obj['roster']==ROSTER
          and len(obj['rows'])==N[fold]==len(set(r['key'] for r in obj['rows'])),'wrong plan')
    return obj['rows'],h


def costs(folder,fold,identity,scope):
    obj,h=load(folder/(scope+'-'+fold+'.json.gz'))
    index={'local':0,'decoded':1}[scope]
    check(obj['plan']==identity and obj['archive']==ARCHIVES[fold][index] and
          len(obj['labels'])==N[fold],'wrong implementation record')
    return obj['labels'],h


def archive(path,expected,fold,rows):
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    with closing(db):
        s=json.loads(db.execute('select stamp from settings where i=0').fetchone()[0])
        check(sha(raw(s))==expected and s['questions']==sha(raw(rows)) and
              s['fold']==fold and s['items']==N[fold] and s['batch']==8 and
              len(rows)==N[fold] and s['code']==enc.code() and s['data']==ROSTER,
              'unknown implementation archive')
        idx=range(0,len(rows),8)
        check([a for a, in db.execute('select i from batches order by i')]==list(idx),'coverage')
        for i in idx:
            rec=read(db,i)
            check(rec['i']==i and rec['source']==sha(raw(rows[i:i+8])),'root keys')
            yield rec


def attest(a):
    freeze()
    t=cpu()
    root=enc.roster(a.roster,ROSTER,a.fold)
    tasks=[root[j:j+8] for j in range(0,len(root),8)]
    computed=[]
    coverage=Counter()
    independent=a.rebuild
    for k,item in enumerate(tasks):
        local,graphs,stats=enc.grow(item,CONFIG)
        decoded,complete,counter=enc.fresh(local)
        coverage.update(counter)
        coverage.update(isolated_graphs=len(graphs),graphs=len(complete))
        computed.append((local,decoded))
        if k%16==15 or k==0:
            print('trees',a.fold,k+1,dict(coverage),round(cpu()-t,4),resource.getrusage(0).ru_maxrss,
                  flush=True)
    rows=[tree(r) for _,d in computed for r in d]
    handle=dump(a.out/('plan-'+a.fold+'.json.gz'),
                dict(engine=code(),roster=ROSTER,fold=a.fold,rows=rows))
    print('structure',handle,len(rows),round(cpu()-t,4),flush=True)
    for j,(path,scope) in enumerate([(a.local,'local'),(a.decoded,'decoded')]):
        if not path:continue
        digest=ARCHIVES[a.fold][j]
        groups=archive(path,digest,a.fold,root)
        labels=[]
        counts=Counter()
        for k,(rec,x) in enumerate(zip(groups,computed,strict=True)):
            check(raw(rec['rows'])==raw(x[j]),'edit drift')
            price=rec['price']
            used=set()
            for g in rows[k*8:k*8+8]:
                states=[]
                for c in g['cells']:
                    key=c['graph' if j else 'isolated']
                    if key:
                        y=price[key]
                        check(len(y)==3 and 0<y[0]<2000 and -100<y[1]<=2 and len(y[2])==64,'quote')
                        used.add(key)
                    else:y=[0.,2.,None]
                    states.append(y)
                labels.append(states)
                counts.update(measurements=len(states),late=sum(y[1]<0 for y in states))
            check(used==set(price),'missing or unused measurements')
            counts.update(graphs=len(used),map_cpu=rec['map_cpu'],total_cpu=rec['cpu'])
            if independent and k==0:
                local,graphs,_=enc.grow(tasks[k],CONFIG)
                if j:_,graphs,_=enc.fresh(local)
                repeat=enc.prices(graphs,31)
                check(raw(repeat)==raw(price),'changed mapping after rebatching')
                counts.update(remapped=len(repeat))
        key=dump(a.out/(scope+'-'+a.fold+'.json.gz'),
                 dict(archive=digest,plan=handle,labels=labels))
        print('measurements',a.fold,scope,key,dict(counts),round(cpu()-t,3),flush=True)
    print('complete',a.fold,round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('roster','out'):ap.add_argument(k,type=Path)
    ap.add_argument('--fold',choices=('fit','dev'),required=True)
    for k in ('local','decoded'):ap.add_argument('--'+k,type=Path)
    ap.add_argument('--rebuild',action='store_true',help='also remap the first batch in a different block size')
    attest(ap.parse_args())
