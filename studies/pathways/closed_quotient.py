"""Compress symmetric lanes and derive checked phase-aware gate descriptors.

Every leaf represents the same wire type at one bit position. Shared
opcode signals occur once and data cones occur once per replica. The
quotient preserves the original gate count by weighting each retained
vertex by its actual number of copies. A cell-flow estimator and its
independently validated pin-level choices are available to all methods.
"""
from closed_tree import (enc,code as tree_code,Path,task,solution,sha,raw,check,plan,
                         Counter,cpu,resource,freeze,argparse,json)
from cutmap import matches,code as cut_code
from map_cost import axes
from functools import lru_cache
import ctypes as C
import numpy as np
import math,os,subprocess,tempfile


HERE=Path(__file__).resolve().parent
FLOW=HERE/'closed_flow.cpp'
S=26
T=16
K=16
D=S+T+K
PASSES=5


def code():
    return sha(Path(__file__).read_bytes()+FLOW.read_bytes()+(tree_code()+cut_code()).encode())


@lru_cache(1)
def kernel():
    with tempfile.TemporaryDirectory() as t:
        dest=Path(t)/'cells.so'
        subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','-fPIC','-shared',
                        '-O3','-fno-fast-math',str(FLOW),'-o',str(dest)],check=True)
        lib=C.CDLL(str(dest))
        buf=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
        lib.laneprices.argtypes=[C.c_int,C.c_int,buf]+[C.c_int]*4+[buf]*4
        lib.laneprices.restype=C.c_int
        return lib


@lru_cache(1)
def prices():
    patterns,inv=matches()
    return {(d,t,k):a for d,t,k,a in patterns.tolist()},inv


def quotient(g):
    n=g.n-6
    check(3<=n<=8,'unsupported decoder')
    alias=[0,1,2,1,2,1,2,1,2,*range(3,n+1)]
    parts=[None]*(n+1)
    multiplicity=[0,4,4]+[1]*(n-2)
    def lit(z):return 2*alias[z>>1]+(z&1)
    vertices={}
    for a,b in g.gates[g.n+1:]:
        x,y=sorted((lit(a),lit(b)))
        check(0<x>>1<y>>1,'degenerate folded gate')
        if (x,y) not in vertices:
            vertices[x,y]=len(parts)
            multiplicity.append(0)
            parts.append((x,y))
        key=vertices[x,y]
        multiplicity[key]+=1
        alias.append(key)
    roots=list(dict.fromkeys(map(lit,g.out)))
    check(sum(multiplicity[n+1:])==g.score()[0] and all(1<=v<=4 for v in multiplicity[1:]),
          'incorrect replication')
    return n,parts,multiplicity,roots


def audit(n,parts,w,roots,certificate,tally):
    # Verify cell functions with independent variables on cut leaves.
    # A conservative shared inverter is charged on each physical copy.
    units,invoice=prices()
    demands=Counter(roots)
    cost=0
    for i in range(len(parts)-1,0,-1):
        mask,refs,cuts,alt,d,a,b,c,e,phase,rate,inv=certificate[i-1]
        pos,neg=demands[2*i],demands[2*i+1]
        check(refs==pos+neg and mask==int(pos>0)+2*int(neg>0),'wrong fanout')
        check(phase in (0,1) and inv==((mask>>(1-phase))&1),'phase invoice')
        if not refs:
            check(d==rate==inv==0,'charge for unused gate')
            continue
        cost+=w[i]*(rate+invoice*inv)
        if i<=n:
            check(d==rate==phase==0,'primary input binding')
            continue
        leaves=(a,b,c,e)[:d]
        check(2<=d<=4 and len(set(z>>1 for z in leaves))==d and
              all(0<z>>1<i for z in leaves),'cut order')
        world,x=axes(d)
        f={z>>1:t for z,t in zip(leaves,x,strict=True)}
        def lookup(q):return f[q>>1]^(world if q&1 else 0)
        for k in range(n+1,i+1):
            u,v=parts[k]
            if k not in f and u>>1 in f and v>>1 in f:f[k]=lookup(u)&lookup(v)
        phases=sum((z&1)<<j for j,z in enumerate(leaves))
        fn=f[i]^(world if phase else 0)
        check(units.get((d,fn,phases))==rate,'unrecognized liberty cut')
        demands.update(leaves)
    check(cost==tally,'static cell accounting')


def cover(n,parts,w,roots,validate=True):
    m=len(parts)-1
    check(n<=m<=128 and 1<=len(roots)<=8,'quotient domain')
    obs=np.zeros((m,3),np.int32)
    obs[:,0]=w[1:]
    if m>n:obs[n:,1:]=parts[n+1:]
    pins=np.asarray(roots,np.int32)
    proof=np.zeros((m,12),np.int32)
    history=np.zeros(PASSES,np.int32)
    table,inv=matches()
    result=kernel().laneprices(len(table),int(inv),table,m,n,len(roots),PASSES,obs,pins,proof,history)
    check(result==history.min()>=0 and np.all(history>=0),'area flow failure')
    witness=proof.tolist()
    if validate:audit(n,parts,w,roots,witness,result)
    return int(result),history.tolist(),witness


def describe(g,validate=True):
    n,parts,w,roots=quotient(g)
    result,history,cells=cover(n,parts,w,roots,validate)
    mask,ins=axes(n)
    m=len(parts)-1
    world=mask.bit_count()
    def frac(z):return z.bit_count()/world
    values=[0,*ins]
    def literal(q,now):return now[q>>1]^(mask if q&1 else 0)
    support=[0]+[1<<i for i in range(n)]
    deps=[0]+[1<<i for i in range(n)]
    uses=[[] for _ in parts]
    level=[0]*(n+1)
    edge=np.zeros((m,m),np.int8)
    for k,(a,b) in enumerate(parts[n+1:],n+1):
        x,y=a>>1,b>>1
        values.append(literal(a,values)&literal(b,values))
        support.append(support[x]|support[y])
        deps.append(deps[x]|deps[y]|(1<<(k-1)))
        level.append(1+max(level[x],level[y]))
        for term in (a,b):
            ref=term>>1
            uses[ref].append((k,term&1))
            edge[k-1,ref-1]=1-2*(term&1)
    outputs=[literal(q,values) for q in roots]
    parent=[0]*len(parts)
    toward=[0]*len(parts)
    for i,z in enumerate(roots):parent[z>>1]|=1<<i
    for i in range(m,n,-1):
        for u in parts[i]:
            k=u>>1
            parent[k]|=parent[i]
            toward[k]=max(toward[k],toward[i]+1)
    flags=Counter(roots)
    global_mask=mask//15
    prepared=[]
    for i in range(1,m+1):
        v=values[i]
        a,b=parts[i] if i>n else (0,0)
        x,y=a>>1,b>>1
        users=uses[i]
        structural=[1.,w[i]/4,int(i<=n),int(i<3),int(3<=i<=n),int(i>n),
                  int(bool(support[i]&3)),(a&1)+(b&1),level[i]/16,toward[i]/16,
                  len(users)/8,sum(t for _,t in users)/8,
                  sum(w[k] for k,_ in users)/16,flags[2*i],flags[2*i+1],
                  parent[i].bit_count()/2,support[i].bit_count()/8,
                  deps[i].bit_count()/32,(support[x]&support[y]).bit_count()/8,
                  (deps[x]&deps[y]).bit_count()/16,abs(level[x]-level[y])/8,
                  len(set(z for z,_ in users))/8,
                  int(w[x]>0 and w[x]!=w[i])+int(w[y]>0 and w[y]!=w[i]),
                  len(roots)/2,(n-2)/4,int(i<=n and len(users)==0)]
        # Re-evaluate all reconvergent paths after a single internal flip.
        now=values.copy()
        now[i]^=mask
        for k in range(max(i+1,n+1),m+1):
            if deps[k]>>(i-1)&1:
                l,r=parts[k]
                now[k]=literal(l,now)&literal(r,now)
        witnesses=[literal(r,now)^orig for r,orig in zip(roots,outputs,strict=True)]
        any_bad=0
        both=mask
        for z in witnesses:
            any_bad|=z
            both&=z
        bad_word=(any_bad|(any_bad>>1)|(any_bad>>2)|(any_bad>>3))&global_mask
        # Four assignments share an opcode. Distinct bit inputs vary freely.
        delta=(v^(v>>1))&((mask//3))
        cross=(v^(v>>2))&(mask//5)
        semantics=[frac(v),frac(any_bad),frac(any_bad&v),frac(any_bad&~v),frac(both),
                   4*frac(bad_word),sum(frac(z) for z in witnesses)/len(roots),
                   min(frac(z) for z in witnesses),max(frac(z) for z in witnesses),
                   min(frac(z^v) for z in outputs),max(frac(z^v) for z in outputs),
                   2*frac(delta),2*frac(cross),frac(v&ins[0]),frac(v&ins[1]),
                   frac(literal(a,values)^literal(b,values)) if i>n else 0.]
        required,refs,ncuts,options,d,*extra=cells[i-1]
        phase,price,inv=extra[-3:]
        physical=[int(bool(required)),required&1,required>>1,int(required==3),
                  refs/8,math.log2(ncuts)/5,math.log2(1+options)/6,d/4,phase,
                  price/8,inv,sum(u&1 for u in extra[:d])/4,
                  sum(w[u>>1] for u in extra[:d])/16,
                  int(any(w[u>>1]!=w[i] for u in extra[:d])),
                  (price+inv*prices()[1])/10,int(d>0 and d<len(uses[i]))]
        check((len(structural),len(semantics),len(physical))==(S,T,K),'feature width')
        prepared.append(structural+semantics+physical)
    x=np.asarray(prepared,dtype=np.float16)
    y=np.asarray([result,history[0],history[-1],*g.score()],np.int32)
    check(x.shape==(m,D) and np.isfinite(x).all(),'invalid state')
    return x,edge,y


def candidate(row,c):
    p=task((row['x'],row['y']))[1]
    w=solution(c['gate'])
    reference=solution(row['cells'][0]['gate']).verify(p).run(p)
    g,h,_=enc.close_graph(p,w,reference)
    check(h==c['full'] and (sha(g.binary()) if g else None)==c['graph'],'graph binding')
    if g is None:return np.zeros((1,D),np.float16),np.zeros((1,1),np.int8),np.zeros(5,np.int32)
    return describe(g)


def pack(rows):
    count=Counter()
    seen={}
    programs=[]
    index=[]
    for j,row in enumerate(rows):
        for k,c in enumerate(row['cells']):
            tag=c['graph']
            if tag not in seen:
                seen[tag]=len(programs)
                programs.append(candidate(row,c))
            index.append((j,k,seen[tag]))
    count.update(parents=len(rows),programs=len(index),unique=len(programs))
    offsets=np.cumsum([0,*[len(x) for x,e,v in programs]],dtype=np.int32)
    weights=np.concatenate([x for x,e,v in programs])
    edges=np.concatenate([e.flatten() for x,e,v in programs])
    bills=np.stack([v for x,e,v in programs])
    return dict(offsets=offsets,features=weights,edges=edges,bills=bills,
                address=np.asarray(index,np.int32)),count


def checksum(data):
    import hashlib
    h=hashlib.sha256()
    for k,a in sorted(data.items()):
        h.update(raw((k,str(a.dtype),list(a.shape))))
        h.update(a.tobytes())
    return h.hexdigest()


def read_chunk(path):
    with np.load(path,allow_pickle=False) as f:
        info=json.loads(f['header'].tobytes())
        a={k:f[k] for k in f if k!='header'}
    check(info['content']==checksum(a) and info['code']==code(),'changed features')
    return a,info


def run(a):
    freeze()
    t=cpu()
    rows,h=plan(a.input,a.fold)
    count=Counter()
    a.out.mkdir(parents=True,exist_ok=True)
    files={}
    for i in range(0,len(rows),32):
        path=a.out/f'{a.fold}-{i:04d}.npz'
        header=dict(plan=h,code=code(),index=i,fold=a.fold)
        if path.exists():
            data,info=read_chunk(path)
            check(all(info[k]==v for k,v in header.items()),'different partition')
            count.update(info['summary'])
        else:
            data,summary=pack(rows[i:i+32])
            info=dict(**header,summary=dict(summary),content=checksum(data))
            tmp=path.with_suffix('.writing')
            with tmp.open('wb') as file:
                np.savez_compressed(file,header=np.frombuffer(raw(info),np.uint8),**data)
            tmp.replace(path)
            count.update(summary)
        files[path.name]=sha(path.read_bytes())
        print('batch',i,dict(count),int(np.diff(data['offsets']).max()),round(cpu()-t,3),
              resource.getrusage(0).ru_maxrss,flush=True)
    body=raw(dict(plan=h,code=code(),files=files,counts=dict(count)))+b'\n'
    path=a.out/(a.fold+'.json')
    if path.exists():check(path.read_bytes()==body,'different manifest')
    else:path.write_bytes(body)
    print('manifest',a.fold,sha(body),round(cpu()-t,4),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--fold',choices=('fit','dev'),required=True)
    run(ap.parse_args())
