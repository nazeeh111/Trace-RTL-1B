"""Describe signed programs without referring to their construction order.

There are two independently varying operands. The other inputs are
shared across copies. Mark fanout to same-scope and replicated cones
separately. Width-one inference can also be used on ordinary cuts.
A circuit's *price* is never available to the input encoder.
"""
from terminals import (Path,HERE,STUDY,sys,torch,np,sha,raw,check,code as source,
       Solution,task,solution,read,verify_word,freeze,cpu,resource,Counter,json,argparse)
from teaching import (contract,invariant,read_index,open_source,origin,checked_source,
                      file_sha,weights)
from proposals import sample,value,map_all,replay,portable,graph
from adapt import store
from itertools import combinations

N=20
D=26
F=N+D
FORMAT='scope-graph-v1'


def code():return sha(Path(__file__).read_bytes()+source().encode())


def encode(n,z,m=None):
    """One row per signal, N signed arcs and D node attributes.

    Arc +1 for AND, -1 for inverted AND pins, +2 for XOR. Encoding
    order is arbitrary. Primary input identity is expressed only by
    operand class and adjacency. Outputs include phase, not a rank.
    """
    gates=z.gates
    r=n+len(gates)
    check(2<=n<=10 and r<=N and len(gates)<=10,'graph dimensions')
    if m is None:m=np.zeros((N,F),np.int8)
    else:check(m.shape==(N,F) and m.dtype==np.int8,'graph buffer')
    # live, leaf, AND, XOR, replicated, mixed, height, distance from root,
    # supports, outgoing signs and types, boundary, parent scope and
    # reconvergence. Structural quantities are exact before AIG lowering.
    support=[1<<i for i in range(n)]
    level=[0]*n
    down=[0]*r
    x=m[:,N:]
    x[:r,0]=1
    x[:n,1]=1
    x[:2,4]=1
    x[:n,9]=1
    x[:2,10]=1
    for k,(a,b,op) in enumerate(gates,n):
        check(0<=a<b<k and 0<=op<=4,'program')
        u,v=support[a],support[b]
        s=u|v
        support.append(s)
        h=max(level[a],level[b])+1
        level.append(h)
        dual=bool(s&3)
        x[k,2+(op==4)]=1
        x[k,4]=dual
        x[k,5]=dual and s>=4
        x[k,6]=h
        x[k,8]=(u&v).bit_count()
        x[k,9]=s.bit_count()
        x[k,10]=(s&3).bit_count()
        x[k,11]=int(bool(u&3))+int(bool(v&3))
        x[k,12]=int(op!=4)*op.bit_count()
        for i,t in ((a,0),(b,1)):
            arc=2 if op==4 else 1-2*((op>>t)&1)
            m[k,i]=arc
            x[i,13+(arc==-1)+2*(arc==2)]+=1
            x[i,16+int(dual)]+=1
    for j in set(z.roots):
        if j>=0:
            check((j>>1)<r,'bad output')
            x[j>>1,18+j%2]=1
    for k in range(r-1,n-1,-1):
        l,h,_=gates[k-n]
        down[l]=max(down[l],down[k]+1)
        down[h]=max(down[h],down[k]+1)
    x[:r,7]=down
    x[:r,20]=x[:r,13]+x[:r,14]+x[:r,15]+x[:r,18]+x[:r,19]
    x[:r,21]=x[:r,20]>1
    x[:r,22]=((x[:r,13]+x[:r,18])!=0)&((x[:r,14]+x[:r,19])!=0)
    x[:r,23]=(1-x[:r,4])*(x[:r,17]!=0)
    x[:r,24]=x[:r,6]+x[:r,7]
    x[:r,25]=(x[:r,1]==0)|(x[:r,19]==1)
    return m


def signature(n,z):
    """Operand-color isomorphism invariant, deliberately conservative.

    Equal labels need not imply isomorphism. Rejecting a collision can
    only remove a development example. No semantic check uses this hash.
    """
    colors=[b'v' if i<2 else b'c' for i in range(n)]
    uses=[[] for _ in range(n+len(z.gates))]
    for i,(a,b,k) in enumerate(z.gates,n):
        arcs=[]
        for v,t in ((a,0),(b,1)):
            mark=b'x' if k==4 else (b'-' if (k>>t)&1 else b'+')
            arcs.append(mark+colors[v])
            uses[v].append((mark,i))
        colors.append(sha(b''.join(sorted(arcs)))[:16].encode())
    out=set(z.roots)
    back=[b'']*len(colors)
    for j in reversed(range(len(colors))):
        back[j]=sha(colors[j]+bytes([2*j in out,2*j+1 in out])+
              b''.join(sorted(c+back[t] for c,t in uses[j])))[:16].encode()
    return sha(b''.join(sorted(back)))


def baseline(p,items):
    costs=map_all([(len(p.inputs),z) for z in items]) if items else []
    return [replay(p,z,q) for z,q in zip(items,costs,strict=True)]


def dataset(a):
    freeze()
    t=cpu()
    archive,cfg=checked_source(a.archive)
    src,setup=open_source(a.source)
    check(setup['version']==origin() and setup['source']==cfg and setup['settings']['widths']==[1,4]
          and 0<a.end<=1024 and a.end%8==0,'cohort')
    blocked=read_index()
    for i,b in archive.execute('select i,stats from data where i>=1024 order by i'):
        blocked.update(json.loads(b)['guard'])
    options=setup['settings']
    bound=a.end//8*options['take']*(options['top']+options['distinct'])
    markers=[]
    active=set()
    reserved=set()
    seen=set()
    samples=[]
    total=Counter()
    dest=np.zeros((bound,N,F),np.int8)
    for fold in range(2):
        sigs=set()
        tags=set()
        for i in range(0,a.end,8):
            if (i//8%5==4)!=bool(fold):continue
            block=read(src,i)
            check(block['i']==i and raw([v['profile'] for v in block['rows']])==
                  raw(sample(archive,i,options['take'],options['seed'])),'changed source')
            markers.append([i,sha(raw([block['rows'],block['metrics']]))])
            for j,item in enumerate(block['rows']):
                p=task(item['profile'])[1]
                n=len(p.inputs)
                view,_=contract(p,p.inputs,False)
                tag=invariant(n,view.allowed)
                if tag in blocked or tag in reserved:
                    total['blocked']+=1
                    continue
                tags.add(tag)
                for w in item['kept']:
                    z=solution(w['solution'])
                    h=signature(n,z)
                    if h in active or h in sigs:
                        total['duplicate']+=1
                        continue
                    gid=w['graphs'][1]
                    if not gid:
                        total['trivial']+=1
                        continue
                    if gid in seen:
                        total['lowered_duplicate']+=1
                        continue
                    verify_word(p,z,item['profile'][2])
                    for k,width in enumerate((1,4)):
                        b=graph(n,z,width)
                        check(b and w['graphs'][k]==sha(b.binary()),'price link')
                    area,slack=zip(value(block,w,0),value(block,w,1),strict=True)
                    check(min(area)>0 and min(slack)>=0,'label')
                    seen.add(gid)
                    sigs.add(h)
                    encode(n,z,dest[len(samples)])
                    samples.append((fold,i,j,w['charge'],*area,*slack))
                    total['dev' if fold else 'train']+=1
            if i%128==0:
                print('encode',fold,i,dict(total),round(cpu()-t,4),flush=True)
        reserved.update(tags)
        active.update(sigs)
    check(0<len(samples)<=bound,'output')
    index=torch.tensor(samples,dtype=torch.float64)
    state=dict(graph=torch.from_numpy(dest[:len(samples)]),table=index)
    pairs=Counter()
    for f,i,j,*_ in samples:pairs[f,i,j]+=1
    report={str(f):sum(n*(n-1)//2 for (k,i,j),n in pairs.items() if k==f) for f in (0,1)}
    head=dict(kind=FORMAT,code=code(),source=sha(raw(setup)),sections=sha(raw(markers)),end=a.end,
           counts=dict(total),pairs=report,blocked=sha(raw(sorted(blocked))))
    digest=store(a.out,state,head)
    print('features',digest,dict(total),report,round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for k in ('archive','source','out'):a.add_argument(k,type=Path)
    a.add_argument('--end',type=int,default=1024)
    dataset(a.parse_args())
