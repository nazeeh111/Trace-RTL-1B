"""Close two exploratory local rewrites into fully specified datapaths.

The source programs are synthetic training programs, selected post hoc
because a sampled two-step branch first worsened and then lowered *local*
area. Compare all sampled siblings including failures. No result here
is a test on a processor, an upper bound on one-step search or evidence
of policy quality. The ordinary move generator is deterministic.

Each instruction selects a complete setting of shared program bits. The
binary encoding includes all unused instruction codes: those select the
first instruction in both versions. No primary input is constrained.
Require identical output pairs on every operation and operand row even
where the original training relation permitted multiple answers.
"""
import sys
LAUNCH_PATH=sys.path[:]
from two_holes import (Path,Problem,Solution,check,openings,splice,joined,Counter,hashlib)
from specification import Graph
import two_holes
import json,sqlite3,zlib,argparse
from contextlib import closing

SAMPLES={
    4:'8b2690beefb52b7aead0072ef00899852900812be98144e84aa5487a2047c77c',
    11:'4d367fcda3b6aa5dd9c04d6410f9100904dd0016fd7f25cff139772765609160',
}
CONFIG='2c04cf59390b788a2424732d70e9ea28e80f5d328b9cc22380b7d4f17fb01480'


def sha(x):return hashlib.sha256(x).hexdigest()


def raw(z):return json.dumps(z,sort_keys=True,allow_nan=False,separators=(',',':')).encode()


def code():return sha(Path(__file__).read_bytes()+two_holes.code().encode())


def subset(path,i):
    check(i in SAMPLES,'unknown sample')
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        cfg=db.execute('select stamp from settings where i=0').fetchone()[0]
        cfg=json.loads(cfg)
        check(sha(raw(cfg))==CONFIG and cfg['fold']=='fit','different source')
        h,b=db.execute('select hash,payload from batches where i=?',(i//8*8,)).fetchone()
        check(sha(b)==h,'payload')
        d=json.loads(zlib.decompress(b))
    r=d['rows'][i%8]
    x,y=tuple(r['pins']),tuple(r['allowed'])
    check(r['key']==SAMPLES[i]==sha(raw([x,y])),'sample')
    p=Problem(x,y,y[0]|y[1]|y[2]|y[3])
    return p,r,d['price']


def sol(z):
    return Solution(tuple(map(tuple,z[0])),tuple(z[1]))


def verify(p,old,change):
    i,j=change['at']
    h=next(o for o in openings(p,old) if (o.i,o.j)==(i,j))
    move=tuple(change['move'])
    check(move in joined(h,cap=2,seed=9187)[0],'missing rule')
    w=splice(p,old,h,move)
    check(w==sol(change['gate']) and w.run(p)==old.run(p),'changed observable outputs')
    return w


def generate(p,w,width):
    check(width in (4,8,16,32) and p.mask.bit_length()%4==0 and
          p.mask==(1<<p.mask.bit_length())-1,'contiguous rows')
    m=p.mask.bit_length()//4
    k=(m-1).bit_length()
    check(1<=k<=6 and p.inputs[:2]==(p.mask//15*10,p.mask//15*12),'operand order')
    g=Graph(width*2+k)
    plan=[idx if idx<m else 0 for idx in range(1<<k)]
    def decode(col):
        check(all(((col>>(i*4))&15) in (0,15) for i in range(m)),'state input')
        vals=[(col>>(i*4))&1 for i in plan]
        for j in range(k):
            vals=[g.MUX(2*(width*2+j+1),a,b) for a,b in zip(vals[::2],vals[1::2],strict=True)]
        return vals[0]
    ctrl=[decode(q) for q in p.inputs[2:]]
    for bit in range(width):
        g.out.extend(w.emit(g,[4*bit+2,4*bit+4,*ctrl]))
    return g.prune(),plan


def exhaustive(p,w,g,plan,width):
    """Check the implemented graph against the discrete specification.

    For width four, enumerate all external assignments. Larger widths
    are checked at every lane and operation on full-width stress inputs.
    Formal verification is subsequently mandatory in both cases.
    """
    check(g.n==width*2+(len(plan)-1).bit_length() and len(g.out)==width*2,'external interface')
    ref=w.run(p)
    lines=0
    for code,setting in enumerate(plan):
        cases=range(1<<(2*width)) if width==4 else [u*((1<<(2*width))//3) for u in range(4)]
        for operand in cases:
            data=operand|(code<<(2*width))
            state=[0]+[(data>>j)&1 for j in range(g.n)]
            def get(x):return state[x>>1]^(x&1)
            for a,b in g.gates[g.n+1:]:state.append(get(a)&get(b))
            for j in range(width):
                address=4*setting+((operand>>(2*j))&3)
                for h in (0,1):check(get(g.out[2*j+h])==((ref[h]>>address)&1),'word mismatch')
            lines+=1
    return lines


def recover(path,i,width):
    p,r,price=subset(path,i)
    origin=sol(r['program']).verify(p)
    by_tag={}
    index={}
    labels={}
    details={}
    checks=Counter()
    def put(name,w,item):
        g,aliases=generate(p,w,width)
        count=exhaustive(p,origin,g,aliases,width)
        checks.update(cases=count,bits=2*width*count)
        tag=sha(g.binary())
        by_tag[tag]=g
        index[name]=tag
        m=price[item['graph']]
        labels[name]=m
        details[name]=dict(gates=w.gates,roots=w.roots,change=item.get('move'),local=item['graph'],
                           at=item.get('at'),status='checked',size=g.score())
    put('initial',origin,dict(graph=r['source']))
    pivots={}
    for j,q in enumerate(r['actions']):
        pivot=verify(p,origin,q)
        key='first'+str(j)
        put(key,pivot,q)
        for k,child in enumerate(q['children']):
            finish=verify(p,pivot,child)
            name='next'+str(j)+'_'+str(k)
            put(name,finish,child)
            pivots[name]=key
    local=lambda k:labels[k][0] if labels[k][1]>=0 else float('inf')
    direct=min((name for name in index if name not in pivots),key=local)
    goal=min((k for k,mid in pivots.items() if local(k)<local(direct)<=local('initial')
           <local(mid)<float('inf')),key=local)
    plan=dict(parent=SAMPLES[i],index=i,width=width,graphs=index,
        alternative=[goal,pivots[goal],direct],prices=labels,logic=details,
        check=dict(checks),rows=p.mask.bit_length(),sha=code(),results=origin.run(p),
        pins=p.inputs,allowed=p.allowed,opcodes=generate(p,origin,width)[1])
    return plan,by_tag


def run(a):
    plan,graphs=recover(a.data,a.index,a.width)
    print('screen',sha(raw(plan)),plan['alternative'],len(graphs),plan['check'],flush=True)
    if not (a.db or a.save):return
    # The physical flow and the local solver have unrelated interventions modules.
    sys.path[:]=[str(Path(__file__).resolve().parents[1]/'junction'),*LAUNCH_PATH[1:]]
    import detour_layout as dl
    names=a.names or list(plan['graphs'])
    check(set(names)<=set(plan['graphs']) and len(names)==len(set(names)),'bad graph choice')
    a.names=names
    if a.db:check(a.platform is not None,'platform')
    a.book=None
    with dl.patch.object(dl,'read',lambda _:None),dl.patch.object(dl,'reconstruct',
              lambda *args:(plan,graphs)):
        dl.run(a)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('data',type=Path)
    ap.add_argument('--index',type=int,choices=sorted(SAMPLES),required=True)
    ap.add_argument('--width',type=int,default=4)
    for k in ('db','platform','save'):ap.add_argument('--'+k,type=Path)
    ap.add_argument('--names',nargs='+')
    ap.add_argument('--mapped-only',action='store_true')
    run(ap.parse_args())

