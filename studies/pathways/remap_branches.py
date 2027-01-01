"""Rebuild local branch trials and compare independently remapped receipts.

Only saved gate IDs and operands are used to recover an implementation.
A resume file can save completed groups, keyed by experiment and tool
identity. Omit it for an independent, unconditional replay.
"""
from panel_score import Graph,Path,sha,raw,read,check,verify,HERE
import argparse,json,sys,hashlib,os,shutil
sys.path.append(str(HERE.parents[1]/'forge'/'order'))
from map_cost import measured,stamp,cpu


def recover(q,plan):
    inputs,_=q
    gates,roots=plan
    n=len(inputs)
    g=Graph(6+n)
    g.out=[]
    for lane in range(4):
        ports=[2+4*lane,4+4*lane]+[i*2 for i in range(9,n+7)]
        for a,b,t in gates:
            x,y=ports[a],ports[b]
            if t==4:w=g.XOR(x,y)
            else:w=g.AND(x^(t%2),y^(t//2))
            ports.append(w)
        for r in roots:
            v=(ports[r>>1] if r>=0 else 0)^(r&1)
            if v>1 and ((v&1) or v//2>g.n) and v not in g.out:g.out.append(v)
    if g.out:return g.prune()


def identity():
    def hash_tool(f):
        d=hashlib.sha256()
        with Path(f).open('rb') as reader:
            for block in iter(lambda:reader.read(2**20),b''):d.update(block)
        return d.hexdigest()
    return [stamp(),hash_tool(os.environ['LIB']),*(hash_tool(shutil.which(f))
                   for f in ('yosys','yosys-abc','sta')),sha(Path(__file__).read_bytes())]


def trial(a):
    start=cpu()
    d=HERE/'results/branches'
    refs=read(d/'questions.json.gz')
    pool={}
    cache={}
    for tag in ('b269','origin321_off','ft287_v4'):
        doc=read(d/(tag+'.json.gz'))
        check(doc['tag']==tag,'wrong receipt')
        verify(refs,doc)
        for key,v in doc['metrics'].items():
            check(pool.setdefault(key,v)==v,'inconsistent common estimate')
        for q,row in zip(refs['examples'],doc['records'],strict=True):
            for seq in row.values():
                for key,_,plan in seq:
                    if key not in cache and key is not None:cache[key]=(q,plan)
    check(len(pool)>0 and cache.keys()==pool.keys(),'uncovered cost')
    check(0<a.chunk<=48 and 0<=a.limit<=len(pool),'limits')
    order=sorted(pool)
    ident=sha(raw([identity(),pool,a.chunk,a.limit]))
    state=dict(lock=ident,groups={},cpu=0.)
    if a.log and a.log.exists():
        state=json.loads(a.log.read_bytes())
        check(state['lock']==ident,'resume mismatch')
    tick=0
    if a.limit:order=order[:a.limit]
    print('map',ident,len(order),len(pool),flush=True)
    for i in range(0,len(order),a.chunk):
        h=order[i:i+a.chunk]
        stamp_=sha(raw([h,[pool[k] for k in h]]))
        if str(i) in state['groups']:
            check(state['groups'][str(i)]==stamp_,'different block')
            continue
        graphs=[recover(*cache[k]) for k in h]
        check([sha(g.binary()) for g in graphs]==h,'changed lowering')
        got=measured(graphs)
        for key,metric in zip(h,got,strict=True):
            check(list(metric)==pool[key],f'map mismatch {key} {metric} {pool[key]}')
        state['groups'][str(i)]=stamp_
        state['cpu']+=cpu()-start-tick
        tick=cpu()-start
        if a.log:
            tmp=a.log.with_suffix('.tmp')
            tmp.write_bytes(raw(state))
            tmp.replace(a.log)
        if i%(20*a.chunk)==0:print('matched',i+len(h),round(state['cpu'],3),flush=True)
    check(len(state['groups'])==(len(order)-1)//a.chunk+1,'incomplete replay')
    print('remapped',len(order),'of',len(pool),'cpu',round(state['cpu'],3),ident)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--chunk',type=int,default=48)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--log',type=Path)
    trial(p.parse_args())
