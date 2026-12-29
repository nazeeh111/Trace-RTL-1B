"""Recheck unresolved schedules without reusing the accumulated BDD arena.

Build an AIG specification from the bit recurrence and a full Shannon
table of shifts. Prove that specification against the original binary
decision diagram once. Then use independent ABC CEC for each unresolved
netlist. Never convert a BDD budget failure directly into a negative
label, never overwrite the first attempt.
"""
from consequences_bus import (code as prior,circuit,interventions,specification,cpu,sha,raw,json,
               require,gc,zlib,db_open,fetch,read,library,time,Counter,outcome,stamp,resource,Path,argparse)
from splice_bus import Graph,shift,lut
import tempfile,subprocess


def code():return sha(Path(__file__).read_bytes()+prior().encode())


def witness(d):
    require(not any(d.narrow),'width')
    a,b,c=d.axes()
    g=Graph(d.w*2+d.m)
    def vector(group):return tuple(i*2 for i in group)
    data=vector(a)
    arg=vector(b)
    def multiplexer(bits,rows):
        # Start with the low bit, unlike the BDD reference.
        for i in bits:
            rows=[tuple(g.MUX(i,x,y) for x,y in zip(l,r,strict=True))
                  for l,r in zip(rows[::2],rows[1::2],strict=True)]
        require(len(rows)==1,'incomplete table')
        return rows[0]
    instructions=[]
    for t,m in zip(d.values,d.moves,strict=True):
        if not m:
            s=t.origin
            outs=[]
            for x,y in zip(data,arg,strict=True):
                row=(x,y,s)
                outs.append(lut(g,t.emit,row))
                s=lut(g,t.transition,row)
            if t.flag:outs[0]=lut(g,t.end,row)
            instructions.append(tuple(outs))
        else:
            functions=[]
            for n in range(d.w):
                image=[]
                for j in range(d.w):
                    i=j+n if m.direction else j-n
                    image.append(data[i] if 0<=i<d.w else data[-1] if m.method=='sign' else 0)
                functions.append(tuple(image))
            instructions.append(multiplexer(arg[:d.k],functions))
    g.out=list(multiplexer(vector(c),instructions))
    g=g.prune()
    u,spec=specification(d)
    require(u.load(g)==spec,'independent specification')
    return g


def cec(ref,candidates):
    a=ref.binary()
    result={}
    with tempfile.TemporaryDirectory(prefix='plane-') as path:
        path=Path(path)
        (path/'spec.aig').write_bytes(a)
        for h,g in candidates.items():
            require((ref.n,len(ref.out))==(g.n,len(g.out)) and h==sha(g.binary()),'changed design')
            (path/'test.aig').write_bytes(g.binary())
            t=cpu()
            try:
                proc=subprocess.run(['yosys-abc','-c','cec spec.aig test.aig'],cwd=path,
                                   capture_output=True,timeout=240)
                out=proc.stdout+proc.stderr
                valid=(proc.returncode==0 and out.count(b'Networks are equivalent')==1 and
                     all(p not in out.upper() for p in (b'ERROR',b'NOT EQUIVALENT',b'UNDECIDED')))
                reason='proved' if valid else 'different' if b'NOT EQUIVALENT' in out.upper() else 'unknown'
            except subprocess.TimeoutExpired:reason='timeout'
            result[h]=dict(checked=reason,cpu=cpu()-t)
    return result


def reconstruct(row,record,lib,cfg):
    d,m,tree,parallel,flow=circuit(row,lib)
    actions=record['detail']['programs']
    pool={}
    for tag,key,net,asm,order in interventions(row,d,parallel,flow,cfg['extra']):
        g=asm.graph(net,order)
        h=sha(g.binary())
        require(raw(actions[tag+'/'+key])==raw(dict(graph=h,order=order,score=g.score())),'graph changed')
        pool[h]=g
    sig=sha(raw([d.w,m,tree,parallel.identity,flow.identity,flow.sites,actions]))
    require(sig==record['detail']['seal'] and set(pool)==set(record['detail']['valid']),'parent changed')
    return d,pool


def complete(row,v,lib,settings,a):
    t=cpu()
    wall=time.monotonic()
    d,pool=reconstruct(row,v,lib,settings)
    ref=witness(d)
    wanted={h:g for h,g in pool.items() if not v['detail']['valid'][h]}
    checks=cec(ref,wanted)
    if a.test:
        # Sensitivity check for a one-bit corruption including on the
        # difficult parents. The failing candidate never enters training.
        bad=Graph.load(ref.binary(),ref.n,len(ref.out))
        bad.out[-1]^=1
        neg=sha(bad.binary())
        yes=sha(ref.binary())
        probe=cec(ref,{neg:bad,yes:ref})
        require(probe[neg]['checked']=='different' and probe[yes]['checked']=='proved','CEC sensitivity')
    proof=cpu()-t
    valid={h:pool[h] for h,r in checks.items() if r['checked']=='proved'}
    metrics=outcome(valid)
    return dict(parent=row['digest'],before=sha(raw(v)),spec=sha(ref.binary()),checks=checks,
          metrics=metrics,sensitivity=a.test,cpu=cpu()-t,proof=proof,wall=time.monotonic()-wall,
          peak=resource.getrusage(0).ru_maxrss)


def open_data(book,bank):
    d=db_open(bank)
    cfg=json.loads(d.execute('select config from header').fetchone()[0])
    require(cfg['engine']==prior() and cfg['data']==sha(raw(book)) and cfg['protocol']==stamp(),'changed study')
    return d,cfg


def run(a):
    data=read(a.book)
    raw_db,cfg=open_data(data,a.bank)
    output=db_open(a.out,dict(source=cfg,engine=code(),test=a.test))
    lib=library()
    total=Counter()
    for i in range(a.start,a.end):
        row=data['parts']['train'][i]
        key=row['digest'],'train',i
        v=fetch(raw_db,key)
        if not v:continue
        total['seen']+=1
        if all(v['detail']['valid'].values()):continue
        result=fetch(output,key)
        if not result:
            result=complete(row,v,lib,cfg,a)
            with output:output.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(result),5)))
        require(result['before']==sha(raw(v)) and result['parent']==key[0],'checkpoint mismatch')
        total.update(x['checked'] for x in result['checks'].values())
        total.update(cpu=result['cpu'],proof=result['proof'],mapped=len(result['metrics']))
        print(i,dict(total),result['peak'],flush=True)
        gc.collect()
    print('total',dict(total),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','bank','out'):p.add_argument(k,type=Path)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=256)
    p.add_argument('--test',action='store_true')
    run(p.parse_args())

