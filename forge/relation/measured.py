"""Measure programs behind their original observation cones.

All programs for a request have identical observable truth tables. We
map them with disjoint primary inputs, check the mapped batch and account
for its cells once each. The result is a local cost, not full-design PPA.
"""
from specification import ROOT,Graph,axes,Solution,signal
from windows import Enumerate
from corpus import version,identity,witness,read
from ledger import setup,sha,LIB_HASH
from collect import areas,cpu
from pathlib import Path
from collections import defaultdict,Counter
import os,sys,sqlite3,resource,subprocess,tempfile,json,time,re,zlib,argparse
sys.path.append(str(ROOT/'pairs'))
from localcost import FLOW,STA

def recover(source,ledger,keys):
    """Find the original, non-canonicalized circuit plus the exact pair."""
    data=defaultdict(dict)
    with sqlite3.connect(f'file:{source}?mode=ro',uri=True) as db:
        stamp,amount=db.execute('select * from meta').fetchone()
        if stamp!=version():raise ValueError('corpus')
        for tag in sorted(keys):
            root,body=db.execute('select source,body from examples where id=?',(tag,)).fetchone()
            data[root][tag]=read(body)
    with sqlite3.connect(f'file:{ledger}?mode=ro',uri=True) as db:
        if db.execute('select code from info').fetchone()!=(setup(),):raise ValueError('ledger')
        for root,items in sorted(data.items()):
            n,m,b=db.execute('select n,m,bits from graphs where id=?',(root,)).fetchone()
            raw=zlib.decompress(b)
            if sha(raw)!=root:raise ArithmeticError('circuit hash')
            g=Graph.load(raw,n,m)
            view=Enumerate(g)
            for p,cases in view.proposals(amount):
                key=identity(p)
                if key not in items or items[key][0]!=p:continue
                q=cases[0]
                old=witness(g,q)
                if old!=items[key][1]:continue
                items.pop(key)
                yield key,g,view,q,old
            if items:raise ArithmeticError('lost source window')

def extract(g,view,q,answer=None):
    n=len(q.divisors)
    mask,x=axes(n)
    h=Graph(n)
    ids={v>>1:2*(k+1) for k,v in enumerate(q.divisors)}
    def tr(v):return ids[v>>1]^(v&1)
    if answer is not None:
        vals=answer.verify(q.problem).emit(h,list(ids.values()))
        ids.update(zip(q.roots,vals))
        todo=q.tail-set(q.roots)
    else:todo=q.footprint
    for i in sorted(todo):
        a,b=g.gates[i]
        ids[i]=h.AND(tr(a),tr(b))
    table=[0,*x]
    def truth(z):return table[z>>1]^(mask if z&1 else 0)
    for a,b in h.gates[n+1:]:
        table.append(truth(a)&truth(b))
    # Constant and directly forwarded primary outputs cost the same
    # under every solution. Keep each distinct nontrivial output.
    keep={0,mask,*x}
    signature=[]
    for i in sorted(q.tail):
        if i in view.sinks or not view.used[i]<=q.tail:
            y=truth(ids[i])
            signature.append(y)
            if y not in keep:
                keep.add(y)
                h.out.append(ids[i])
    return h.prune(),tuple(signature)

def combine(items):
    g=Graph(len(items)*8)
    owners=[]
    for j,h in enumerate(items):
        if not 1<h.n<=8 or not h.out:raise ValueError('invalid cut')
        ids=[0]+[(8*j+i)*2 for i in range(1,h.n+1)]
        def tr(v):return ids[v>>1]^(v&1)
        for a,b in h.gates[h.n+1:]:ids.append(g.AND(tr(a),tr(b)))
        g.out.extend(tr(k) for k in h.out)
        owners.extend([j]*len(h.out))
    return g.binary(),owners

def cones(text,owners):
    table=areas()
    cells={}
    for line in text.replace('\\\n',' ').splitlines():
        if line.startswith('.gate '):
            _,kind,*pins=line.split()
            *inputs,out=[p.split('=')[1] for p in pins]
            if out in cells or kind not in table:raise ArithmeticError('invalid mapping')
            cells[out]=(kind,inputs)
        if line.startswith('.names'):raise ArithmeticError('unmapped logic')
    paid={}
    totals=[0.]*(max(owners)+1)
    def visit(w,k):
        if w.startswith('i_'):
            if int(w[2:])//8!=k:raise ArithmeticError('crossed inputs')
            return
        if w in paid:
            if paid[w]!=k:raise ArithmeticError('crossed cell')
            return
        paid[w]=k
        name,edges=cells[w]
        totals[k]+=table[name]
        for e in edges:visit(e,k)
    for i,k in enumerate(owners):visit('o_'+str(i),k)
    if len(paid)!=len(cells):raise ArithmeticError('unassigned cost')
    return [round(v,6) for v in totals]

def measure(items,sta=True):
    net,owners=combine(items)
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        (d/'raw.aig').write_bytes(net)
        (d/'cells.lib').symlink_to(Path(os.environ['LIB']).resolve())
        def run(args):
            y=subprocess.run(args,cwd=d,capture_output=True,timeout=240)
            if y.returncode:raise ValueError('measurement tool failure')
            return (y.stdout+y.stderr).decode(errors='replace')
        abc=run(['yosys-abc','-c',FLOW])
        if 'Networks are equivalent' not in abc or 'NOT EQUIVALENT' in abc.upper():
            raise ValueError('unproved mapping')
        costs=cones((d/'net.blif').read_text(),owners)
        result=run(['yosys','-Q','-T','-p','read_liberty -lib -ignore_miss_func cells.lib; '
            'read_verilog mapped.v; hierarchy -check -top raw; check -assert; stat -liberty cells.lib'])
        area=float(re.findall(r'Chip area for module .*?: ([\d.]+)',result)[-1])
        if abs(area-sum(costs))>.002 or 'Area for cell type' in result:raise ArithmeticError('cell total')
        slack=[None]*len(items)
        if sta:
            (d/'timing.tcl').write_text(STA.format(size=len(owners)))
            r=run(['sta','-no_init','-exit','timing.tcl'])
            if 'Error:' in r or 'Warning:' in r:raise ValueError('timing issue')
            done=set()
            for a,b,c in re.findall(r'i_(\d+) \(input\)\s+o_(\d+) \(output\)\s+(-?[\d.]+)',r):
                t=int(b);k=owners[t];v=float(c)
                if t in done or int(a)//8!=k or not -100<v<=2:raise ArithmeticError('unexpected endpoint')
                done.add(t)
                slack[k]=v if slack[k] is None else min(slack[k],v)
            if len(done)!=len(owners):raise ArithmeticError('missing checks')
        return list(zip(costs,slack)),sha(net)

def load(args):
    rows=defaultdict(dict)
    if args.teacher:
        if args.runs:raise ValueError('cannot mix training and evaluation')
        with sqlite3.connect(f'file:{args.teacher}?mode=ro',uri=True) as db:
            for key,body in db.execute('select id,answer from replay where answer is not null order by id'):
                rows[key]['cheaper']=json.loads(body)
        with sqlite3.connect(f'file:{args.source}?mode=ro',uri=True) as db:
            for key in rows:
                if db.execute('select fold from examples where id=?',(key,)).fetchone()!=('fit',):raise ValueError('fit only')
    for d in args.runs:
        info=json.loads((d/'report.json').read_text())
        if info['split']!='mixed':raise ValueError('mixed required')
        for label in info['arms']:
            values=json.loads((d/(label+'.json')).read_text())
            key=sha(''.join(k for k,*_ in values).encode())
            if key!=info['manifest']:raise ValueError('order mismatch')
            for k,seed,old,new,n,prog in values:
                if label in rows[k]:raise ValueError('repeated arm')
                rows[k][label]=prog
    if not rows or len({tuple(sorted(x)) for x in rows.values()})!=1:raise ValueError('comparisons')
    if args.count:rows={k:rows[k] for k in sorted(rows)[:args.count]}
    return rows

def build(args,rows):
    pools={}
    cases={}
    for key,g,view,q,old in recover(args.source,args.ledger,rows):
        before,spec=extract(g,view,q)
        def remember(h):
            if not h.out:return 'free'
            token=sha(h.binary())
            pools.setdefault(token,h)
            return token
        default=remember(before)
        rec={'source':default}
        for label,body in rows[key].items():
            if not body:
                rec[label]=default;continue
            plan=Solution(tuple(map(tuple,body[0])),tuple(body[1]))
            h,signature=extract(g,view,q,plan)
            if signature!=spec:raise ArithmeticError('changed observable function')
            rec[label]=remember(h)
        cases[key]=rec
    return cases,pools

def run(args):
    start=cpu();tick=time.monotonic()
    args.out.mkdir(exist_ok=True,parents=True)
    rows=load(args)
    code=sha(Path(__file__).read_bytes()+version().encode()+LIB_HASH.encode()+FLOW.encode()+STA.encode())
    identity=sha(json.dumps(rows,sort_keys=True).encode())
    meta=dict(code=code,identity=identity,batch=args.batch,timed=not args.no_sta)
    cases,pools=build(args,rows)
    print('tasks',len(rows),'circuits',len(pools),'cpu',round(cpu()-start,3),meta,flush=True)
    cost={'free':(0.,None)}
    ledger=[]
    for index in range(0,len(pools),args.batch):
        keys=sorted(pools)[index:index+args.batch]
        f=args.out/f'run-{index:06}.json'
        if f.exists():
            completed=json.loads(f.read_text())
            if completed['meta']!=meta or completed['keys']!=keys:raise ValueError('stale cache')
        else:
            t=cpu();w=time.monotonic()
            val,key=measure([pools[u] for u in keys],not args.no_sta)
            completed=dict(meta=meta,keys=keys,values=val,net=key,cpu=round(cpu()-t,4),wall=round(time.monotonic()-w,4))
            tmp=f.with_suffix('.part')
            tmp.write_text(json.dumps(completed)+'\n')
            tmp.replace(f)
        cost.update(zip(keys,completed['values'],strict=True))
        ledger.append({k:completed[k] for k in ('net','cpu','wall')})
        if index%(10*args.batch)==0:print(index,len(keys),'cpu',round(cpu()-start,3),'wall',round(time.monotonic()-tick,3),flush=True)
    compact={}
    for tag,record in sorted(cases.items()):
        compact[tag]={k:cost[x] for k,x in record.items()}
    scores={}
    for label in next(iter(rows.values())):
        x=Counter()
        for tag,c in compact.items():
            a,s=c['source'];b,t=c[label]
            valid=s is not None and t is not None and s>=0 and t>=0
            x['cost']+=a;x['request']+=b
            x['keep']+=min(a,b) if valid else a
            x['win']+=int(valid and b<a)
            x['loss']+=int(valid and b>a)
            x['untimed']+=int(s is None or t is None)
            x['miss']+=int(s is not None and t is not None and min(s,t)<0)
        scores[label]=dict({k:round(v,6) for k,v in x.items()},
            gain=round(1-x['keep']/x['cost'],7),raw=round(1-x['request']/x['cost'],7))
        print(label,scores[label],flush=True)
    report=dict(n=len(rows),measured=len(pools),settings=meta,summary=scores,batches=ledger,
                execution_cpu=round(cpu()-start,4),total_measurement_cpu=round(sum(x['cpu'] for x in ledger),4),
                execution_wall=round(time.monotonic()-tick,4),
                peak_kib=max(resource.getrusage(t).ru_maxrss for t in [resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN]))
    (args.out/'windows.json').write_text(json.dumps(compact,separators=(',',':'))+'\n')
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','ledger','out'):p.add_argument(k,type=Path)
    p.add_argument('runs',type=Path,nargs='*')
    p.add_argument('--teacher',type=Path)
    p.add_argument('--count',type=int)
    p.add_argument('--batch',type=int,default=96)
    p.add_argument('--no-sta',action='store_true')
    run(p.parse_args())
