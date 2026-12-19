"""Matched, isolated cut mapping for counterfactual training supervision.

Different programs have disjoint uniform primary inputs. Require mapped
equivalence, no cell sharing across programs and a timed path per output.
Local labels intentionally omit loading and sharing outside each cut.
"""
import json,os,sys,time,tempfile,sqlite3,re,resource,argparse
from pathlib import Path
from collections import defaultdict,Counter
from align import ROOT,N,read_db,sha
sys.path.append(str(ROOT/'agent'))
sys.path.append(str(ROOT))
from graph import Graph
from collect import run,areas,LIB_HASH

FLOW=('read_lib -w cells.lib; read_aiger raw.aig; strash; ifraig; scorr; dc2; '
      '&get -n; &dch -f; &nf; &put; print_stats; write_verilog mapped.v; '
      'write_blif net.blif; cec -n raw.aig net.blif')
STA="""read_liberty cells.lib
read_verilog mapped.v
link_design raw
create_clock -name virtual -period 2.0
set_input_delay -clock virtual 0.1 [all_inputs]
set_output_delay -clock virtual 0.1 [all_outputs]
set_input_transition 0.05 [all_inputs]
set_load 5 [all_outputs]
check_setup -verbose
report_checks -digits 6 -group_count {size} -endpoint_count 1 -format summary
exit
"""

def canonical(program,n=N):
    steps,out,sign=program[:3]
    # Eliminate inactive gates. Leaf labels have equal arrival and load.
    live={}
    ids={}
    trace=[]
    def visit(j):
        if j<n:
            if j<0:raise ValueError('constant cut')
            return ids.setdefault(j,len(ids))
        if j not in live:
            x,y,k=steps[j-n]
            if min(x,y)<0 or max(x,y)>=j:raise ValueError('invalid topology')
            left,right=visit(x),visit(y)
            live[j]=n+len(trace)
            trace.append([left,right,k])
        return live[j]
    root=visit(out)
    return [trace,root,sign]

def identity(prog):
    return sha(json.dumps(prog,separators=(',',':')).encode())

def aig(programs,n=N):
    g=Graph(len(programs)*n)
    for j,(steps,t,neg) in enumerate(programs):
        x=[(j*n+k+1)*2 for k in range(n)]
        for a,b,kind in steps:
            u=g.XOR(x[a],x[b]) if kind==4 else g.AND(x[a]^(kind&1),x[b]^((kind>>1)&1))
            x.append(u)
        g.out.append(x[t]^neg)
    return g.binary()

def cones(text,total,n=N):
    table=areas()
    graph={}
    for line in text.replace('\\\n',' ').splitlines():
        if line.startswith('.gate '):
            _,cell,*pins=line.split()
            *edges,out=[p.split('=')[1] for p in pins]
            if out in graph:raise ValueError('multiple drivers')
            graph[out]=(cell,edges)
        elif line.startswith('.names'):raise ValueError('unmapped function')
    assigned=set()
    def cone(k):
        cells=Counter()
        def visit(name):
            if name in seen:return
            seen.add(name)
            if name.startswith('i_'):
                if int(name[2:])//n!=k:raise ValueError('cross-program input')
                return
            if name in assigned:raise ValueError('shared cell')
            assigned.add(name)
            cell,inputs=graph[name]
            cells[cell]+=1
            for v in inputs:visit(v)
        seen=set()
        visit(f'o_{k}')
        return round(sum(table[c]*m for c,m in cells.items()),6),dict(cells)
    result=[cone(i) for i in range(total)]
    if len(graph)!=len(assigned):raise ValueError('dead cells')
    return result

def measure(programs,n=N):
    total=len(programs)
    with tempfile.TemporaryDirectory() as td:
        d=Path(td)
        (d/'cells.lib').symlink_to(Path(os.environ['LIB']).resolve())
        net=aig(programs,n)
        (d/'raw.aig').write_bytes(net)
        answer=run(d,['yosys-abc','-c',FLOW])
        if 'Networks are equivalent' not in answer or 'NOT EQUIVALENT' in answer:
            raise ValueError('unproved technology map')
        cells=cones((d/'net.blif').read_text(),total,n)
        stats=run(d,['yosys','-Q','-T','-p','read_liberty -lib -ignore_miss_func cells.lib; '
                     'read_verilog mapped.v; hierarchy -check -top raw; check -assert; stat -liberty cells.lib'])
        area=float(re.findall(r'Chip area for module .*?: ([\d.]+)',stats)[-1])
        if abs(area-sum(a for a,_ in cells))>.02:raise ValueError('area check')
        (d/'timing.tcl').write_text(STA.format(size=total))
        report=run(d,['sta','-no_init','-exit','timing.tcl'])
        if 'Error:' in report or 'Warning:' in report:raise ValueError('timing warning')
        timing={}
        for src,dst,value in re.findall(r'i_(\d+) \(input\)\s+o_(\d+) \(output\)\s+(-?[\d.]+)',report):
            target=int(dst);slack=float(value)
            if target in timing or int(src)//n!=target or not -100<slack<=2:raise ValueError('timing endpoint')
            timing[target]=slack
        if len(timing)!=total:raise ValueError('missing timed endpoint')
        return [(a,timing[i],hist) for i,(a,hist) in enumerate(cells)],sha(net)

def cpu():return time.process_time()+sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])
def run_labels(args):
    start=time.monotonic();before=cpu()
    programs={}
    cases=[]
    config=sha(Path(__file__).read_bytes()+LIB_HASH.encode()+str(args.batch).encode())
    db=sqlite3.connect(args.out)
    db.execute('CREATE TABLE IF NOT EXISTS info(code text)')
    db.execute('CREATE TABLE IF NOT EXISTS costs(id text primary key,program text,area real,slack real,hist text,groupid text)')
    db.execute('CREATE TABLE IF NOT EXISTS groups(id text primary key,n int,cpu real,wall real)')
    code=db.execute('SELECT code FROM info').fetchone()
    if code and code[0]!=config:raise ValueError('different extraction recipe')
    if not code:db.execute('insert into info values (?)',(config,))
    db.commit()
    done={row[0] for row in db.execute('select id from costs')}
    for info, in read_db(args.pairs,'select info from samples where seed<? order by seed,id',args.stop):
        rec=json.loads(info)
        ids=[]
        for kind in ['source','better']:
            prog=canonical(rec[kind])
            key=identity(prog)
            if key not in done:programs.setdefault(key,prog)
            ids.append(key)
        cases.append((rec['split'],rec['kind'],*ids))
    print('total',len(cases),'unique new programs',len(programs),flush=True)
    items=list(programs.items())
    for i in range(0,len(items),args.batch):
        part=items[i:i+args.batch]
        t1=cpu();t0=time.monotonic()
        out,digest=measure([p for _,p in part])
        with db:
            rows=[(k,json.dumps(p),a,s,json.dumps(cnt),digest) for (k,p),(a,s,cnt) in zip(part,out)]
            db.executemany('insert into costs values(?,?,?,?,?,?)',rows)
            db.execute('insert into groups values(?,?,?,?)',(digest,len(out),cpu()-t1,time.monotonic()-t0))
        print('mapped',i+len(part),'cpu',round(cpu()-before,3),'wall',round(time.monotonic()-start,3),flush=True)
    costs={k:(a,s) for k,a,s in db.execute('select id,area,slack from costs')}
    cnt=defaultdict(Counter)
    for split,kind,left,right in cases:
        a,x=costs[left];b,y=costs[right]
        for key in [split,kind]:
            cnt[key]['cases']+=1
            cnt[key]['tie' if a==b else ('smaller' if b<a else 'larger')]+=1
            if b<a and y>=x-.02:cnt[key]['win']+=1
            if a<b and x>=y-.02:cnt[key]['reverse']+=1
    db.close()
    print(json.dumps(cnt,sort_keys=True),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['pairs','out']:p.add_argument(key,type=Path)
    p.add_argument('--batch',type=int,default=192)
    p.add_argument('--stop',type=int,default=300)
    run_labels(p.parse_args())
