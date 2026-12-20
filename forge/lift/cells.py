"""Compare isolated lane implementations, including reused data/control inputs."""
import argparse,sys,sqlite3,time,json
from pathlib import Path
# A second, unrelated corpus module serves Boolean gate synthesis.
# Resolve word trajectories by package when both decoders are loaded.
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
from lift.corpus import read,source_hash,digest
from algebra import eval_code,verify
ROOT=Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT/'pairs'))
from localcost import canonical,identity,measure,cpu,Graph,LIB_HASH

N=24

def execute(g,plan,rows,inputs,scalar):
    """Realize a shared program. All rows use the same broadcast signals."""
    (i,start),steps=plan
    def bit(mask):return scalar(mask)
    y=bit(start) if i<0 else inputs[i]^start
    for code,j,a,b in steps:
        y=eval_code(code,inputs[j],y,bit(a),bit(b),lambda v:v^1,g.AND,g.XOR)
    return y

def isolate(task,plan):
    verify(task,plan)
    g=Graph(N)
    count=len(task.divisors)
    ports=[2*(j+1) for j in range(count)]
    all_=(1<<len(task.targets))-1
    table={0:0,all_:1}
    def scalar(v):
        if v not in table:
            idx=count+len(table)//2
            if idx>N:raise ValueError('too many broadcast functions')
            table[v]=2*idx
            table[v^all_]=2*idx+1
        return table[v]
    value=execute(g,plan,len(task.targets),ports,scalar)
    steps=[]
    for a,b in g.gates[N+1:]:
        steps.append([(a>>1)-1,(b>>1)-1,(a&1)+2*(b&1)])
    if value>>1<=N:raise ValueError('trivial lane')
    return canonical((steps,(value>>1)-1,value&1),N)

def lookup(path):
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        return {k:(a,s) for k,a,s in db.execute('SELECT digest,area,slack FROM costs')}

def run(args):
    db=sqlite3.connect(args.out)
    setup=digest((source_hash()+LIB_HASH+str(args.batch)).encode()+Path(__file__).read_bytes()+(ROOT/'pairs/localcost.py').read_bytes())
    db.execute('CREATE TABLE IF NOT EXISTS run(config text,watermark int)')
    db.execute('CREATE TABLE IF NOT EXISTS costs(digest text primary key,program text,area real,slack real,batch text)')
    db.execute('CREATE TABLE IF NOT EXISTS groups(digest text primary key,n int,cpu real,wall real)')
    info=db.execute('SELECT * FROM run').fetchone()
    if info and info[0]!=setup:raise ValueError('settings changed')
    if info is None:db.execute('insert into run values (?,0)',(setup,))
    db.commit()
    begin=0 if info is None else info[1]
    seen={r[0] for r in db.execute('SELECT digest FROM costs')}
    print('resume',begin,'rows',len(seen),flush=True)
    start=time.monotonic();t=cpu()
    def flush(part):
        ta=time.monotonic();ca=cpu()
        out,key=measure(list(part.values()),N)
        with db:
            db.executemany('INSERT INTO costs values (?,?,?,?,?)',
                [(k,json.dumps(g),a,s,key) for (k,g),(a,s,_) in zip(part.items(),out)])
            db.execute('insert into groups values(?,?,?,?)',(key,len(part),cpu()-ca,time.monotonic()-ta))
        print('mapped',seed,len(seen),round(cpu()-t,2),round(time.monotonic()-start,2),flush=True)
        part.clear()
    with sqlite3.connect(f'file:{args.input}?mode=ro',uri=True) as source:
        highest=source.execute('SELECT max(seed) FROM problems').fetchone()[0]
    if highest is None or highest<args.stop-1:raise ValueError('incomplete source snapshot')
    pending={}
    snapshot=list(read(args.input,args.stop))
    for seed,key,task,trials in snapshot:
        if seed<begin:continue
        for rec in trials:
            if rec['plan'] is None or not rec['cost']:continue
            program=isolate(task,rec['plan'])
            k=identity(program)
            if k in seen:continue
            seen.add(k)
            pending[k]=program
            if len(pending)==args.batch:flush(pending)
    if pending:flush(pending)
    db.execute('update run set watermark=?',(args.stop,))
    db.commit();db.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--stop',type=int,default=1000)
    run(p.parse_args())
