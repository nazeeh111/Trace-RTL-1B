"""Generate paired datapath implementations on a CPU, with bounded disk and restart."""
from synthetic import Task
import argparse, os, sys, json, re, time, resource, sqlite3, random, tempfile
import hashlib, subprocess, zlib, functools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

LIB_HASH='8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1'
def sha(x):return hashlib.sha256(x).hexdigest()
def fingerprint():
    d=Path(__file__).parent
    return sha((d/'synthetic.py').read_bytes()+(d/'collect.py').read_bytes())

@functools.cache
def areas():
    data=Path(os.environ['LIB']).read_bytes()
    if sha(data)!=LIB_HASH:raise ValueError('library mismatch')
    m={}
    for c in re.split(r'  cell \(',data.decode())[1:]:
        match=re.search(r'area\s+: ([\d.]+)',c)
        if match:m[c.split(')')[0]]=float(match[1])
    return m

def slim(path):
    d=json.loads(path.read_text())['modules']['top']
    ports=d['ports']
    ins=[x for p in ports.values() if p['direction']=='input' for x in p['bits']]
    outs=[x for p in ports.values() if p['direction']=='output' for x in p['bits']]
    rows=[]
    for cell in d['cells'].values():
        typ=cell['type']
        g=cell['connections']
        keys=sorted(g)
        if not all(len(x)==1 for x in g.values()) or keys[-1] not in ('Y','ZN','Z'):raise ValueError('unexpected gate '+typ)
        rows.append([typ]+[g[k][0] for k in keys])
    return [ins,outs,rows]

def run(d,args):
    p=subprocess.run(args,cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
    if p.returncode:raise ValueError('command failed '+p.stdout.decode(errors='replace')[-300:])
    return p.stdout.decode(errors='replace')

def prove(d,x,y):
    (d/'first.v').write_text(x)
    (d/'second.v').write_text(y)
    result=run(d,['yosys','-Q','-T','-p','''read_verilog first.v
rename top gold
read_verilog second.v
rename top gate
miter -equiv -flatten gold gate miter
prep -top miter
sat -verify -prove trigger 0 -set-def-inputs -enable_undef
'''])
    if 'SAT proof finished - no model found: SUCCESS!' not in result:raise ValueError('unproved')

def measure(d,src):
    (d/'train.v').write_text(src)
    run(d,['yosys','-q','-p','''read_verilog train.v
synth -top top -noabc
check -assert
write_json pre.json
abc -liberty cells.lib
clean
write_verilog -noattr -noexpr mapped.v
write_json post.json'''])
    pre=slim(d/'pre.json')
    post=slim(d/'post.json')
    area=round(sum(areas()[g[0]] for g in post[2]),5)
    (d/'sta.tcl').write_text('''read_liberty cells.lib
read_verilog mapped.v
link_design top
create_clock -name virtual -period 2.0
set_input_delay -clock virtual 0.1 [all_inputs]
set_output_delay -clock virtual 0.1 [all_outputs]
set_input_transition 0.05 [all_inputs]
set_load 5 [all_outputs]
check_setup -verbose
report_checks -digits 6
report_worst_slack -max -digits 6
exit
''')
    sta=run(d,['sta','-no_init','-exit','sta.tcl'])
    if 'Error:' in sta:raise ValueError('STA failed')
    slack=re.findall(r'worst slack(?: max)?\s+(-?[\d.]+)',sta)
    valid=slack and 'Warning:' not in sta and -100<float(slack[-1])<2
    return dict(pre=pre,post=post,area=area,slack=float(slack[-1]) if valid else None)

def cpu():
    return sum(sum(resource.getrusage(w)[:2]) for w in [resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN])
def work(args):
    seed,n=args
    task=Task(seed)
    scores=[]
    begin=cpu()
    root=task.render(0)
    seen=set();errors=[]
    with tempfile.TemporaryDirectory() as name:
        d=Path(name)
        (d/'cells.lib').symlink_to(Path(os.environ['LIB']).resolve())
        variants=list(range(1,8))
        random.Random(seed+892).shuffle(variants)
        for v in [0]+variants:
            src=task.render(v)
            if src in seen:continue
            seen.add(src)
            try:
                if v:prove(d,root,src)
                record=measure(d,src)
                record.update(v=v,digest=sha(src.encode()),proof='sat' if v else 'root')
                scores.append(record)
            except (ValueError,subprocess.SubprocessError) as e:
                errors.append((v,str(e)[:320]))
            if len(scores)>=n:break
    return dict(seed=seed,kind=task.kind,w=task.w,root=task.family_id(),split=task.split,scores=scores,errors=errors,
                seconds=round(cpu()-begin,4),rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)

def init(path):
    db=sqlite3.connect(path)
    db.executescript('''CREATE TABLE IF NOT EXISTS metadata(key text primary key,value text);
    CREATE TABLE IF NOT EXISTS cases(seed integer primary key,root text unique,kind text,split text,n int,cpu real,record blob);''')
    return db
def stream(path,split='train',limit=None):
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        for x, in db.execute('SELECT record FROM cases WHERE split=? ORDER BY seed LIMIT ?', (split,limit if limit else -1)):
            yield json.loads(zlib.decompress(x))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('database',type=Path)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--stop',type=int,default=4000)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--variants',type=int,default=5)
    args=p.parse_args()
    areas();db=init(args.database)
    for key,value in [('code',fingerprint()),('variants',str(args.variants)),('library',LIB_HASH)]:
        db.execute('INSERT OR IGNORE INTO metadata VALUES(?,?)',(key,value))
        if db.execute('SELECT value FROM metadata WHERE key=?',(key,)).fetchone()[0]!=value:
            raise ValueError('metadata mismatch')
    db.commit()
    seen=set(x for x, in db.execute('select root from cases'))
    seeds=[]
    for i in range(args.start,args.stop):
        t=Task(i); h=t.family_id()
        if h not in seen:seeds.append((i,args.variants));seen.add(h)
    print('queued',len(seeds),'families',flush=True)
    start=time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        for i,item in enumerate(pool.map(work,seeds,chunksize=1)):
            if item['errors']:print('error',item['seed'],item['errors'][:2],flush=True)
            db.execute('INSERT INTO cases VALUES(?,?,?,?,?,?,?)',
                       (item['seed'],item['root'],item['kind'],item['split'],len(item['scores']),item['seconds'],zlib.compress(json.dumps(item,separators=(',',':')).encode(),3)))
            db.commit()
            if i%20==0 or i==len(seeds)-1:
                print('progress',i+1,'wall_s',round(time.monotonic()-start,2),'total roots, designs, cpu_s',
                      db.execute('SELECT count(*),sum(n),round(sum(cpu),2) from cases').fetchone(),flush=True)
if __name__=='__main__':main()
