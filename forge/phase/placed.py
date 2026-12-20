"""Matched pre-layout and placement training, with an independent target set."""
from virtual import ROOT,annotation,merge,sha
from charge import Demand,Score,Reference
from fit import dataset,evaluate,torch
from ledger import setup
from collections import Counter
from pathlib import Path
import argparse,sqlite3,json,resource,time

def connect(path):return sqlite3.connect(f'file:{path}?mode=ro',uri=True,timeout=60)
def create(args):
    with connect(args.ledger) as db:
        if db.execute('select code from info').fetchone()!=(setup(),):raise ValueError('ledger')
        known={k:(seed,a,s) for k,seed,a,s in db.execute('select id,seed,a,s from graphs')}
    with connect(args.physical) as ref:
        keys=sorted(k for k, in ref.execute('select id from placed'))
    if not keys or any(k not in known or known[k][0]>=args.stop for k in keys):
        raise ValueError('wrong physical data')
    rows=[(k,known[k][1],2.-known[k][2]) for k in keys]
    if args.out.exists():
        with connect(args.out) as db:
            old=db.execute('select * from placed order by id').fetchall()
            if rows!=old:raise ValueError('changed fitting rows')
    else:
        with sqlite3.connect(args.out) as db:
            db.execute('create table placed(id text primary key,area real,delay real)')
            db.executemany('insert into placed values(?,?,?)',rows)
    print('same rows',len(rows),'manifest',sha(json.dumps(keys).encode()),flush=True)

def evaluate_all(args):
    torch.set_num_threads(1)
    if args.min_seed:
        with connect(args.physical) as db:
            keys={k for k, in db.execute('select id from placed')}
        with connect(args.ledger) as db:
            allowed={k for k, in db.execute('select id from graphs where seed>=?',(args.min_seed,))}
        if not keys<=allowed:raise ValueError('training parent in transfer targets')
    start=time.process_time();wall=time.monotonic()
    groups,stats=dataset(args.ledger,args.stop,32,args.physical,annotation,merge)
    samples=groups['mixed']
    result={'data':stats,'start':args.min_seed,'stop':args.stop,'scores':{}}
    for name,path in [('analytic','-')]+args.model:
        if name in result['scores']:raise ValueError('duplicate model name')
        model=Reference() if path=='-' else Score(path).model
        scores=evaluate(model,samples,.7,2.5)
        scores['model']=None if path=='-' else sha(Path(path).read_bytes())
        result['scores'][name]=scores
        print(name,scores['accuracy'],scores['mean_regret'],scores['delay_mae'],flush=True)
    result.update(cpu_wall=[time.process_time()-start,time.monotonic()-wall],
                  peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    args.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('operation',choices=['create','evaluate'])
    for k in ('ledger','physical','out'):p.add_argument(k,type=Path)
    p.add_argument('--model',nargs=2,action='append',default=[])
    p.add_argument('--min-seed',type=int,default=0)
    p.add_argument('--stop',type=int,default=300)
    args=p.parse_args()
    if args.operation=='create':create(args)
    else:evaluate_all(args)
