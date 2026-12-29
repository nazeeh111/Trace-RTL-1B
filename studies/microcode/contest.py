"""Matched-budget program construction, recording successful and failed queries."""
from direct_write import (read,require,sha,raw,Path,cpu,time,random,torch,resource,argparse,json,Counter,
        library,db_open,zlib,fetch,stamp,outcome,trial,render,stats,code as compiler)
from fast_two_wire import contextmanager,subprocess,sys


def code():return sha(Path(__file__).read_bytes()+compiler().encode())


@contextmanager
def client(a):
    cmd=[sys.executable,str(Path(__file__).resolve().with_name('construct_server.py')),a.writer,
         '--beam',str(a.beam),'--limit',str(a.limit),'--extra',str(a.extra),'--cache',str(a.cache),
         '--mode',str(a.mode),'--prior',a.prior]
    if a.file:cmd.extend(['--file',str(a.file)])
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stdin=subprocess.PIPE) as p:
        def take():
            line=p.stdout.readline()
            require(line,'decoder failed')
            return json.loads(line)
        init=take()
        def solve(tasks):
            if not tasks:return dict(out={},cpu=0.,stats={})
            require(len(tasks)<=512,'too many questions')
            p.stdin.write(raw(tasks)+b'\n')
            p.stdin.flush()
            answer=take()
            require(set(tasks)==set(answer['out']),'incomplete response')
            return answer
        try:yield init,solve
        finally:
            p.stdin.close()
            require(p.wait()==0,'decoder exit')


def expand(books,lib,a):
    jobs=[]
    table={}
    for row in books:
        rel,offers,tasks=trial(row,lib,a)
        jobs.append((row,rel,offers))
        table.update(tasks)
    return jobs,table


def run(a):
    torch.set_num_threads(1)
    book=read(a.parents)
    lib=library()
    with client(a) as (info,solve):
        opts={k:v for k,v in vars(a).items() if k not in ('parents','out','start','end','file')}
        config=dict(engine=code(),book=sha(raw(book)),settings=opts,policy=info['cfg'],
                    technology=stamp() if a.map else None)
        print(sha(raw(config)),round(info['setup'],3),flush=True)
        db=db_open(a.out,config)
        bins=Counter()
        require(a.start%a.chunk==a.end%a.chunk==0,'unaligned trial')
        for n in range(a.start,a.end,a.chunk):
            rows=book['parts'][a.part][n:n+a.chunk]
            require(len(rows)==a.chunk,'missing inputs')
            key=sha(raw([x['digest'] for x in rows])),a.part,n
            rec=fetch(db,key)
            if not rec:
                t=cpu()
                wall=time.monotonic()
                jobs,table=expand(rows,lib,a)
                answer=solve(table)
                results=[]
                pool={}
                for row,rel,offers in jobs:
                    details,graphs=render(row,lib,rel,offers,answer['out'],a)
                    results.append(dict(details,parent=row['digest']))
                    pool.update(graphs)
                measured=outcome(pool) if a.map else {}
                rec=dict(results=results,decoder=answer,measurement=measured,
                    cpu=cpu()-t,wall=time.monotonic()-wall)
                with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(rec),5)))
            stats(rec,bins)
            if n-a.start<2*a.chunk or (n//a.chunk)%8==7:
                print(n,{k:round(v,2) for k,v in bins.items()},flush=True)
        print('total',dict(bins),resource.getrusage(0).ru_maxrss)


def parse():
    p=argparse.ArgumentParser()
    for k in ('parents','out'):p.add_argument(k,type=Path)
    p.add_argument('writer')
    p.add_argument('--file',type=Path)
    p.add_argument('--part',choices=['train','selection','transfer'],default='train')
    p.add_argument('--prior',choices=['quantized','disabled','permuted','conditional'],default='quantized')
    p.add_argument('--style',default='steady',choices=['shuffle','free','blank','steady'])
    p.add_argument('--encoding',nargs='+',default=['cofactor','polynomial','binary'])
    p.add_argument('--map',action='store_true')
    for k,v in dict(beam=3,limit=10,extra=0,cache=128,budget=6,inputs=8,start=1408,end=1472,chunk=4,mode=0).items():
        p.add_argument('--'+k,type=int,default=v)
    return p.parse_args()


if __name__=='__main__':run(parse())

