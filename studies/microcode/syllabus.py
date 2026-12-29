"""Relations for learning from complete programmable arithmetic, without a chosen circuit."""
from birth import Relation,read,restore,openings,arm,cpu,sha,raw,argparse,Path,require,Counter,code
import sqlite3,json,zlib,resource


def generate(book,a):
    con=sqlite3.connect(a.db,timeout=120)
    con.execute('pragma journal_mode=wal')
    con.execute('create table if not exists cases (i integer primary key, digest text unique, item blob)')
    con.execute('create table if not exists identity (name text primary key,value text)')
    opts=sha(raw([sha(Path(__file__).read_bytes()),code(),sha(raw(book)),a.styles,a.inputs,a.budget]))
    with con:con.execute("insert or ignore into identity values('source',?)",(opts,))
    require(con.execute("select value from identity where name='source'").fetchone()==(opts,),'mixing sources')
    seen=set(k for k, in con.execute('select i from cases'))
    stats=Counter()
    for i in range(a.start,a.end,a.stride):
        if i in seen:continue
        row=book['parts']['train'][i]
        t=cpu()
        tasks={}
        groups={}
        for name in a.styles:
            key=arm(row) if name=='mixed' else name
            rel=Relation(restore(row),key)
            views=list(openings(rel,a.budget,a.inputs))
            for p in views:
                require(p.id not in tasks or p.task==tasks[p.id],'digest collision')
                tasks[p.id]=p.task
            groups[key]=[p.id for p in views]
        result=dict(groups=groups,questions=tasks,cpu=cpu()-t)
        with con:con.execute('insert into cases values(?,?,?)',(i,row['digest'],zlib.compress(raw(result),3)))
        stats.update(n=1,tasks=len(tasks),cpu=result['cpu'])
        if stats['n'] in (1,4) or stats['n']%64==0:print(i,dict(stats),flush=True)
    print(dict(stats),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('parents','db'):p.add_argument(k,type=Path)
    p.add_argument('--styles',nargs='+',choices=['steady','free','blank','mixed'],default=['steady','free','blank'])
    for k,v in dict(start=0,end=4096,stride=1,budget=6,inputs=8).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    generate(read(a.parents),a)
