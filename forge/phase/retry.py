"""Preserve every attempt. Requeue only tool timeouts in a separate snapshot."""
from pathlib import Path
import argparse,json,sqlite3

def snapshot(first,second):
    if first.resolve()==second.resolve() or second.exists():raise ValueError('new output required')
    with sqlite3.connect(f'file:{first}?mode=ro',uri=True) as db,sqlite3.connect(second) as out:
        db.backup(out)
        out.execute("create table timeouts as select * from cost where success=0 and reason like 'TimeoutExpired %'")
        if out.execute("select count(*) from placed join timeouts using(id)").fetchone()[0]:raise ValueError('inconsistent rows')
        out.execute('delete from cost where id in (select id from timeouts)')
        return dict(attempts=db.execute('select count(*) from cost').fetchone()[0],
                    requeued=out.execute('select count(*) from timeouts').fetchone()[0])

def report(second):
    with sqlite3.connect(f'file:{second}?mode=ro',uri=True) as db:
        attempts=[]
        for row in db.execute('select * from timeouts order by seed,id'):
            identifier,seed,cpu,wall,success,reason=row
            now=db.execute('select cpu,wall,success,reason from cost where id=?',(identifier,)).fetchone()
            if not now:raise ValueError('incomplete retries')
            attempts.append(dict(id=identifier,seed=seed,first=[cpu,wall,success,reason],second=now))
        n,valid,cpu,wall=db.execute('select count(*),sum(success),sum(cpu),sum(wall) from cost').fetchone()
        return dict(cases=n,valid=valid,improved=sum(o['second'][2] for o in attempts),
                    cpu=cpu+sum(o['first'][0] for o in attempts),
                    wall=wall+sum(o['first'][1] for o in attempts),timeout_history=attempts)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('second',type=Path)
    p.add_argument('--from-database',type=Path)
    a=p.parse_args()
    print(json.dumps(snapshot(a.from_database,a.second) if a.from_database else report(a.second),indent=2))
