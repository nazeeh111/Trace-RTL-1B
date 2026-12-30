"""Replay selected training discoveries through RTL, ABC and OpenROAD.

Selection explicitly depends on prior mapped results. This tests whether
individual surprises persist. It cannot estimate held-out gains. Across
methods and both rebuilds keep the original physical footprint, pinned
platform, native electrical repair and 2 ns contract identical.
"""
from rollouts import (Path,sys,sha,raw,read,json,cpu,require,argparse,stamp,fetch,db_open,boot,
        Decoder,Bank,proposal,validate,library,zlib,code as sampled)
from silhouette import result_db,environment,side,verilog,approved,layout_code
import routes
from unittest.mock import patch
from types import SimpleNamespace


def code():return sha(Path(__file__).read_bytes()+(sampled()+layout_code()).encode())


def select(r):
    valid={}
    for index,q in enumerate(r['proposals']):
        h=q['graph']
        p=r['prices'][h]
        if p.get('slack',-1)<0:continue
        labels=['base'] if 'reference' in q else list(q['offer']['roles'])
        for key in labels:
            value=(p['area'],index,h)
            valid[key]=min(value,valid.get(key,value))
    require({'base','novel','retrieve'}<=valid.keys(),'incomplete comparison')
    return {k:valid[k][2] for k in ('base','retrieve','novel')}


def route(origin,g,platform):
    original=routes.route
    def native(folder,destination,platform,*,side,repair,targeted):
        require(repair is True and targeted=='guarded','unrecognized repair mode')
        result=original(folder,destination,platform,side=side,repair=True,targeted=False)
        if result.get('verified'):
            require(result.get('side')==side and result.get('repair') is True and
                result.get('targeted') is False and result.get('density')==.4,'different sizing')
        return result
    with patch.object(routes,'route',native):return routes.run(origin,g,platform)


def probe(a):
    boot()
    model=Decoder(a.net)
    bank=Bank(a.corpus,model)
    book=read(a.book)
    src=db_open(a.ledger)
    config=json.loads(src.execute('select config from header').fetchone()[0])
    require(config['book']==sha(raw(book)) and config['model']==model.digest and
        config['scope']=='train' and config['technology']==stamp() and config['engine']==sampled(),
        'changed nominations')
    out=result_db(a.out,dict(engine=code(),sampled=config,platform=environment(a.platform),
           selection='post hoc development',origin='best feasible reference in prior AIG mapping'))
    choices=SimpleNamespace(**config)
    lib=library()
    for i in a.rows:
        row=book['parts']['train'][i]
        key=row['digest']
        r=fetch(src,(key,'train',i))
        require(r and r['parent']==key and row['width']==r['width'],'different parent')
        values,actions,graphs,stats=proposal(row,model,bank,choices,lib)
        require(sha(raw(actions))==r['choices']==sha(raw(r['proposals'])) and
            set(graphs)==set(r['prices']),'different candidate pool')
        by=select(r)
        pool={h:graphs[h] for h in set(by.values())}
        validate(values,r['width'],pool)
        origin=graphs[by['base']]
        print('training case',i,by,side(origin),flush=True)
        for t in range(a.repeats):
            for label,h in by.items():
                ident=key,h,t
                past=out.execute('select payload from vertices where parent=? and graph=? and trial=?',
                    ident).fetchone()
                if past:record=json.loads(zlib.decompress(past[0]))
                else:
                    record=route(origin,graphs[h],a.platform)
                    with out:out.execute('insert into vertices values(?,?,?,?)',
                                        (*ident,zlib.compress(raw(record))))
                require(record['graph']==h and record['source']==by['base']
                    and record['candidate']==sha(verilog(graphs[h])) and record['spec']==sha(verilog(origin))
                    and record['side']==side(origin),'unexpected route')
                p=record.get('physical',{})
                b=record.get('result_impl',{})
                print(i,label,t,record['verified'],b.get('area'),b.get('slack'),approved(record),
                      p.get('area'),p.get('slack'),record['cpu'],record.get('reason') or p.get('error',''),
                      flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('net','book','corpus','ledger','out','platform'):p.add_argument(k,type=Path)
    p.add_argument('--rows',type=int,nargs='+',required=True)
    p.add_argument('--repeats',type=int,default=2,choices=(1,2))
    probe(p.parse_args())
