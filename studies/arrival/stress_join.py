"""Separate control-path measurements from proof and learning partitions."""
from stress import (Path,sha,raw,cpu,require,read,library,db_open,fetch,json,Counter,stamp,
        resource,zlib,argparse,lab,Graph,sys,sqlite3,fold,table,append,time,gc,archive,
        open_data,reconstruct,layout,code as direct)
from join_costs import value


def code():return sha(Path(__file__).read_bytes()+direct().encode())


def run(a):
    t=cpu()
    lab.torch.set_num_threads(1)
    b=read(a.book)
    source,cfg=open_data(b,a.bank)
    lib=library()
    db=table(a.out)
    z=Counter()
    if a.supplement:
        helper=db_open(a.supplement)
        spec=json.loads(helper.execute('select config from header').fetchone()[0])
        require(spec['source']==cfg and spec['engine']==layout(),'changed equivalence')
    else:helper=None
    if a.rtl:
        costs=db_open(a.rtl)
        hardware=json.loads(costs.execute('select config from header').fetchone()[0])
        require(hardware['engine']==direct() and hardware['source']==cfg and
            hardware['protocol']==stamp(),'hardware source')
    else:hardware=None
    with db:db.execute('create table if not exists delays(h text primary key, info blob)')
    tags=[('movement',a.n),('stress',a.prefix if hardware else 0)]
    for tag,stop in tags:
        if stop==0:continue
        settings=raw([archive(),code(),cfg,tag,bool(a.supplement),hardware if tag=='stress' else None])
        with db:db.execute('insert or ignore into list values(?,?)',(tag,settings))
        require(db.execute('select settings from list where tag=?',(tag,)).fetchone()[0]==settings,
                'changed sources')
        for i in range(stop):
            row=b['parts']['train'][i]
            p=row['digest']
            key=(p,'train',i)
            if db.execute('select 1 from seen where tag=? and idx=?',(tag,i)).fetchone():
                z['existing']+=1
                continue
            v=fetch(source,key)
            require(v and v['parent']==p,'missing movement '+str(i))
            _,pool=reconstruct(row,v,lib,cfg)
            if tag=='movement':
                obs={h:{'proxy':m} for h,m in v['metrics'].items() if v['detail']['valid'][h]}
                if helper is not None and len(obs)<len(pool):
                    rec=fetch(helper,key)
                    require(rec and rec['before']==sha(raw(v)),'missing recovery '+str(i))
                    for h,m in rec['metrics'].items():
                        require(rec['checks'][h]['checked']=='proved' and h not in obs,'bad recovery')
                        obs[h]={'proxy':m}
            else:
                trial=fetch(costs,key)
                require(trial and trial['source']==sha(raw(v)) and
                       set(trial['planned'])==set(trial['metrics']),'unfinished observations '+str(i))
                obs={}
                for h,m in trial['metrics'].items():
                    require(v['detail']['valid'][h] and sha(lab.verilog(pool[h]))==m['rtl'] and
                      abs(m['delay']+m['slack']-1.8)<.0002,'physical join')
                    signals={k:m[k] for k in ('delay','heavy','peak','pins','bottleneck','sha','path')}
                    with db:db.execute('insert or ignore into delays values(?,?)',(h,raw(signals)))
                    require(db.execute('select info from delays where h=?',(h,)).fetchone()[0]==raw(signals),
                       'critical path changed')
                    obs[h]={'rtl':m}
            append(db,tag,i,p,{h:pool[h] for h in obs},obs,z)
            z[tag]+=1
            if i%16==0:
                print(tag,i,dict(z),round(cpu()-t,4),flush=True)
                gc.collect()
    print('total',dict(z),round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','bank','out'):p.add_argument(k,type=Path)
    for k in ('supplement','rtl'):p.add_argument('--'+k,type=Path)
    for k,v in dict(n=96,prefix=0).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
