"""Learn costs of physical repair from self-generated circuits.

Seal each complete program before synthesis. Serialize *connectivity and
cell types* before placement together with per-gate replacement labels.
No layout coordinates, post-repair connectivity or public subject is
an input to inference. A working directory exists for a single circuit.
"""
from banks import (cpu,time,raw,sha,require,Path,json,argparse,Counter,resource,
                 restore,read,random,code as generator)
from lab import (Task,Relation,generate,fix,torch,db_open,zlib,fetch,modelparts,arm,
                library,verilog,complete,program,code as control)
from overhead import (setup,stages,area_table,implement,aig,tempfile,environment,
                subprocess,re,code as measure)
import math


def code():return sha(Path(__file__).read_bytes()+(generator()+control()+measure()).encode())


def circuit(before,after):
    """Represent one padded structural netlist and its matched sizing labels."""
    def ports(direction):
        return [i for v in before['ports'].values() if v['direction']==direction for i in v['bits']]
    inputs,outputs=ports('input'),ports('output')
    numbered={v:i for i,v in enumerate(inputs)}
    order=sorted(before['cells'])
    labels=[]
    missing=0
    def family(kind):return re.sub('_X[0-9]+$','',kind)
    def wires(c,direction):
        for p,links in c['connections'].items():
            if c['port_directions'][p]==direction:
                require(len(links)==1,'wide cell')
                yield p,links[0]
    for name in order:
        c=before['cells'][name]
        _,v=next(iter(wires(c,'output')))
        require(v not in numbered and len(list(wires(c,'output')))==1,'driver')
        numbered[v]=len(numbered)
        target=after['cells'].get(name,{}).get('type','')
        if family(c['type'])!=family(target):
            target=''
            missing+=1
        labels.append(target)
    nodes=[]
    for name in order:
        c=before['cells'][name]
        args=[[p,numbered[v]] for p,v in sorted(wires(c,'input'))]
        nodes.append([c['type'],args])
    return dict(inputs=len(inputs),outputs=[numbered[v] for v in outputs],gates=nodes),labels,missing


def expose(d,top,record):
    def design(label):
        q=json.loads((d/(label+'_stat.json')).read_bytes())
        return q['modules'][top]
    before=design('padded')
    after=design('electrical')
    g,labels,missing=circuit(before,after)
    prices=area_table(d)
    base=sum(prices[k] for k,x in g['gates'])
    require(abs(base-record['stages']['padded']['area'])<.002,'cell bill')
    changed=sum(int(v and v!=k) if v else 0 for (k,x),v in zip(g['gates'],labels,strict=True))
    residual=record['stages']['electrical']['area']-sum(prices[k] for k in labels if k)
    return dict(net=g,truth=labels,missing=missing,changed=changed,leftover=round(residual,5))


def placement(text,top,side,platform):
    clock=time.monotonic()
    t=cpu()
    record=dict(rtl=sha(text),side=side,top=top)
    with tempfile.TemporaryDirectory(prefix='trace-sizing-') as parent:
        try:
            d=Path(parent)/'stages'
            setup(d)
            for name in ('spec','candidate'):(d/(name+'.v')).write_bytes(text)
            aig(d,'spec',top)
            q=implement(d,'candidate',top)
            record.update(mapped=q)
            physical=stages(d,platform,top,side,q)
            local=expose(d,top,physical)
            record.update(physical=physical,local=local)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired,ValueError,ArithmeticError) as e:
            record['error']=type(e).__name__
    return dict(record,cpu=cpu()-t,wall=time.monotonic()-clock,peak=resource.getrusage(0).ru_maxrss)


def configurations(row,lib,nets):
    rng=random.Random('load.1/'+row['digest'])
    width=row['width']
    style=arm(row)
    task=Task(Relation(restore(row),style),lib)
    # One tree per comparison. A second circuit about the same
    # function cannot be given a looser die, library or timing contract.
    method=rng.choice(['bk','bk','bk','sk','linear','ks'])
    variants={'catalogue':(None,None),'map':(nets['map'][0],'mapping'),'policy':nets['policy']}
    selected=dict(classic=fix(task,width))
    stats={}
    for tag,(net,view) in variants.items():
        choices,steps=generate(task,width,tag,net,view)
        selected[tag]=choices[0]
        stats[tag]=steps
    if len({v[1].cols for v in selected.values()})<3:
        selected['root']=program(task,width,())
    g,c,proof=complete(row,task,selected,method,'mux')
    side=max(40,8*math.ceil((7+math.sqrt(max(b.score()[0] for b in g.values())/.4))/8))
    return g,dict(style=style,tree=method,actions=c,proof=proof,stats=stats,side=side)


def collect(a):
    torch.set_num_threads(1)
    book=read(a.parents)
    lib=library()
    nets,checkpoints=modelparts(a)
    cfg=dict(engine=code(),book=sha(raw(book)),models=checkpoints,lib=environment(a.platform))
    print(sha(raw(cfg)),flush=True)
    db=db_open(a.out,cfg)
    stats=Counter()
    for j,r in enumerate(book['parts']['train'][a.start:a.end],a.start):
        if j%a.lanes!=a.lane:continue
        key=r['digest'],'train',j
        rec=fetch(db,key)
        if not rec:
            t=cpu()
            graphs,details=configurations(r,lib,nets)
            response={}
            for h,g in graphs.items():
                y=placement(verilog(g),'top',details['side'],a.platform)
                response[h]=y
                x=y.get('local',{})
                z=y.get('physical',{}).get('stages',{})
                if stats['n']<2 or 'error' in y:
                    print(j,h[:6],y.get('mapped',{}).get('area'),z.get('placed',{}).get('area'),
                      len(x.get('truth',[])),x.get('missing'),x.get('changed'),x.get('leftover'),
                      round(y['cpu'],2),y.get('error',''),flush=True)
            rec=dict(meta=details,source=r['digest'],observations=response,cpu=cpu()-t)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(rec),5)))
        stats.update(n=1,graphs=len(rec['observations']),cpu=rec['cpu'])
        for y in rec['observations'].values():
            z=y.get('local')
            if z:
                stats.update(gates=len(z['truth']),unmatched=z['missing'],changed=z['changed'])
            else:stats.update(failure=1)
        if stats['n']<=2 or stats['n']%4==0:print(j,dict(stats),flush=True)
    print(dict(stats),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('parents','frozen','platform','out'):p.add_argument(k,type=Path)
    for k,v in dict(lanes=1,lane=0,start=1024,end=1408).items():p.add_argument('--'+k,type=int,default=v)
    collect(p.parse_args())
