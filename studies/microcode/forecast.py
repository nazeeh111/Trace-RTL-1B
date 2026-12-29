"""Estimate cell resizing from the pre-placement netlist only.

The reproduction path takes *known* designs whose placed and routed
measurements were collected separately. It cannot approve any program.
The pre-placement graphs are private and need not be distributed.
"""
from fit_fanout import (restore,pack,torch,sha,raw,Path,require,np,time,cpu,json,write,
                         resource,Counter,argparse,code as learner)
from fanout import example
from placement_data import circuit,db_open,zlib,fetch
from overhead import (FILES,validate,area_table,account,setup,run,aig,implement,tempfile,
                      sources,reconstruct,recover,library,verify,rtl,generate,environment,code as cost)


def code():return sha(Path(__file__).read_bytes()+learner().encode()+cost().encode())


def padded(d,platform,top,metrics):
    validate(top)
    costs=area_table(d)
    for f,h in FILES.items():
        body=(platform/f).read_bytes()
        require(h==sha(body),'library mismatch')
        (d/f).write_bytes(body)
    require(sha((d/'candidate_mapped.v').read_bytes())==metrics['sha'],'mapped identity')
    tie='hilomap -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z' if metrics['constants'] else ''
    run(d,'clean',['yosys','-s','clean.ys'],f'''read_liberty -lib -ignore_miss_func cells.lib
read_verilog candidate_mapped.v
hierarchy -top {top}
clean -purge
{tie}
check -assert
write_verilog -noattr -noexpr clean.v
''')
    run(d,'pad',['openroad','-no_init','-threads','1','-exit','pad.tcl'],f'''read_lef tech.lef
read_lef macro.lef
read_liberty cells.lib
read_verilog clean.v
link_design {top}
buffer_ports
write_verilog padded.v
''')
    q=account(d,top,'padded',costs)
    before=json.loads((d/'padded_stat.json').read_bytes())['modules'][top]
    net,_,unused=circuit(before,before)
    require(not unused,'unmatched cells')
    return net,q


def generate_net(text,top,platform):
    t=cpu()
    w=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='predict-load-') as parent:
        d=Path(parent)/'stage'
        setup(d)
        for tag in ('spec','candidate'):(d/(tag+'.v')).write_bytes(text)
        aig(d,'spec',top)
        q=implement(d,'candidate',top)
        g,a=padded(d,platform,top,q)
        return dict(rtl=sha(text),mapped=q,padded=a,net=g,cpu=cpu()-t,wall=time.monotonic()-w)


def observed(text,top,platform,d):
    uid=sha(text)
    key=(uid,'analysis/'+uid,0)
    q=fetch(d,key)
    if q is None:
        q=generate_net(text,top,platform)
        q.update(seal=sha(raw(q['net'])))
        with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(q),5)))
    require(q['rtl']==key[0] and q['seal']==sha(raw(q['net'])),'graph mismatch')
    return q


def predict(models,g,side):
    t=cpu()
    x,ids,sz=pack([example(g,side)])
    padded=x.area.gather(1,x.initial[:,None]).sum().item()
    answers={}
    with torch.inference_mode():
        for k,net in models.items():
            y,e,b,h=net(x,ids)
            size=h[-1].argmax(-1)
            answers[k]=dict(electrical=e.item(),final=y.item(),added=b.item(),
                    changed=int((size!=x.initial).sum()),cells=len(size))
    return dict(predictions=answers,padded=padded,model_cpu=cpu()-t)


def jobs(root,name,src):
    for label,folder,tag in (('learned','rotation/mix51b','map.high3.bk'),
                             ('fixed','weave/standard50','steady.greedy.0.linear.mux.solo')):
        screening=json.loads((root/folder/(name+'.json')).read_bytes())
        if label=='learned':
            cfg=screening['cfg']['inputs']
            s=recover(src,cfg['main'],cfg['other'])
            g=reconstruct(s,screening['actions'][tag],library())
            verify(s,g)
            top,text=s.top,rtl(s,g)
        else:top,text,_=generate(src,screening,tag)
        yield label,text,top


def compare(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=cpu()
    env=environment(a.platform)
    d=db_open(a.cache,dict(tool=env,protocol=code()))
    nets={f.parent.name:restore(f)[0] for f in a.weights}
    require(len(nets)==len(a.weights),'distinct model names')
    base=Path(__file__).resolve().parent/'results/scr1'
    plans={}
    for name,src in sources(a):
        for label,text,top in jobs(a.root,name,src):
            v=observed(text,top,a.platform,d)
            result=predict(nets,v['net'],80)
            # Only now read the outcomes. No timing, coordinates,
            # platform repairs or net names are supplied to the models.
            q=json.loads((base/(label+'-placement.json')).read_bytes())
            require(q['candidate']==sha(text) and q['mapped']['sha']==v['mapped']['sha'] and
                    q['stages']['padded']['sha']==v['padded']['sha'],'new implementation')
            require(abs(v['padded']['area']-result['padded'])<.01,'wrong padded area')
            truth={k:p['area'] for k,p in q['stages'].items()}
            plans[label]=dict(candidate=sha(text),net=v['seal'],observed=truth,mapping_cpu=v['cpu'],**result)
            print(label,truth,{k:round(r['final'],2) for k,r in result['predictions'].items()},flush=True)
    require(set(plans)=={'learned','fixed'},'missing result')
    weights={f.parent.name:sha(f.read_bytes()) for f in a.weights}
    write(a.out,dict(config=dict(engine=code(),models=weights,environment=env),
         observations=plans,cpu=cpu()-t,peak=resource.getrusage(0).ru_maxrss))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','platform','root','cache','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs=1,default=['scr1_pipe_ialu'])
    p.add_argument('--weights',type=Path,nargs='+',required=True)
    compare(p.parse_args())
