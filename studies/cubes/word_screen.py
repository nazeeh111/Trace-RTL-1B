"""Exploratory evaluation on exposed word cuts, never acceptance evidence."""
from wordcuts import (source,module,inspect,Compiler,rewrite,Path,sha,require,json,
          time,tempfile,Universe,Counter,raw,argparse,digest)
from propose_cubes import (construct_solution,restore,torch,code as scorer)
from interventions import cpu,stamp
from audit import write,audit


def check_one(cut,g,c):
    u=Universe(c.order,cap=250000)
    require(u.load(cut.ref)==u.load(g),'word proof')
    return len(u.nodes)


def policies(models,a):
    roles={}
    for k in a.kind:roles[k]=(k,None,1,0.)
    for k,v in models.items():roles[k]=('model',v,1,0.)
    for cap in a.slots:
        z={s:(s,None) for s in a.compare}
        z.update({k:('model',v) for k,v in models.items()})
        for b in a.bias:
            for k,(role,v) in z.items():
                name=k+'-'+str(cap)+'-'+str(b)
                roles[name]=(role,v,cap,b)
    return roles


def candidates(comp,cut,roles,order,a):
    pool={}
    choices={}
    c=cut.alternatives[order]
    for name,(role,net,cap,bias) in roles.items():
        g,q=construct_solution(c,role,net=net,cap=cap,effort=a.effort,bias=bias)
        q['bdd']=check_one(cut,g,c)
        whole=rewrite(comp.g,[(cut,g)])
        sig=sha(whole.binary())
        q.update(full=whole.score(),sha=sig)
        choices[name]=q
        pool[sig]=whole
        print(name,sig[:7],g.score(),whole.score(),q['result']['units'],q['result']['free'],
                    len(q['forced']),round(q['cpu'],3),flush=True)
    return pool,choices


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models={}
    checks={}
    for pair in a.model:
        name,f=pair.split('=',1)
        p=Path(f)
        require(name.isidentifier() and name not in models,'network labels')
        models[name]=restore(p)[0]
        checks[name]=sha(p.read_bytes())
    roles=policies(models,a)
    root=Path(__file__)
    protocol=dict(engine=scorer(),versions=sha(root.read_bytes()+(root.parent/'wordcuts.py').read_bytes()),
             models=checks,roles=list(roles),effort=a.effort,measure=a.measure,library=stamp(),
             filters=[a.cut,a.order,a.width,a.full,a.pareto])
    a.out.mkdir(parents=True,exist_ok=True)
    for name in a.only:
        rtl=source(a.inputs,name)
        top,m=module(rtl)
        comp=Compiler(m)
        orig=comp.run()
        tick=cpu()
        cuts,info=inspect(comp,width=a.width)
        print(name,orig.score(),info,round(cpu()-tick,3),flush=True)
        rates={}
        for cut in cuts:
            if a.cut and cut.index not in a.cut:continue
            for order,c in cut.alternatives.items():
                if order not in a.order:continue
                dest=a.out/(name+'-'+str(cut.index)+'-'+str(order)+'.json')
                if dest.exists():
                    saved=json.loads(dest.read_bytes())
                    require(saved['protocol']==protocol and saved['source']==sha(rtl),'changed job')
                    rates.update(saved['measurements'])
                    if saved.get('done'):continue
                tick=cpu()
                print('cut',cut.index,cut.family,cut.saving,cut.ref.score(),order,c.width,flush=True)
                pool,choices=candidates(comp,cut,roles,order,a)
                result=dict(source=sha(rtl),protocol=protocol,parent=name,chain=digest(c),cut=cut.index,
                    index=order,choices=choices,measurements={},original=orig.score(),prepare=cpu()-tick)
                write(dest,result)
                if a.measure:
                    for h,new in pool.items():
                        if a.pareto and new.score()[0]>orig.score()[0]:continue
                        if h not in rates:
                            proposal=new.verilog(top,m['ports'],recover=False).encode()
                            with tempfile.TemporaryDirectory(prefix='word-impl-') as tmp:
                                rates[h]=audit(Path(tmp)/'out',rtl,proposal,top,canonical=True,replay=a.full)
                        r=rates[h]
                        result['measurements'][h]=r
                        print('audit',h[:7],r.get('verified'),r.get('original_impl',{}).get('area'),
                              r.get('result_impl',{}).get('area'),r.get('result_impl',{}).get('slack'),
                              r.get('error'),flush=True)
                        write(dest,result)
                result.update(done=True,cpu=cpu()-tick)
                write(dest,result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--model',nargs='*',default=[])
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--order',nargs='+',type=int,default=list(range(4)))
    p.add_argument('--cut',nargs='+',type=int)
    p.add_argument('--slots',nargs='*',type=int,default=[12])
    p.add_argument('--bias',type=float,nargs='+',default=[0.])
    p.add_argument('--kind',nargs='*',default=['binary','components','semantic'])
    p.add_argument('--compare',nargs='*',default=['classic','total','semantic'])
    p.add_argument('--width',type=int,default=8)
    p.add_argument('--effort',type=int,default=1)
    for k in ('measure','full','pareto'):p.add_argument('--'+k,action='store_true')
    run(p.parse_args())
