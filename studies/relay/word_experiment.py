"""Diagnostic timing experiments on explicitly exposed word-level circuits.

This screening pass proves the local substitution, compares mapped AIGs
and measures the whole-module result. It never returns a deployment RTL.
Use the independent audit with replay on selected results.
"""
from chain import build,code,tuples,Path,Universe,require,sha,raw,time
from wordcuts import module,source,Compiler,inspect,rewrite,json,tempfile,argparse,digest
from interventions import cpu,stamp
from audit import (setup,write,check_syntax,frontend,check_protected,all_defined,
                   unrestricted,implement,aig,audit)


class Probe:
    def __init__(self,path,src,top):
        setup(path)
        self.d=path
        self.top=top
        spec=unrestricted(src)
        (path/'spec.v').write_bytes(spec)
        (path/'original.v').write_bytes(src)
        check_syntax(spec,True)
        self.iface=frontend(path,'spec',top)
        check_protected(path,'spec',top,self.iface,True)
        all_defined(path,'spec',top,self.iface)
        aig(path,'spec',top)
        self.default=implement(path,'original',top)

    def test(self,candidate,recipe='abc'):
        d,top=self.d,self.top
        (d/'candidate.v').write_bytes(candidate)
        check_syntax(candidate)
        require(self.iface==frontend(d,'candidate',top),'changed interface')
        check_protected(d,'candidate',top,self.iface,True)
        all_defined(d,'candidate',top,self.iface)
        stats=implement(d,'candidate',top,style=recipe)
        require(stats['constants']==self.default['constants'],'constants')
        return stats


class Task:
    def __init__(self,path,record):
        saved=json.loads(record.read_bytes())
        self.key=saved['parent']
        self.src=source(path,self.key)
        require(saved['source']==sha(self.src),'source mismatch')
        self.top,self.mod=module(self.src)
        self.comp=Compiler(self.mod)
        base=self.comp.run()
        idx=saved['cut']
        order=saved['index']
        cuts,_=inspect(self.comp,budget=max(6,idx+1),variant=order+1)
        self.cut=next(q for q in cuts if q.index==idx)
        self.c=self.cut.alternatives[order]
        require(digest(self.c)==saved['chain'],'chain mismatch')
        self.plans={k:tuples(v['program']) for k,v in saved['choices'].items()}
        self.meta=dict(source=sha(self.src),chain=digest(self.c),original=base.score(),
                   cut=idx,order=order,plans=sha(raw(self.plans)),library=stamp(),engine=code(),
                   runner=sha(Path(__file__).read_bytes()))

    def emit(self,g):
        u=Universe(self.c.order,cap=250000)
        require(u.load(self.cut.ref)==u.load(g),'local BDD proof')
        whole=rewrite(self.comp.g,[(self.cut,g)])
        v=whole.verilog(self.top,self.mod['ports'],recover=False).encode()
        return v,dict(bdd=len(u.nodes),score=whole.score(),rtl=sha(v),full=sha(whole.binary()))


def propose(task,a):
    for tag in a.plan or sorted(task.plans):
        for hint in a.policy:
            policy,sep,n=hint.partition('.')
            name=tag+'_'+hint
            if a.take and name not in a.take:continue
            g,info=build(task.c,task.plans[tag],policy,int(n) if sep else 8)
            yield name,g,info


def explore(a):
    tick=cpu()
    start=time.monotonic()
    task=Task(a.inputs,a.record)
    meta=dict(task.meta,mode=a.mode)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    result=dict(meta=meta,cases={},records={})
    if a.out.exists():
        result=json.loads(a.out.read_bytes())
        require(raw(meta)==raw(result['meta']),'experiment changed')
    with tempfile.TemporaryDirectory(prefix='relay-') as tmp:
        if a.mode=='probe':
            fixture=Probe(Path(tmp)/'flow',task.src,task.top)
            result['default']=fixture.default
        for name,g,info in propose(task,a):
            if name in result['cases']:continue
            v,extra=task.emit(g)
            info.update(extra)
            key=info['rtl']
            if key not in result['records']:
                t=cpu()
                if a.mode=='probe':r=fixture.test(v)
                elif a.mode=='audit':
                    with tempfile.TemporaryDirectory(prefix='relay-proof-') as d:
                        r=audit(Path(d)/'trial',task.src,v,task.top,canonical=True,replay=True)
                else:r={}
                result['records'][key]=dict(r,job_cpu=cpu()-t)
            result['cases'][name]=info
            r=result['records'][key]
            z=r.get('result_impl',r)
            print(name,key[:8],info['score'],[(q['start'],q['length']) for q in info['runs']],
                  z.get('area'),z.get('slack'),r.get('verified',z.get('cec')),r.get('error'),flush=True)
            result.update(cpu=cpu()-tick,wall=time.monotonic()-start)
            write(a.out,result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','record','out'):p.add_argument(k,type=Path)
    p.add_argument('--mode',choices=['graph','probe','audit'],default='graph')
    p.add_argument('--plan',nargs='+')
    p.add_argument('--policy',nargs='+',default=['hybrid','balanced','periodic.4','sparse.4','serial','divide'])
    p.add_argument('--take',nargs='+')
    explore(p.parse_args())
