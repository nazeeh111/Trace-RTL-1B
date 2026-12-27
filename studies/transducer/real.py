"""Development-only CPU experiment. No architecture or training labels are
inferred from the case names. No candidate is returned as a deployment.
"""
from spans import rewrite,regions,sha,Path,require,raw,code as window
from scan import read
from evaluate_states import torch,restore,cpu,time,json,argparse,candidates,Counter
from interventions import ROOT
from audit import audit,write
import tempfile


def protocol(a):
    models={}
    weights={}
    for name in a.model:
        label,path=name.split('=',1)
        require(label.isidentifier() and label not in weights,'bad network label')
        net,meta=restore(Path(path))
        models[label]=net
        weights[label]=sha(Path(path).read_bytes())
    strategies=candidates(a,models)
    params=dict(weights=weights,source=sha(Path(__file__).read_bytes()+window().encode()),
               roles=list(strategies),width=a.width,seed=a.seed,conservative=a.conservative,
               cap=a.cap,attempts=a.attempts,measure=a.measure,full=a.full)
    return strategies,params


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    methods,cfg=protocol(a)
    book=json.loads((ROOT.parent/'cover/kit/expected.json').read_bytes())
    a.out.mkdir(parents=True,exist_ok=True)
    for key in a.only or sorted(book):
        orig=a.inputs/(key+'.v')
        check=book[key]['v_sha256']
        source=orig.read_bytes()
        require(sha(source)==check,'development source identity')
        rates={}
        try:top,ports,g=read(orig)
        except (ValueError,KeyError) as err:
            print('unsupported',key,str(err)[:50]);continue
        print('parent',key,g.n,len(g.out),g.score())
        for direction in a.direction:
            start=time.monotonic();tick=cpu()
            dest=a.out/(key+'-'+direction+'.json')
            if dest.exists():
                rec=json.loads(dest.read_bytes())
                require(rec['cfg']==cfg and rec['source']==check,'experiment changed')
                rates.update(rec['scores'])
                if rec.get('done'):continue
            parts,stats=regions(g,ports,width=a.width,cap=a.cap,attempts=a.attempts,direction=direction)
            stats.update(bdd_cpu=cpu()-tick)
            print(direction,stats,[(len(r.inputs),len(r.ports),r.chain.width,
                    sum(m>2 for m in r.chain.sizes)) for r in parts],flush=True)
            pool={}
            records={}
            if parts:
                pool[sha(g.binary())]=g
                for name,(mode,net,width) in methods.items():
                    new,rec=rewrite(g,parts,mode,net,limit=width,seed=a.seed,conservative=a.conservative)
                    pool[rec['hash']]=new
                    records[name]=rec
                    print(name,new.score(),round(rec['cpu'],3),flush=True)
            cohort=dict(cfg=cfg,source=check,stats=stats,decisions=records,origin=sha(g.binary()),
                    generate=cpu()-tick,scores={},parent=key,direction=direction)
            write(dest,cohort)
            if a.measure:
                for h,obj in pool.items():
                    if h not in rates:
                        with tempfile.TemporaryDirectory(prefix='states-dev-') as tmp:
                            rtl=obj.verilog(top,ports,recover=False).encode()
                            r=audit(Path(tmp)/'evidence',source,rtl,top,canonical=True,replay=a.full)
                        rates[h]=r
                    q=rates[h]
                    print(h[:8],[k for k,v in records.items() if v['hash']==h],
                          q.get('original_impl',{}).get('area'),q.get('result_impl',{}).get('area'),
                          q.get('result_impl',{}).get('slack'),q.get('verified'),q.get('error'),flush=True)
                    cohort['scores'][h]=q
                    write(dest,cohort)
            cohort.update(cpu=cpu()-tick,wall=time.monotonic()-start,done=True)
            write(dest,cohort)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--model',nargs='*',default=[])
    p.add_argument('--only',nargs='*',default=[])
    p.add_argument('--direction',choices=['forward','reverse'],nargs='+',default=['forward','reverse'])
    p.add_argument('--widths',type=int,nargs='*',default=[])
    for s in ('measure','classic','full','conservative'):p.add_argument('--'+s,action='store_true')
    for k,v in dict(seed=439,width=8,cap=12,attempts=32).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

