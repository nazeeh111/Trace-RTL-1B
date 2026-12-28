"""Fast AIG screen of prefix topologies on an exposed parent, no acceptance."""
from word_experiment import (Task,time,cpu,argparse,Path,sha,raw,json,write,Universe,require,
                              rewrite,tempfile,audit,Probe)
from forest import (base,catalogue,runs,Scheme,uniform,materialize,restore,code as forest)
from interventions import outcome
import random


def code():return sha(Path(__file__).read_bytes()+forest().encode())


def generate(task,tag,mode,seed,limit):
    seq=task.plans[tag]
    seg=runs(task.c,seq)
    if not seg:return
    ref=max(seg,key=lambda i:len(seg[i]))
    main=list(catalogue(len(seg[ref])).items())
    rng=random.Random(seed)
    rest=main[4:]
    rng.shuffle(rest)
    names=main[:4]+rest
    for label,g in names[:limit]:
        q={i:uniform(g if i==ref else base(len(s),'bk'),mode) for i,s in seg.items()}
        yield tag+'_'+label+'_'+mode,q


def material(task,seq,schemes):
    g,stats=materialize(task.c,seq,schemes)
    u=Universe(task.c.order,cap=250000)
    require(u.load(task.cut.ref)==u.load(g),'local BDD')
    whole=rewrite(task.comp.g,[(task.cut,g)])
    return whole,dict(stats,bdd=len(u.nodes),score=whole.score(),full=sha(whole.binary()))


def replay(task,old,match):
    prior=json.loads(old.read_bytes())
    require(task.meta['source']==prior['meta']['source'] and code()==prior['engine'],'replay changed')
    for id in match:
        record=prior['cases'][id]
        plan=record['plan']
        q={int(i):restore(v) for i,v in record['schemes'].items()}
        g,info=material(task,task.plans[plan],q)
        require(info['full']==record['full'],'graph changed')
        yield id,g.verilog(task.top,task.mod['ports'],recover=False).encode()


def screen(a):
    t=cpu()
    task=Task(a.inputs,a.record)
    info=dict(meta=task.meta,engine=code(),cases={},measurements={},seed=a.seed,total_cpu=0.)
    if a.out.exists():
        previous=json.loads(a.out.read_bytes())
        for k in ('meta','engine','seed'):require(raw(info[k])==raw(previous[k]),'resume mismatch')
        info=previous
    if a.replay:
        for id,v in replay(task,a.replay,a.take):
            if id in info['cases']:continue
            with tempfile.TemporaryDirectory(prefix='prefix-replay-') as tmp:
                r=audit(Path(tmp)/'proof',task.src,v,task.top,canonical=True,replay=True)
            info['cases'][id]=r
            print(id,r.get('verified'),r.get('result_impl',{}).get('area'),r.get('result_impl',{}).get('slack'),
                r.get('error'),flush=True)
            write(a.out,info)
        return
    pool={}
    decisions={}
    def finish():
        nonlocal t
        if not decisions:return
        info['measurements'].update(outcome(pool,info['measurements']))
        for id,r in decisions.items():
            q=info['measurements'][r['full']]
            print(id,r['score'],q.get('area'),q.get('slack'),q.get('error'),round(cpu()-t,2),flush=True)
        info['total_cpu']+=cpu()-t
        info['cases'].update(decisions)
        write(a.out,info)
        pool.clear()
        decisions.clear()
        t=cpu()
    for tag in a.plan:
        for mode in a.style:
            for id,scheme in generate(task,tag,mode,a.seed,a.limit):
                if id in info['cases']:continue
                g,q=material(task,task.plans[tag],scheme)
                pool[q['full']]=g
                decisions[id]=dict(q,plan=tag)
                if len(pool)>=8:finish()
    finish()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','record','out'):p.add_argument(k,type=Path)
    p.add_argument('--replay',type=Path)
    p.add_argument('--take',nargs='+',default=[])
    p.add_argument('--plan',nargs='+',default=['learned'])
    p.add_argument('--style',nargs='+',default=['mux','or','or!'])
    p.add_argument('--limit',type=int,default=16)
    p.add_argument('--seed',type=int,default=71)
    screen(p.parse_args())
