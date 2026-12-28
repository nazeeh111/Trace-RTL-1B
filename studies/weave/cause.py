"""Interventions on a fixed program for a previously seen processor.

Try every ordered subset of the emitted actions including the empty
program. Keep illegal orders, duplicates, misses and incompatible
timings in the ledger. These diagnostics cannot select a replacement
for a failed primary program.
"""
from processor import (recover,compiled,verify,outcome,code as lower,
           sources,library,Task,Relation,Path,json,require,sha,raw,direct,
           GATES,cpu,time,write,argparse,resource)
from itertools import permutations


def code():return sha(Path(__file__).read_bytes()+lower().encode())


def run(a):
    t=cpu()
    w=time.monotonic()
    lib=library()
    seen=set()
    for name,src in sources(a):
        seen.add(name)
        q=json.loads((a.screens/(name+'.json')).read_bytes())
        cfg=q['cfg']
        require(cfg['source']==sha(src) and cfg.get('processor',cfg['code'])==lower(),'identity')
        original=q['actions'][a.tag]
        seq=tuple(original['path'])
        require(1<=len(seq)<=4,'program')
        s=recover(src,cfg['main'],cfg['other'])
        task=Task(Relation(s.side or tuple(t.rule for t in s.modes),original['style']),lib)
        width=len(s.primary.word.c.result)
        acts=tuple(dict.fromkeys(k for size in range(len(seq)+1) for k in permutations(seq,size)))
        y,_=task.run(acts)
        settings=dict(engine=code(),processor=lower(),inputs=cfg,tag=a.tag,
            commands=[GATES[v].identifier() for v in seq],path=seq,original=original['graph'])
        print(name,settings['commands'],len(acts),flush=True)
        rec=dict(cfg=settings,actions={},metrics={},invalid=[])
        cache={}
        proved={}
        path=a.out/(name+'.json')
        a.out.mkdir(parents=True,exist_ok=True)
        if path.exists():
            old=json.loads(path.read_bytes())
            require(raw(old['cfg'])==raw(settings),'stale')
            rec['metrics']=old['metrics']
        for x,r in zip(acts,y,strict=True):
            if r[0]<0:
                rec['invalid'].append(x)
                print('illegal',x,flush=True)
                continue
            _,b,c,est=next(direct(task,[x],width))
            note=dict(original,path=x,estimate=est,price=c,seal=sha(raw([b.cols,b.witness])))
            g,tag=next((g,tag) for k,g,tag in compiled(s,b,note,lib,[original['tree']],
                     original['method'],False) if tuple(tag['residual'])==tuple(original['residual']))
            h=tag['graph']
            if h not in cache:
                proved[h]=verify(s,g)
                cache[h]=g
            if x==seq:require(h==original['graph'],'original changed')
            label='.'.join(map(str,x)) or 'root'
            rec['actions'][label]=dict(path=x,score=g.score(),estimate=est,price=c,graph=h,proof=proved[h])
            print(label,h[:9],g.score(),c,flush=True)
        rec['seal']=sha(raw(rec['actions']))
        write(path,rec)
        todo=[k for k in cache if k not in rec['metrics']]
        for j in range(0,len(todo),4):
            ms=outcome({k:cache[k] for k in todo[j:j+4]})
            rec['metrics'].update(ms)
            write(path,rec)
            for k,v in ms.items():print(k[:9],v,flush=True)
        require(rec['metrics'][original['graph']]==q['metrics'][original['graph']],'measurement changed')
        for c,x in rec['actions'].items():
            v=rec['metrics'][x['graph']]
            print(c,v.get('area'),v.get('slack'),flush=True)
        rec.update(cpu=cpu()-t,wall=time.monotonic()-w,peak_kib=resource.getrusage(0).ru_maxrss)
        write(path,rec)
    require(seen==set(a.only),'no source')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','screens','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--tag',required=True)
    run(p.parse_args())

