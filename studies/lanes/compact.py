"""Repeated lane substitution at multiple nonoverlapping word boundaries."""
from assemble import (panels,source,module,Compiler,combine,json,argparse,HERE,
                sha,raw,Path,time,write,cpu,stamp,audit,require,tempfile,code as assembler,
                Solver,law)
from symbols import complete,support
from wordcuts import ROOT


def code():return sha(Path(__file__).read_bytes()+assembler().encode())


def eligible(frame):
    used=0
    for u in complete(frame.d,frame.rows):used|=support(frame.d,u)
    inputs=used.bit_count()
    # Reject the obvious high-pressure cases before running the grammar.
    return inputs<=4 or (inputs<=5 and len(set(frame.rows))<=19)


def collect(comp,candidates,limit,levels=1):
    actors=[]
    usage=[]
    initial=comp.g.prune()
    reward=lambda g:g.score()[0]+max(0,g.score()[1]-initial.score()[1])*levels
    best=initial
    keys=set()
    all_solutions={}
    for i,f in enumerate(candidates):
        if len(usage)>=limit:break
        if not eligible(f):continue
        t=cpu()
        memo=f.d,f.m,f.rows
        if memo not in all_solutions:
            try:expr,stats=Solver(f.d,f.m,limit=6000).synthesize(f.rows)
            except ValueError as e:
                if str(e)=='search limit':continue
                raise
            all_solutions[memo]=expr,stats
        expr,notes=all_solutions[memo]
        for ordering in ('auto','reverse','forward') if f.m>=3 else ('auto',):
            part=f,expr,law(f.m,ordering)
            g=combine(comp.g,[part])
            sig=sha(g.binary())
            if sig in keys:continue
            keys.add(sig)
            usage.append(dict(index=i,info=f.describe(),order=ordering,score=g.score(),
                         terms=notes['area'],states=notes['states'],cpu=cpu()-t))
            t=cpu()
            if reward(g)<reward(initial):actors.append((reward(g),len(usage)-1,part))
            if len(usage)>=limit:break
    wins=[]
    kept=[]
    for score,i,v in sorted(actors,key=lambda t:t[:2]):
        try:g=combine(comp.g,kept+[v])
        except ValueError as exc:
            if str(exc) in ('substitution cycle','overlapping rewrite'):continue
            raise
        if reward(g)<reward(best):
            wins.append(dict(ordinal=i,score=g.score(),hash=sha(g.binary())))
            best=g
            kept.append(v)
    return best,dict(usage=usage,accepted=wins)


def members(a):
    if a.field:
        roster=json.loads((ROOT.parent/'studies/cpu-cases.json').read_bytes())
        for i,r in enumerate(roster):
            if i%a.lanes!=a.lane or (a.only and r['id'] not in a.only):continue
            rtl=(a.inputs/r['file']).read_bytes()
            require(sha(rtl)==r['sha256'],'source')
            yield r['id'],rtl
    else:
        for case in a.only:yield case,source(a.inputs,case)


def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    task=dict(version=code(),limit=a.limit,steps=a.steps,screen=a.screen,field=a.field,
              mode=a.mode,verify=a.verify,library=stamp())
    for key,src in members(a):
        path=a.out/(key+'.json')
        if path.exists():
            prev=json.loads(path.read_bytes())
            require(raw(prev['task'])==raw(task) and prev['src']==sha(src),'resume')
            if prev.get('done'):continue
        info=dict(parent=key,task=task,src=sha(src))
        tick=cpu()
        try:
            top,m=module(src)
            comp=Compiler(m,mode=a.mode)
            g=comp.run()
            frames,meta=panels(comp,steps=a.steps)
            info.update(original=g.score(),stats=meta,frames=[v.describe() for v in frames])
            print(key,g.score(),len(frames),[(f.d,f.m,f.saved) for f in frames[:3]],flush=True)
            if frames and not a.screen:
                new,notes=collect(comp,frames,a.limit)
                info['search']=notes
                info['rewrite']=new.score()
                info['effort']=cpu()-tick
                print('candidate',key,new.score(),len(notes['usage']),len(notes['accepted']),
                      round(info['effort'],3),flush=True)
                if notes['accepted'] and a.verify:
                    write(path,info)
                    text=new.verilog(top,m['ports'],recover=False).encode()
                    with tempfile.TemporaryDirectory(prefix='compress-') as tmp:
                        r=audit(Path(tmp)/'proof',src,text,top,canonical=True,replay=True)
                    info['audit']=r
                    print('implementation',key,r.get('verified'),r.get('original_impl',{}).get('area'),
                          r.get('result_impl',{}).get('area'),r.get('result_impl',{}).get('slack'),
                          r.get('error',''),flush=True)
        except (ValueError,KeyError,RecursionError) as exc:
            info['skip']=type(exc).__name__+' '+str(exc)[:70]
            print('skip',key,info['skip'],flush=True)
        info.update(done=True,cpu=cpu()-tick)
        write(path,info)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--only',nargs='*',default=[])
    for flag in ('screen','field','verify'):p.add_argument('--'+flag,action='store_true')
    for k,v in dict(lanes=1,lane=0,mode=1,steps=420,limit=32).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
