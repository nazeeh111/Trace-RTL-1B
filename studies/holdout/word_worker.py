"""Isolated generator for a proved recurrent word, with an explicit abstention.

Input is a frontend's module graph. No path or executable comes from
the module. The parent retains all formal and implementation decisions.
"""
from plans import WORDS,RESPONSE,CEILING,STUDY,HERE,SPARSE,WEIGHTS,confirm,raw,digest,check
import sys,json,base64,time,resource
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0,str(STUDY/'closure'))
from commission import (seeds,worker,synthesize,Generator,cpu,Extended,torch,all_codes,
            complete,verify,library,rtl,sha)
from adapt_word import discover
from joint_flags import recover


def target(top,mod):
    try:r,proof=next(discover(top,mod))
    except (ValueError,ArithmeticError,StopIteration):return
    flags=None
    try:r,flags=recover(r)
    except (ValueError,ArithmeticError):pass
    return r,flags,proof


def nominator(style,needs):
    if style in WEIGHTS:return Generator(Path(needs['model']['path']))
    return style


def solve_word(desc,needs,locations,n,values,width,lib,tree):
    style,writer,pick,local=desc['variant']
    a=SimpleNamespace(**desc['budget'],tree=tree,writer=writer)
    # Every actor is offered a fixed motion/tree schedule. Measurements
    # of previous submissions are not used to choose a new arithmetic cell.
    if pick in ('schedule','size'):
        options=dict(all_codes(values,width,'free',lib))
        if pick=='schedule':
            name=('flat2','static','flat1')[n]
        else:
            # Static and four competing decompositions, evaluated before mapping.
            ordered=sorted(options,key=lambda k:(options[k].graph(width,tree).score(),k))
            name=ordered[n]
        return options[name],dict(program=name,screened=len(options))
    brain=nominator(style,needs)
    if pick=='seed':
        ctx=Extended.make(values,width,lib)
        proposals,stats=ctx.act(brain,a.budget,a.seed)
        choice=('best','valid','ticks')[n]
        if choice not in proposals:return None,dict(program='no legal readout')
        b,e=proposals[choice]
        return b,dict(program=digest(raw([e['encoding'],e['index'],e['command']])),
                query_count=stats['requests'],readout=e['index'],command=e['command'],encoding=e['encoding'])
    a.file=Path(needs['base']['path']) if 'base' in needs else None
    if a.file:a.file=a.file.parent
    a.shards=locations.get('prior') if writer=='parent' else locations.get('parts')
    commands,q,batch,setup=seeds(values,width,lib,brain,a)
    if not batch:return None,dict(program='no projections')
    with worker(a) as (session,solve):
        if writer in SPARSE:
            policy=session['cfg']['policy']
            check(policy['base']==needs['base']['sha'] and policy['mode']==writer and
                 policy['precision']=='int8','different neural policy')
            if writer!='off':
                check(policy['index']==needs['index']['sha'],'different routing')
        actions,prices,answer=synthesize(width,commands,q,batch,solve,a)
    tag=pick+('','_small','_first')[n]
    summary=dict(queries=len(batch),contexts=len(q),solver=writer,kind=tag,
       inputs=digest(raw(batch)),outputs=digest(raw(answer['out'])),
       processed=prices[pick],inference=answer.get('inference',{}),
       expanded=sum(t['expanded'] for t in answer['out'].values()),
       used_experts=len(answer.get('experts',{})),decoder_cpu=answer['cpu'])
    if tag not in actions:return None,dict(summary,program='no solution')
    b,item=actions[tag]
    y=answer['out'][item['request']]['candidates'][item['rank']]
    # The record exposes the generation steps and hashes. No module,
    # private truth table, signal name or operand contents are published.
    summary.update(program=digest(raw(y)),address=item['rank'],order=item['origin'],
            gates=len(y['gates']),deferred=item['omitted'],readout=item['decoder'],
            encoding=item['law'],completion=item['cost'],shared=item['reuse'],free=item['free'],
            solution=item['seal'])
    return b,summary


def propose(data):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=cpu()
    cfg,needs=confirm(data)
    n=data['index']
    check(0<=n<3,'proposal order')
    mode=cfg['arm']
    out=target(data['top'],data['module'])
    if out is None:return None,dict(method=mode,error='no complete word',local=True)
    rec,flags,proof=out
    s=rec.subject
    w=len(s.primary.word.c.result)
    check(1<w<=64 and len(s.modes)<=512,'word size')
    values=tuple(x.rule for x in s.modes)
    tree=('bk','bk','sk')[n]
    motion='reverse'
    if not flags and any(t.move for t in s.primary.rows):
        k=w.bit_length()-1
        if (1<<k)==w and k>=2:
            j=(k+1)//2
            motion=('high'+str(j),'reverse','low'+str(j))[n]
    b,note=solve_word(cfg,needs,data['locations'],n,values,w,library(),tree)
    report=dict(method=mode,program=note.pop('program'),choices=note,
              seed_graphs=[s.g.score()],stats=dict(width=w,functions=len(set(values)),
              modes=len(values),taps=int(bool(flags)),tree=tree,motion=motion,
              normalizations=proof.get('rewrites',0)))
    if b is None:return None,dict(report,error='no complete word program')
    g,shared=complete(rec,flags,b,tree,motion)
    record=verify(s,g)
    text=rtl(s,g)
    report.update(graph=g.score(),candidate=sha(g.binary()))
    report['stats'].update(proof=record,shared_outputs=len(shared),cpu=cpu()-start,
        peak=resource.getrusage(0).ru_maxrss,weight=weight_id(cfg))
    confirm(data)
    return text,report


def weight_id(cfg):return digest(raw(cfg['weights']))



def package(text,trace):
    return dict(trace=trace,rtl=base64.b64encode(text).decode() if text else None)


def construct(message):
    sys.path.insert(0,str(STUDY/'whole'))
    from submission import propose as generate,options,Brain
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg,needs=confirm(message)
    arm=cfg['arm']
    style,writer,ranker,control=WORDS[arm]
    index=message['index']
    active=arm in RESPONSE
    check(0<=index<3 and index==(len(message['history']) if active else 0),'batch index')
    args=options()
    for k,v in {**cfg['budget'],**CEILING}.items():setattr(args,k,v)
    args.prior='common'
    args.writer=writer
    args.patterns=ranker=='structural'
    args.mix=ranker not in ('uniform','structural','prior')
    args.source='neural' if ranker in ('uniform','placed') else ranker
    if ranker=='placed':args.head='placed'
    for k in ('readout','switch','model','hazard'):
        if k in needs:setattr(args,k,Path(needs[k]['path']))
    if writer in SPARSE:
        args.file=Path(needs['base']['path']).parent
        args.shards=message['locations'].get('prior' if writer=='parent' else 'parts')
    def authorize(hello):
        if writer in SPARSE:
            m=hello['cfg']['policy']
            check(m['base']==needs['base']['sha'] and m['mode']==writer and
                  m['precision']=='int8','different generator')
            if writer!='off':check(m['index']==needs['index']['sha'],'different experts')
    result=target(message['top'],message['module'])
    if result is None:
        sys.path.insert(0,str(STUDY/'decoders'))
        from joint_program import supports,emit
        if not supports(message['module']):
            return [package(None,dict(method=arm,error='no complete word',local=True)) for _ in range(3)]
        args.latent=arm!='visible'
        batches=emit(message['top'],message['module'],args,authorize)
        for _,trace in batches:trace['stats'].update(path='decoder',latent_enabled=args.latent)
    else:
        rec,taps,proof=result
        s=rec.subject
        check(1<len(s.primary.word.c.result)<=64 and len(s.modes)<=512,'word size')
        brain=Brain.build(args)
        for k,v in brain.stamp.items():check(v==needs[k]['sha'],'different predictor')
        if active:
            sys.path.insert(0,str(STUDY/'response'))
            from dialogue import new,readback,offer,restore,Site,solver
            path=Path(needs['process']['path'])
            method=RESPONSE[arm]
            site=Site.recovered(rec,taps)
            with solver(args) as (hello,solve):
                authorize(hello)
                d=new(site,brain,restore(path),solve,args,library())
            past=readback(message['history'],d,method)
            _,text,trace=offer(d,past,method)
            trace.update(method=arm)
            trace['stats'].update(weight=weight_id(cfg),path='response',stage=index,
                                  history=digest(raw(message['history'])))
            confirm(message)
            return [package(text,trace)]
        batches=generate(rec,taps,proof,args,library(),brain,authorize)
    out=[]
    for text,trace in batches:
        trace.update(method=arm)
        trace['stats'].update(weight=weight_id(cfg))
        out.append(package(text,trace))
    while len(out)<3:out.append(package(None,dict(method=arm,error='no other complete circuit')))
    check(len(out)==3,'excess proposals')
    confirm(message)
    return out

if __name__=='__main__':
    message=json.load(sys.stdin)
    from contextlib import redirect_stdout
    with redirect_stdout(sys.stderr):
        if message['config']['arm'] in WORDS:
            response=dict(result=construct(message))
        else:response=package(*propose(message))
    print(raw(response).decode())
