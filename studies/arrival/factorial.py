"""Post hoc mechanism tests for an exposed, two-alphabet CPU result.

Hold the carry program fixed while changing its substrate. Then hold
the substrate fixed while moving the very same number of shortcuts.
All submitted graphs pay for emitted Verilog through the same mapper.
No member of this experiment is used to select weights or a split point.
"""
from price_trial import (Path,sha,raw,cpu,require,library,prepare,processor,complete,verify,
        rtl,sources,write,json,torch,argparse,measure,stamp,sign,code as previous)
from bitprice import single_core,rebuild,normalize,Bypass,base,Mosaic,connector
from itertools import groupby
import random


def code():return sha(Path(__file__).read_bytes()+previous().encode())


def segments(jump):
    current=0
    chain=[]
    for j,x in enumerate(jump,1):
        if x>1:
            require(j-x>=current,'overlap')
            chain.extend([1]*(j-x-current)+[x])
            current=j
    chain.extend([1]*(len(jump)-current))
    require(sum(chain)==len(jump),'gaps')
    return chain


def emit(s):
    out=[]
    for n in s:
        out.extend([1]*(n-1))
        out.append(n)
    return Bypass(tuple(out))


def patterns(w,point):
    plan=point['program']
    rows=[(k,len(list(v))) for k,v in groupby(plan)]
    require(len(rows)==2 and len(plan)==w and set(plan)=={'flat1','flat2'},'not a two-code candidate')
    (lo,left),(hi,right)=rows
    source=rebuild(w,point['tree'])
    require(isinstance(source,Bypass) and not source.shape,'unsupported plan')
    steps=segments(source.jump)
    require(emit(steps)==source,'unexpected schedule')
    sparse=[n for n in steps if n>1]
    unit=[n for n in steps if n==1]
    mixed=tuple(plan)
    # First replay the original program and the immediate interventions.
    substrates={'learn':mixed,'first':(lo,)*w,'last':(hi,)*w,
        'half':(lo,)*(w//2)+(hi,)*(w-w//2),'reverse':(hi,)*left+(lo,)*right}
    regular=[1]*len(steps)
    # Budget match the number of auxiliary vertices, independent of span.
    extras=w-1-len(steps)
    for j in range(extras):regular[(2*j+1)*len(steps)//(2*extras)]+=1
    trees={'learn':source,'wire':base(w-1,'linear'),'bk':base(w-1,'bk'),
           'even':emit(regular),'mirror':emit(steps[::-1])}
    for u in ['learn','first','last','half','reverse']:
        for v in ['learn','wire','bk','even','mirror']:
            yield u+'.'+v,substrates[u],trees[v]
    # Independent random controls and ordered extremes preserve the exact
    # run-length multiset including all one-bit segments.
    for k,v in [('early',sparse+unit),('late',unit+sparse)]:
        yield 'learn.'+k,mixed,emit(v)
    for j in range(6):
        s=steps.copy()
        random.Random(7493+j).shuffle(s)
        yield 'learn.r'+str(j),mixed,emit(s)
    for j in sorted(set([1,w//4,w//3,w*2//3,w*3//4,w-1,max(1,left-1),min(w-1,left+1)])):
        yield 'cut'+str(j)+'.learn',(lo,)*j+(hi,)*(w-j),source


def reproduce(v,w,lib,rec,taps,motion,point):
    trial,_=prepare(v,w,'free',lib,None)
    pool={}
    offers={}
    for name,order,tree in patterns(w,point):
        bank=tuple(trial.cells.values())
        plan=tuple(list(trial.cells).index(s) for s in order)
        block=single_core(v,bank,plan)
        g=complete(rec,taps,block,tree,motion)[0]
        h=sha(g.binary())
        pool[h]=g
        offers[name]=dict(tree=normalize(tree),program=order,graph=h,score=g.score())
    require(offers['learn.learn']['graph']==point['graph'],'could not reproduce proposal')
    return trial,pool,offers


def run(a):
    torch.set_num_threads(1)
    lib=library()
    a.out.mkdir(exist_ok=True,parents=True)
    for k,src in sources(a):
        begin=cpu()
        original=json.loads((a.screens/(k+'.json')).read_bytes())
        cfg=original['cfg']
        require(cfg['engine']==previous() and cfg['source']==sha(src) and
            raw(cfg['instruments'])==raw(stamp()) and original['seal']==sha(raw(
               [original['offers'],original['signatures']])),'changed source')
        point=original['offers']['neural'][0]
        rec,taps,proof=processor(src)
        require(raw(proof)==raw(cfg['certificate']) and
             cfg['boundary']==sha(raw([rec.material(),taps])),'changed boundary')
        s=rec.subject
        w=len(s.primary.word.c.result)
        values=tuple(t.rule for t in s.modes)
        trial,pool,proposals=reproduce(values,w,lib,rec,taps,cfg['motion'],point)
        require(all(original['signatures'][name]==sign(b) for name,b in trial.cells.items()),'donors')
        link=connector(values,trial.cells[point['program'][0]],trial.cells[point['program'][-1]])
        link_counts=[link.count(t) for t in range(4)]
        ident=dict(engine=code(),screen=original['seal'],source=cfg['source'],
                link=link_counts,tags=sha(raw(proposals)),setup=cfg['instruments'])
        print(k,ident['tags'],len(proposals),len(pool),link_counts,flush=True)
        path=a.out/(k+'.json')
        v=dict(ident=ident,proposals=proposals,metrics={},proofs={},cpu=0.)
        if path.exists():
            v=json.loads(path.read_bytes())
            require(raw(v['ident'])==raw(ident) and raw(v['proposals'])==raw(proposals),'changes')
        work=list(pool)
        for h in work:
            g=pool[h]
            text=rtl(s,g)
            if h not in v['metrics']:
                v['proofs'][h]=dict(proof=verify(s,g),rtl=sha(text))
                v['metrics'][h]=measure(text,s.top)
                v['cpu']+=cpu()-begin
                write(path,v)
                begin=cpu()
            y=v['metrics'][h]
            if h==point['graph']:
                before=original['metrics'][h]
                require(all(y[q]==before[q] for q in ('area','slack','sha')),'mapping changed')
            print(h[:9],g.score(),y.get('area'),y.get('slack'),*[name for name,o in proposals.items()
                  if o['graph']==h],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','screens','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    run(p.parse_args())
