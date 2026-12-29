"""Regenerate an exact mixed proposal before two independent layout trials."""
from price_trial import (Path,torch,sha,raw,library,cpu,load,Generator,require,
      prepare,sign,argparse,processor,complete,verify,rtl,sources,json,stamp,code as policy)
from longcheck import allowance,measure,MAPS,SimpleNamespace,code as audit
import re


def code():return sha(Path(__file__).read_bytes()+(audit()+policy()).encode())


def candidate(src,screen,tag,weights,model):
    m=screen['cfg']
    require(sha(src)==m['source'] and m['engine']==policy() and raw(stamp())==raw(m['instruments']) and
       m['program']==screen['seal']==sha(raw([screen['offers'],screen['signatures']])),
       'different proposals')
    rec,taps,proof=processor(src)
    s=rec.subject
    require(m['boundary']==sha(raw([rec.material(),taps])) and raw(proof)==raw(m['certificate']),
            'different interpretation')
    net=Generator(weights) if weights else None
    require(raw(net.meta if net else None)==raw(m['readout']) and m['model']==sha(model.read_bytes()) and
         m['cold']==sha(model.with_name('initial.safetensors').read_bytes()),'changed models')
    values=tuple(z.rule for z in s.modes)
    w=len(s.primary.word.c.result)
    trial,_=prepare(values,w,'free',library(),net)
    require({k:sign(b) for k,b in trial.cells.items()}==screen['signatures'],'donor identities')
    def render(b,tree):return complete(rec,taps,b,tree,m['motion'])[0]
    actor,j=tag.split('.')
    submitted=screen['offers'][actor]
    if actor in ('neural','pure','forced'):
        agent=load(model)[0]
        picked,work=trial.predict(agent,agent,render=render,limit=3,
                                 uniform=actor=='pure',force=actor=='forced')
        require(raw([t for g,t in picked])==raw(submitted) and
             screen['prices'][actor]['seal']==work['seal'],'model did not submit this circuit')
    item=submitted[int(j)-1]
    g=trial.restore(item,render)
    h=sha(g.binary())
    witness=verify(s,g)
    text=rtl(s,g)
    result=screen['checks'][h]
    require(result['ok'] and raw(witness)==raw(result['symbolic']) and
        sha(text)==result['text'] and h==item['graph'],'different proof')
    cost=screen['metrics'][h]
    require(cost['slack']>=0 and cost['met'],'screen timing')
    return s.top,text,dict(engine=code(),configuration=m,tag=tag,program=item,
          score=g.score(),graph=h,candidate=sha(text),mapped=cost['sha'],bdd=witness)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(re.fullmatch('[a-z_]+[.][123]',a.tag),'action')
    tested=[]
    for name,src in sources(a):
        screen=json.loads((a.screens/(name+'.json')).read_bytes())
        top,text,note=candidate(src,screen,a.tag,a.readout,a.model)
        note['eqy_timeout']=a.seconds
        print(name,top,a.tag,note['graph'],note['score'],flush=True)
        with allowance(a.seconds):measure(a,SimpleNamespace(top=top),src,text,note,name)
        tested.append(name)
    require(sorted(tested)==sorted(a.only),'processor missing')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','platform','screens','out','model'):p.add_argument(k,type=Path)
    p.add_argument('--readout',type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--tag',required=True)
    p.add_argument('--reference',choices=MAPS,default='abc')
    p.add_argument('--side',type=int,default=68)
    p.add_argument('--seconds',type=int,default=3600)
    run(p.parse_args())
