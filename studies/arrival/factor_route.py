"""Subject a post hoc alternative to the same repeated source/layout audit."""
from factorial import (Path,sha,raw,require,library,processor,verify,rtl,sources,
     json,torch,argparse,stamp,sign,previous,reproduce,code as controls)
from longcheck import allowance,measure,MAPS,SimpleNamespace,code as audit
import re


def code():return sha(Path(__file__).read_bytes()+(audit()+controls()).encode())


def recover(src,screen,record,tag):
    m=screen['cfg']
    require(sha(src)==m['source'] and m['engine']==previous() and raw(stamp())==raw(m['instruments'])
            and m['program']==screen['seal']==sha(raw([screen['offers'],screen['signatures']])),
            'wrong search')
    rec,taps,proof=processor(src)
    s=rec.subject
    require(m['boundary']==sha(raw([rec.material(),taps])) and raw(proof)==raw(m['certificate']),
            'different interpretation')
    values=tuple(z.rule for z in s.modes)
    w=len(s.primary.word.c.result)
    trial,pool,tags=reproduce(values,w,library(),rec,taps,m['motion'],screen['offers']['neural'][0])
    cfg=record['ident']
    require(cfg['source']==m['source'] and cfg['screen']==screen['seal'] and
       cfg['engine']==controls() and cfg['tags']==sha(raw(tags)) and
       raw(tags)==raw(record['proposals']) and cfg['setup']==m['instruments'],'intervention changed')
    require(all(screen['signatures'][k]==sign(b) for k,b in trial.cells.items()),'donor')
    item=tags[tag]
    h=item['graph']
    g=pool[h]
    text=rtl(s,g)
    proof=verify(s,g)
    result=record['metrics'][h]
    require(result['met'] and result['slack']>=0 and
          raw(record['proofs'][h]['proof'])==raw(proof) and
          record['proofs'][h]['rtl']==sha(text),'different result')
    return s.top,text,dict(engine=code(),configuration=cfg,tag=tag,program=item,score=g.score(),
            graph=h,candidate=sha(text),mapped=result['sha'],bdd=proof)


def run(a):
    torch.set_num_threads(1)
    require(re.fullmatch('[a-z0-9]+[.][a-z0-9]+',a.tag),'action')
    tested=[]
    for name,src in sources(a):
        data=[json.loads((d/(name+'.json')).read_bytes()) for d in (a.screens,a.interventions)]
        top,text,note=recover(src,*data,a.tag)
        note['eqy_timeout']=a.seconds
        print(name,top,a.tag,note['graph'],note['score'],flush=True)
        with allowance(a.seconds):measure(a,SimpleNamespace(top=top),src,text,note,name)
        tested.append(name)
    require(sorted(tested)==sorted(a.only),'missing source')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','platform','screens','interventions','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--tag',required=True)
    p.add_argument('--reference',choices=MAPS,default='abc')
    p.add_argument('--side',type=int,default=68)
    p.add_argument('--seconds',type=int,default=3600)
    run(p.parse_args())
