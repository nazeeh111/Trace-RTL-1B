"""Recreate a word implementation, then recheck and route it from source.

These are exploratory exposed datapaths. A failed reference remains
ineligible even if the candidate independently passes all its checks.
"""
import joint_flags as flags
import adapt_word as words
from joint_flags import (Path,argparse,json,module,sha,raw,require,verify,rtl,sources,
                  discover,library,programs)
from longcheck import allowance,measure,MAPS,SimpleNamespace,code as audit
import re


def code():return sha(Path(__file__).read_bytes()+(audit()+flags.code()).encode())


def candidate(src,d,tag,side_outputs):
    cfg=d['cfg']
    expected=flags.code() if side_outputs else words.code()
    require(sha(src)==cfg['source'] and sha(raw(d['actions']))==d['seal']
            and expected==cfg['engine'],'screen provenance')
    top,mod=module(src)
    rec,checks=next(discover(top,mod))
    require(cfg['contract']==checks,'different boundary')
    if side_outputs:
        rec,tap=flags.recover(rec)
        require(cfg['plan']==sha(raw(tap)),'different observation')
        arm,tree=tag.split('.')
        style='free'
    else:
        require(cfg['plan']==sha(raw(rec.material())),'different decomposition')
        style,arm,tree,motion=tag.split('.')
    [(block,plan)]=programs(rec,library(),[arm],[style])
    if side_outputs:g,shared=flags.emit(rec,tap,block,tree)
    else:g,shared=words.emit(rec,block,tree,motion)
    proof=verify(rec.subject,g)
    text=rtl(rec.subject,g)
    action=d['actions'][tag]
    require(action['graph']==sha(g.binary()) and action['text']==sha(text)
            and raw(action['proof'])==raw(proof),'candidate mismatch')
    return top,text,dict(engine=code(),configuration=cfg,tag=tag,shared=shared,
                 score=g.score(),graph=action['graph'],candidate=sha(text),bdd=proof)


def run(a):
    require(re.fullmatch('[a-zA-Z0-9]+(?:[.][a-zA-Z0-9]+)+',a.tag),'action')
    tested=[]
    for name,src in sources(a):
        screen=json.loads((a.screens/(name+'.json')).read_bytes())
        top,text,note=candidate(src,screen,a.tag,a.flags)
        note['eqy_timeout']=a.seconds
        print(name,top,a.tag,note['graph'],note['score'],flush=True)
        with allowance(a.seconds):measure(a,SimpleNamespace(top=top),src,text,note,name)
        tested.append(name)
    require(sorted(tested)==sorted(a.only),'processor missing')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','platform','screens','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--tag',required=True)
    p.add_argument('--flags',action='store_true')
    p.add_argument('--reference',choices=MAPS,default='abc')
    p.add_argument('--side',type=int,default=68)
    p.add_argument('--seconds',type=int,default=3600)
    run(p.parse_args())
