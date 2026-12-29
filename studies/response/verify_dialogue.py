"""Replay a measured response sequence before repeating proof and layout.

Each reported preceding measurement is regenerated. The final candidate
must pass a separate direct source proof and mapped checks on each run.
These development trials have no bearing on unseen-family selection.
"""
from dialogue import (Path,torch,sys,ROOT,sources,processor,Site,new,restore,solver,Brain,
   offer,library,json,raw,sha,tag,measure,copy,argparse,require,code as dialogue)
from whole_word import settings
from longcheck import allowance,measure as evaluate,MAPS,SimpleNamespace,code as audit
sys.path.insert(0,str(ROOT/'independent'))
import aiger_adapter as bridge
from unittest.mock import patch


def code():return sha(Path(__file__).read_bytes()+(audit()+bridge.signature()+dialogue()).encode())


def rebuild(a,src,name):
    book=json.loads((a.screen/(name+'.json')).read_bytes())
    brain=Brain.build(a)
    require(book['code']==dialogue() and book['input']==sha(src)
        and book['weights']==brain.stamp and book['name']==name
        and book['kernel']==sha(a.process.read_bytes()) and book['architecture']==a.method,
        'changed observations')
    r,taps,_=processor(src)
    site=Site.recovered(r,taps)
    top=r.subject.top
    with solver(a) as (hello,query):
        d=new(site,brain,restore(a.process),query,a,library())
    past=[]
    log=[]
    for slot in range(a.slot):
        j,text,report=offer(d,past,a.method)
        orig=book['results'][slot]
        require(text and orig['sha']==sha(text) and report['candidate']==orig['proposal']['candidate']
                and tag(report['choices'])==tag(orig['proposal']['choices']),'different submission')
        q=measure(text,top)
        summary={k:q[k] for k in ('area','slack','met','sha')}
        require(all(orig['measurement'][k]==v for k,v in summary.items()),'mapping changed')
        past.append((j,(q['area'],2.-q['slack'])))
        log.append(dict(submission=sha(text),graph=report['candidate'],choices=report['choices'],
            measurement=summary))
        print('recomputed',a.method,slot+1,j,summary,flush=True)
    require(q['slack']>=0 and q['met'],'missed timing')
    return top,text,dict(engine=code(),dialogue=dialogue(),source=sha(src),generator=hello['cfg'],
        weights=brain.stamp,model=book['kernel'],tag=a.tag,graph=report['candidate'],
        score=report['graph'],candidate=sha(text),mapped=q['sha'],history=log,eqy_timeout=a.seconds)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    inputs=copy(a)
    inputs.inputs=a.dataset
    a.tag=a.method+'.'+str(a.slot)
    completed=[]
    for name,src in sources(inputs):
        top,text,note=rebuild(a,src,name)
        original=bridge.recover
        receipt=a.out/name/a.tag/a.reference/'readback.json'
        def recover(d,t):
            r=original(d,t)
            require(r['readback_sat'] and r['defined'] and r['top']==top and
                    r['spec']==sha(bridge.audit.unrestricted(src)) and
                    (d/'spec.v').read_bytes()==bridge.audit.unrestricted(src) and
                    (d.parent/'audit'/'original.v').read_bytes()==src,'invalid readback')
            if receipt.exists():require(json.loads(receipt.read_bytes())==r,'changed proof')
            else:receipt.write_bytes(raw(r)+b'\n')
            print('readback',r,flush=True)
            return r
        with allowance(a.seconds),patch.object(bridge,'recover',recover),bridge.using():
            evaluate(a,SimpleNamespace(top=top),src,text,note,name)
        completed.append(name)
    require(sorted(completed)==sorted(a.only),'missing inputs')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    settings(p)
    for k in ('dataset','platform','screen','out'):p.add_argument(k,type=Path)
    p.add_argument('--process',type=Path,required=True)
    p.add_argument('--method',choices=('adaptive','open','rerank'),default='adaptive')
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--slot',type=int,choices=(1,2,3),required=True)
    p.add_argument('--side',type=int,required=True)
    p.add_argument('--reference',choices=MAPS,default='abc')
    p.add_argument('--seconds',type=int,default=3600)
    run(p.parse_args())
