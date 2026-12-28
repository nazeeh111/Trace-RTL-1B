"""Separate recovery of a failed AIGER serialization with a readback proof.

Keep the standard failure. Recover only a defined, combinational source.
The upstream design is unchanged, as are EQY and both mapping recipes.
"""
from replay_words import (Path,argparse,json,require,sha,raw,sources,candidate,
         SimpleNamespace,MAPS,allowance,measure,code as evaluator)
import aiger_adapter as bridge
from unittest.mock import patch
import re


def code():return sha(Path(__file__).read_bytes()+(bridge.signature()+evaluator()).encode())


def run(a):
    require(re.fullmatch('[a-zA-Z0-9]+(?:[.][a-zA-Z0-9]+)+',a.tag),'action')
    done=[]
    for name,src in sources(a):
        tag=Path(name)/a.tag/a.reference
        for j in (0,1):
            q=json.loads((a.failed/tag/f'{j}.json').read_bytes())
            require(q['done'] and q['meta']['source']==sha(src) and not q['proof']['verified'] and
                q['proof']['error']=='ValueError specaig failed','standard result required')
        screen=json.loads((a.screens/(name+'.json')).read_bytes())
        top,text,note=candidate(src,screen,a.tag,False)
        require(note['candidate']==q['meta']['program']['candidate'],'different RTL')
        note.update(eqy_timeout=a.seconds,alternative=code())
        print(name,top,a.tag,note['graph'],note['score'],flush=True)
        original=bridge.recover
        receipt=a.out/tag/'readback.json'
        def recovery(d,t):
            r=original(d,t)
            require(r['readback_sat'] and r['defined'] and r['top']==top and
                    r['spec']==sha(bridge.audit.unrestricted(src))==q['proof']['spec'] and
                    (d/'spec.v').read_bytes()==bridge.audit.unrestricted(src) and
                    (d.parent/'audit'/'original.v').read_bytes()==src,'invalid readback')
            if receipt.exists():require(json.loads(receipt.read_bytes())==r,'new proof')
            else:receipt.write_bytes(raw(r)+b'\n')
            print('readback',r,flush=True)
            return r
        with allowance(a.seconds),patch.object(bridge,'recover',recovery),bridge.using():
            measure(a,SimpleNamespace(top=top),src,text,note,name)
        done.append(name)
    require(sorted(done)==sorted(a.only),'processor missing')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','platform','screens','out','failed'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--tag',required=True)
    p.add_argument('--reference',choices=MAPS,default='abc')
    p.add_argument('--side',type=int,default=68)
    p.add_argument('--seconds',type=int,default=3600)
    run(p.parse_args())
