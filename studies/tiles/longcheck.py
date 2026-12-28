"""Repeat the same direct source proof with a longer wall allowance.

The registered measurements and original 240-second failures are left
intact. Only the child wait timeout of the direct EQY command changes.
Run in a dedicated single-threaded interpreter, in a fresh output root.
"""
from confirm import (Path,argparse,json,generate,sha,require,MAPS,sources,
               measure,cpu,SimpleNamespace,code as engine)
import audit
from certbdd import bounded
from unittest.mock import patch
from contextlib import contextmanager
import threading,re


def code():
    return sha(Path(__file__).read_bytes()+engine().encode())


@contextmanager
def allowance(seconds):
    require(threading.active_count()==1 and 240<=seconds<=7200,'isolated wall budget')
    standard=audit.run
    def execute(d,name,args,script=None):
        if name!='eqy':return standard(d,name,args,script)
        require(args==['eqy','-f','proof.eqy'] and script,'unexpected proof')
        text=bounded(d,name,args,seconds,script)
        print('eqy',sha(script.encode()),sha(text.encode()),seconds,flush=True)
        return text
    with patch.object(audit,'run',execute):
        yield


def run(a):
    require(re.fullmatch(r'(free|blank|steady)\.\d+\.(solo|\d+)\.(bk|sk|linear|ks)\.(mux|generate)',a.tag),
            'program name')
    seen=set()
    for name,src in sources(a):
        t=cpu()
        seen.add(name)
        top,text,proof=generate(src,json.loads((a.screens/(name+'.json')).read_bytes()),a)
        proof.update(wall_engine=code(),eqy_timeout=a.seconds)
        print(name,proof['candidate'],cpu()-t,flush=True)
        with allowance(a.seconds):measure(a,SimpleNamespace(top=top),src,text,proof,name)
    require(seen==set(a.only),'subject')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','platform','screens','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--styles',nargs='+',default=['free','blank','steady'])
    p.add_argument('--take',type=int,default=1)
    p.add_argument('--tag',required=True)
    p.add_argument('--reference',choices=MAPS,default='abc')
    p.add_argument('--side',type=int,required=True)
    p.add_argument('--seconds',type=int,default=2400)
    run(p.parse_args())
