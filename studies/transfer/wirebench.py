"""Stronger single-core synthesis controls on the same proposed graph.

The pinned ABC program is a *proposal* tool. Mapping, proof and
placement still use the common, independently versioned evaluator.
A source graph and these graph candidates never authorize delivery.
"""
from pathlib import Path
from hashlib import sha256
import os
import sys
import resource
import json
import time
import subprocess
import argparse
import io
import re
import tempfile
import shutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'forge'/'agent'))
from graph import Graph,unpack
from compiler import Compiler


REVISION='f53b0162cdf382f6e504949431fb3a4b3503427e'
ARCHIVE='1590487e4cafca87207caf5bfb3273c9ce0b9a0005aa8969a7d039010abfcba2'
EPOCH=1798413135
COMMON={
    'abc2':'balance;rewrite;refactor;balance;rewrite;rewrite -z;balance;refactor -z;rewrite -z;balance',
    'deep':'&get -n;&deepsyn -I 12 -J 6 -S 37;&put',
    'cuts':'dc2;balance;&get -n;&syn2 -m -d;&put;dc2;balance',
}
RECIPES={
    **COMMON,
    'wire':'&get -n;&rewire2 -I 500 -J 12 -S 73;&put',
    'tight':'&get -n;&syn2;&rewire2 -I 500 -J 16 -S 17 -R 1;&put',
    'cell':'read_lib -w cells.lib;&get -n;&rewire2 -I 100 -J 8 -S 83 -M 1 -A 1;&put',
    'window':'read_lib -w cells.lib;strash;amap;stochmap -N 14 -P 1 -S 29 -I 3 '
             '"strash; &get; &rewire2 -I 500 -J 8 -S 59; &put; amap";strash',
}
BUDGET=48


def require(v,why):
    if not v:raise ValueError(why)


def sha(x):return sha256(x).hexdigest()


def cpu():
    a=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time()+a.ru_utime+a.ru_stime


def limits():
    for name,cap in [(resource.RLIMIT_CPU,BUDGET),(resource.RLIMIT_CORE,0)]:
        soft,hard=resource.getrlimit(name)
        if hard!=resource.RLIM_INFINITY:cap=min(cap,hard)
        if soft!=resource.RLIM_INFINITY:cap=min(cap,soft)
        resource.setrlimit(name,(cap,cap))


def tool(binary):
    path=Path(binary).resolve(strict=True)
    require(path.is_file() and os.access(path,os.X_OK),'missing ABC')
    return dict(revision=REVISION,sha256=sha(path.read_bytes()),time=BUDGET,commands=RECIPES)


def checked_binary(toolpath,stamp):
    path=Path(toolpath).resolve(strict=True)
    require(tool(path)==stamp,'ABC changed')
    return path


def read_aig(blob):
    header=blob.split(b'\n',1)[0].split()
    require(len(header)==6 and header[0]==b'aig','binary AIG expected')
    m,n,l,q,a=map(int,header[1:])
    require(l==0 and m==n+a and 0<n<=2048 and 0<q<=2048 and 0<=a<200000,'unsupported circuit')
    return Graph.load(blob,n,q)


def labeled(data,graph):
    # ABC's GIA commands can restore generic positional names. Recognize
    # only the two exact positional schemes. A permutation of either
    # scheme is a hard error. Check the normalized proposal with CEC.
    stream=io.BytesIO(data)
    head=stream.readline().split()
    require(len(head)==6 and head[0]==b'aig','unexpected AIG')
    m,n,l,q,a=map(int,head[1:])
    require(n==graph.n and len(graph.out)==q and l==0 and 0<=a<200000
            and m==a+n,'different boundary')
    for _ in range(q):
        z=int(stream.readline())
        require(0<=z<=m*2+1,'bad output')
    for k in range(n+1,m+1):
        hi=k*2-unpack(stream)
        lo=hi-unpack(stream)
        require(0<=lo<=hi<k*2,'ordered AIG')
    stop=stream.tell()
    names=set()
    for line in stream:
        if line==b'c\n':break
        match=re.fullmatch(rb'([io])([0-9]+) (i_|o_|pi|po)([0-9]+)\n',line)
        require(match is not None,'missing graph port')
        kind,idx,prefix,label=match.groups()
        require(kind in prefix and int(idx)==int(label),'changed graph port order')
        require((kind,int(idx)) not in names,'duplicate graph port')
        names.add((kind,int(idx)))
    positions=[(k,j) for k,total in [(b'i',n),(b'o',q)] for j in range(total)]
    require(names==set(positions),'incomplete ports')
    portable=data[:stop]+b''.join(b'%s%d %s_%d\n'%(k,j,k,j) for k,j in positions)+b'c\n'
    return Graph.load(portable,n,q)


def execute(graph,method,binary):
    require(method in RECIPES,'fixed command')
    command='read_aiger src.aig;strash;'+RECIPES[method]+';write_aiger -s result.aig'
    t=cpu()
    binary=Path(binary).resolve()
    with tempfile.TemporaryDirectory(prefix='wirebench-') as temp:
        d=Path(temp)
        src=graph.binary()
        (d/'src.aig').write_bytes(src)
        if 'cells.lib' in command:
            shutil.copyfile(os.environ['LIB'],d/'cells.lib')
        env=dict(os.environ,OMP_NUM_THREADS='1')
        p=subprocess.run([str(binary),'-s','-c',command],cwd=d,env=env,
             stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
             timeout=3600,preexec_fn=limits)
        path=d/'result.aig'
        require(p.returncode==0 and path.is_file() and path.stat().st_size<16777216 and
                b'unknown command' not in p.stdout.lower(),'ABC failed '+method+' '+str(p.returncode))
        y=labeled(path.read_bytes(),graph)
        (d/'proposal.aig').write_bytes(y.binary())
        proof=subprocess.run(['yosys-abc','-s','-c','cec src.aig proposal.aig'],
                      cwd=d,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT,preexec_fn=limits,timeout=3600)
        require(proof.returncode==0 and b'Networks are equivalent' in proof.stdout,'unproved AIG')
        require(all(0<=x<len(y.gates)*2 for x in y.out),'bad output index')
        # A separate evaluator subsequently checks the complete source
        # against the actual emitted RTL, including port order.
        return y,dict(method=method,origin=sha(src),result=sha(y.binary()),
             first=graph.score(),after=y.score(),cpu=round(cpu()-t,6))


def fill(module):
    # Some Yosys graphs contain internal x constants under masked cases.
    # One deterministic proposal uses zero there. The original module,
    # SAT with definedness, and the entire verification chain are retained.
    from copy import deepcopy
    mod=deepcopy(module)
    count=0
    for cell in mod['cells'].values():
        for name,x in cell['connections'].items():
            if name=='Y':continue
            for k,v in enumerate(x):
                if v=='x':x[k]='0';count+=1
    return mod,count


def lower(module):
    fixed,count=fill(module)
    return Compiler(fixed,1).run(),count


def candidate(module,top,method,binary):
    g,count=lower(module)
    y,t=execute(g,method,binary)
    t.update(internal_x=count)
    return y.verilog(top,module['ports'],recover=False).encode(),t


def example(n):
    r=Graph(2*n+3)
    use,flip,cin=[(2*n+j)*2 for j in (1,2,3)]
    for i in range(n):
        x=(i+1)*2
        a=r.XOR((i+1+n)*2,flip)
        p=r.XOR(x,a)
        r.out.append(r.MUX(use,r.XOR(p,cin),r.AND(x,a)))
        cin=r.OR(r.AND(x,a),r.AND(p,cin))
    r.out.append(cin)
    return r.prune()


def test(binary,commands,span):
    print('identity',tool(binary)['sha256'],flush=True)
    for n in span:
        g=example(n)
        require(read_aig(g.binary()).binary()==g.binary(),'input round trip')
        for method in commands:
            out,rec=execute(g,method,binary)
            clone,other=execute(g,method,binary)
            require(out.binary()==clone.binary(),'nondeterministic construction '+method)
            with tempfile.TemporaryDirectory() as folder:
                for name,y in [('a',g),('b',out)]:
                    (Path(folder)/(name+'.aig')).write_bytes(y.binary())
                p=subprocess.run(['yosys-abc','-s','-c','cec a.aig b.aig'],cwd=folder,
                         capture_output=True,timeout=60)
                require(p.returncode==0 and b'Networks are equivalent' in p.stdout,'CEC '+method)
            print(n,method,rec['first'],rec['after'],rec['result'][:16],rec['cpu'],other['cpu'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('abc',type=Path)
    p.add_argument('--commands',nargs='+',default=list(RECIPES),choices=list(RECIPES))
    p.add_argument('--span',type=int,nargs='+',default=[4,16,32])
    a=p.parse_args()
    test(a.abc,a.commands,a.span)
