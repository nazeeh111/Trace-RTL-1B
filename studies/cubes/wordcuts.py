"""Expose internal word outputs as cut points without releasing observables.

The boundary remains a combinational function of primary inputs. Replacing
internal logic needs proof on every cut output even if a downstream select
might mask the difference. An external full-module proof is still required.
This file alone only profiles already-exposed development designs.
"""
from relational import (Graph,Universe,Path,extract,sha,digest,time,Counter,require,Chain,raw)
from compiler import Compiler
from relational import full,construct,random
from check_states import simulate
from partition import ROOT
from dataclasses import dataclass
import itertools,json,subprocess,tempfile,argparse


def module(text):
    with tempfile.TemporaryDirectory(prefix='word-cuts-') as d:
        path=Path(d)
        (path/'source.v').write_bytes(text)
        p=subprocess.run(['yosys','-Q','-T','-p',
               'read_verilog -noautowire source.v; hierarchy -check -auto-top; proc; check -assert; '
               'opt; check -assert; write_json out.json'],cwd=path,timeout=180,
               stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        require(p.returncode==0,'frontend')
        data=json.loads((path/'out.json').read_bytes())
    require(len(data['modules'])==1,'requires one flat module')
    return next(iter(data['modules'].items()))


def ancestors(g,roots):
    seen={x>>1 for x in roots}
    for j in range(len(g.gates)-1,g.n,-1):
        if j in seen:
            a,b=g.gates[j]
            seen.update([a>>1,b>>1])
    return seen


def reduce_graph(g,roots):
    seen=ancestors(g,roots)
    pins=tuple(i for i in sorted(seen) if 0<i<=g.n)
    if not pins:return None,()
    sub=Graph(len(pins))
    literal={0:0,**{j:2*i for i,j in enumerate(pins,1)}}
    def get(x):return literal[x>>1]^(x&1)
    for j in sorted(seen):
        if j<=g.n:continue
        x,y=g.gates[j]
        literal[j]=sub.AND(get(x),get(y))
    sub.out=list(map(get,roots))
    return sub.prune(),pins


def schedules(pins,ports):
    active={j:i for i,j in enumerate(pins,1)}
    ordered=[]
    at=1
    for port in ports.values():
        if port['direction']!='input':continue
        width=len(port['bits'])
        word=[active[k] for k in range(at,at+width) if k in active]
        if word:ordered.append((word,width))
        at+=width
    wide=max(w for x,w in ordered)
    buses=[v for v,w in ordered if len(v)>=max(5,wide*.45) and len(v)>=w*.5]
    rest=[tuple(v[j:j+2]) for v,w in ordered if v not in buses for j in range(0,len(v),2)]
    done=set()
    for reverse in (False,True):
        groups=[]
        for i in range(max(map(len,buses),default=0)):
            current=[word[-1-i if reverse else i] for word in buses if i<len(word)]
            groups.extend(tuple(current[j:j+2]) for j in range(0,len(current),2))
        for k,steps in enumerate((rest+groups,groups+rest)):
            code=tuple(steps)
            if code not in done:
                require(sorted(sum(code,()))==list(range(1,len(pins)+1)),'missing pins')
                done.add(code)
                yield 2*int(reverse)+k,code


@dataclass
class Cut:
    roots:tuple
    pins:tuple
    ref:Graph
    index:int
    family:str
    alternatives:dict
    saving:int


def insert(target,g,pins):
    require(len(pins)==g.n,'boundary')
    values=[0,*pins]
    def wire(x):return values[x>>1]^(x&1)
    for u,v in g.gates[g.n+1:]:
        values.append(target.AND(wire(u),wire(v)))
    return list(map(wire,g.out))


def rewrite(g,replacements):
    out=Graph(g.n)
    substitutions={}
    for cut,new in replacements:
        xs=insert(out,new,[2*j for j in cut.pins])
        for root,wire in zip(cut.roots,xs,strict=True):
            require(root>>1>g.n and root>>1 not in substitutions,'overlap')
            substitutions[root>>1]=wire^(root&1)
    values=list(range(0,2*g.n+1,2))
    def get(x):return values[x>>1]^(x&1)
    for j,(x,y) in enumerate(g.gates[g.n+1:],g.n+1):
        values.append(substitutions[j] if j in substitutions else out.AND(get(x),get(y)))
    out.out=list(map(get,g.out))
    return out.prune()


def inspect(compiled,*,width=8,budget=28,variant=4,min_area=15):
    g=compiled.g
    visible=ancestors(g,g.out)
    reach={y for y in visible if y>g.n}
    status=Counter()
    outputs=[]
    groups=[('all',g.out)]
    for port in compiled.ports.values():
        if port['direction']=='output':groups.append(('port',compiled.vec(port['bits'])))
    for j in reversed(compiled.order):
        pins=compiled.conn[j]['Y']
        if len(pins)>=4 or compiled.kind[j] in ('le','lt','ge','gt','eq','ne','reduce_or','reduce_and'):
            groups.append((compiled.kind[j],compiled.vec(pins)))
    work={}
    for name,word in groups:
        roots=tuple(dict.fromkeys(x>>1 for x in word if x>>1 in reach))
        if not roots or roots in work or len(roots)>192:continue
        hidden=set(roots)
        # Charge only gates which would actually disappear if all
        # the corresponding cutpoints were replaced by free inputs.
        stack=[x>>1 for x in g.out]
        visited=set()
        while stack:
            k=stack.pop()
            if k in visited or k in hidden or k<=g.n:continue
            visited.add(k)
            stack.extend(v>>1 for v in g.gates[k])
        saved=len(reach)-len(visited)
        if saved<min_area:continue
        out=tuple(2*i for i in roots)
        work[roots]=(name,out,saved)
    status['groups']=len(work)
    for idx,(name,roots,saved) in enumerate(sorted(work.values(),key=lambda v:-v[2])[:budget]):
        status['tests']+=1
        sub,pins=reduce_graph(g,roots)
        if sub is None or not 4<=len(pins)<=192:continue
        strategies={}
        for index,blocks in schedules(pins,compiled.ports):
            if index>=variant:continue
            try:chain=extract(sub,blocks,width,node_cap=28000)
            except ValueError as e:
                if str(e) not in ('operation cap','decision node cap','state cap'):raise
                status[str(e)]+=1
                continue
            if chain.width<3:continue
            strategies[index]=chain
            status['chains']+=1
        if strategies:outputs.append(Cut(roots,pins,sub,idx,name,strategies,saved))
    return outputs,dict(status,cuts=len(outputs))


def source(path,key):
    directory=ROOT.parent/'cover/kit/expected.json'
    check=json.loads(directory.read_bytes())[key]['v_sha256']
    signed=(path/(key+'.v')).read_bytes()
    require(check==sha(signed),'unrecognized development source')
    return signed


def check(a):
    roster=json.loads((ROOT.parent/'cover/kit/expected.json').read_bytes())
    for name in a.only or sorted(roster):
        tick=time.process_time()
        rtl=source(a.inputs,name)
        top,item=module(rtl)
        try:
            comp=Compiler(item)
            g=comp.run()
        except (ValueError,KeyError) as exc:
            print(name,'unsupported',str(exc)[:45],flush=True)
            continue
        cuts,stats=inspect(comp,width=a.width,budget=a.budget,variant=a.variant)
        print(name,g.score(),stats,round(time.process_time()-tick,3),flush=True)
        for cut in cuts:
            rebuilt=rewrite(comp.g,[(cut,cut.ref)])
            rng=random.Random(941)
            for _ in range(16):
                v=rng.getrandbits(g.n)
                require(simulate(rebuilt,v)==simulate(g,v),'reinsert')
            for order,chain in cut.alternatives.items():
                u=Universe(chain.order,cap=150000)
                cand,_=construct(chain,[full(m) for m in chain.sizes])
                require(u.load(cut.ref)==u.load(cand),'diagram')
            print('cut',cut.index,cut.family,cut.saving,cut.ref.score(),len(cut.roots),len(cut.pins),
                  {i:(k.width,sum(m>2 for m in k.sizes)) for i,k in cut.alternatives.items()},
                  rebuilt.score(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('--only',nargs='+')
    for k,v in dict(width=8,budget=28,variant=4).items():p.add_argument('--'+k,type=int,default=v)
    check(p.parse_args())
