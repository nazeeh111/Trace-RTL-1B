"""Recover full binary word behavior through extensions and input selection.

A don't-care default is removed only if the entire decoder is proved
exhaustive and mutually exclusive for all binary inputs. A second proof
uses Yosys undef propagation on the original *and* a direct miter. Reject
reachable X, high impedance, assumptions, inout ports and state. These
internal proofs are additional to the external optimizer's acceptance gate.
"""
from algebra import (sha,raw,require,cpu,Path,json,Counter,resource,argparse,library,Task,contract,
                   LABELS,GATES,gate_seeds,base,random,invert,code as grammar)
from processor_shift import (sources,movement_cases,modify,verify,measure,rtl,Graph,clone,
               roles,ports,alias,Control,cells,write,realize,code as lowering)
from surfaces import Subject,groups,module,Compiler,Word,Task as Analyze
from slices import analyze,Branch,Cofactors,Mode,Move,Universe
from compose import local
from dataclasses import replace,dataclass
import sys,copy,tempfile,subprocess,itertools
sys.path.append(str(Path(__file__).resolve().parents[1]/'independent'))
from qualification import screen,IDENT,yosys,YOSYS


def code():
    return sha(Path(__file__).read_bytes()+(grammar()+lowering()).encode()+
               (Path(__file__).resolve().parents[1]/'independent/qualification.py').read_bytes())


def domain(mod):
    for cell in mod['cells'].values():
        for pin,xs in cell['connections'].items():
            if any(b not in ('0','1') and type(b)!=int for b in xs):
                require(cell['type']=='$pmux' and pin=='A' and
                      all(k in ('x','0','1') or type(k)==int for k in xs),'unresolved input')
    require(all(k!='x' and k!='z' for u in mod['ports'].values() for k in u['bits']),'unknown port')


def defaults(top,mod,out=None):
    require(IDENT.fullmatch(top),'unsupported top')
    ports_=screen(mod)
    domain(mod)
    affected=[key for key,t in mod['cells'].items() if t['type']=='$pmux'
              and 'x' in t['connections']['A']]
    if not affected:return mod,dict(rewrites=0)
    require(subprocess.check_output(['yosys','-V'],text=True).strip()==YOSYS,'changed Yosys')
    selectors=[mod['cells'][key]['connections']['S'] for key in affected]
    probe=copy.deepcopy(mod)
    probe['ports']={k:t for k,t in probe['ports'].items() if t['direction']=='input'}
    require('trace_selectors' not in probe['ports'],'name conflict')
    probe['ports']['trace_selectors']=dict(direction='output',bits=sum(selectors,[]))
    # Compile only the selector cones. A cone that itself reaches
    # an X literal is rejected and cannot certify its own irrelevance.
    g=Compiler(probe).run()
    u=Universe(tuple(range(1,g.n+1)),cap=220000)
    bits=clone(g,u,g.out,u.pins)
    start=0
    for group in selectors:
        seen=0
        for active in bits[start:start+len(group)]:
            require(u.AND(seen,active)==0,'ambiguous selection')
            seen=u.AND(1^seen,1^active)^1
        require(seen==1,'reachable default')
        start+=len(group)
    require(start==len(bits),'missing controls')
    fresh=copy.deepcopy(mod)
    for key in affected:
        c=fresh['cells'][key]['connections']
        c['A']=['0' if x=='x' else x for x in c['A']]
    require(ports_==screen(fresh),'interface changed')
    outputs=','.join(k[0] for k in ports_ if k[1]=='output')
    with tempfile.TemporaryDirectory(prefix='prove-mux-') as tmp:
        work=Path(tmp) if out is None else out
        if out is not None:work.mkdir(exist_ok=False)
        modules={}
        for tag,body in [('original',mod),('normalized',fresh)]:
            d=copy.deepcopy(body)
            d.get('attributes',{}).pop('top',None)
            modules[tag]=d
        (work/'both.json').write_text(json.dumps(dict(modules=modules)))
        defined=yosys(work,'defined',f'''read_json both.json
hierarchy -check -top original
check -assert
sat -enable_undef -set-def-inputs -set-any-undef {outputs}
''')
        require(defined.count(b'Import any_undef constraint')==1 and
                defined.count(b'SAT solving finished - no model found.')==1,'undefined source')
        proof=yosys(work,'equivalent','''read_json both.json
miter -equiv -flatten original normalized compare_both
prep -top compare_both
check -assert
sat -enable_undef -set-def-inputs -verify -prove trigger 0
''')
        require(proof.count(b'SAT proof finished - no model found: SUCCESS!')==1,'completion')
    return fresh,dict(rewrites=len(affected),arms=list(map(len,selectors)),nodes=len(u.nodes),
          bus=sha(raw(ports_)),original=sha(raw(mod)),normalized=sha(raw(fresh)),
          total=True,unique=True,miter=True)


def trial(a):
    for name,src in sources(a):
        t=cpu()
        top,mod=module(src)
        mod,checks=defaults(top,mod)
        print(name,checks,flush=True)
        g=Compiler(mod).run()
        for i,c in enumerate(groups(mod,g)):
            try:
                task=Analyze.recover(Word(g,c,cap=a.cap))
                print(name,i,task.profile(),round(cpu()-t,3),flush=True)
                seen=set()
                for j,(sig,q) in enumerate(zip(task.word.targets,task.rows,strict=True)):
                    if sig in seen:continue
                    seen.add(sig)
                    if a.verbose:print(j,q.kind(),q.data,q.active,q.move,flush=True)
            except ValueError as e:print(name,i,'unsupported',str(e)[:72],flush=True)
    print(round(cpu(),3),resource.getrusage(0).ru_maxrss)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--verbose',action='store_true')
    p.add_argument('--cap',type=int,default=650000)
    trial(p.parse_args())


if __name__=='__main__':main()
