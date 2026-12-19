"""Local optimization of a trusted, combinational Verilog module.

The result is initialized to the exact input bytes. Only a fully verified,
timing-clean improvement is atomically substituted. No remote inference.
"""
from pathlib import Path
import argparse,json,re,sys,time
ROOT=Path(__file__).resolve().parent
for d in (ROOT,ROOT/'engine',ROOT/'pairs',ROOT/'recover',ROOT/'lift'):
    if str(d) not in sys.path:sys.path.insert(0,str(d))
from audit import validate,check_syntax,frontend,unrestricted,audit,cpu,write,MAPS
from flow import digest,run,LIB_SHA

CONTRACT='nangate45-2ns-binary-combinational'
PROTECTED=re.compile(r'clk|clock|reset|rst|scan_|test_mode|gated_clk',re.I)
def trusted(top,src):
    """Only byte-identical, published benchmark front ends can use the wider parser."""
    for entry in (ROOT/'agent/results.jsonl').read_text().splitlines():
        r=json.loads(entry)
        if r.get('variant')=='base' and r['name']==top and r.get('src')==digest(src):return True
    return False

def inspect_source(src,top,path,benchmark=False):
    validate(top)
    canonical=benchmark and trusted(top,src)
    if benchmark and not canonical:raise ValueError('unrecognized benchmark source')
    spec=unrestricted(src) if canonical else src
    check_syntax(spec,canonical)
    if not canonical:
        # This small dialect has no elaboration, ambiguous values, special
        # net types, synthesis directives, procedural or timing semantics.
        if not spec.isascii() or re.search(rb"(?i)\b(?:casex|casez|real|event|wor|wand|uwire|supply0|supply1|force|large|tri\w*|pull\w*|specparam|time|alias|let|fork|wait|config|synthesis|synopsys|pragma|translate_\w*|full_case|parallel_case)\b|[\\$@]|\x00|===|!==|/\*",spec):
            raise ValueError('unsupported continuous assignment syntax')
        if not re.search(rb'\bassign\b',spec):raise ValueError('no continuous assignment')
    path.mkdir()
    (path/'spec.v').write_bytes(spec)
    interface=frontend(path,'spec',top)
    if any(PROTECTED.search(x[0]) for x in interface):
        raise ValueError('protected clock, reset or test port')
    if not canonical and any(a[3:]!=(0,0,0) for a in interface):
        raise ValueError('use unsigned descending, zero-based ports')
    # The ordered source is always the reference for unconditional proofs.
    # A pinned normalization may expose additional mux structure to search.
    (path/'input.v').write_bytes(src)
    log=run(path,'lower',['yosys','-s','lower.ys'],f'''read_verilog -noautowire input.v
hierarchy -check -top {top}
proc
flatten
opt
check -assert
write_json input.json
''')
    if not canonical and 'Warning:' in log:raise ValueError('lowering warning')
    data=json.loads((path/'input.json').read_text())['modules'][top]
    if len(data['cells'])>12000:raise ValueError('module size bound')
    return data,canonical

class Proposer:
    def __init__(self,model,*,scorer=None,backbone=None,int8=False,threads=1):
        import torch
        from safetensors import safe_open
        from package import restore,sha,quantize_model
        if threads not in range(1,65):raise ValueError('threads')
        torch.set_num_threads(threads)
        path=Path(model)
        with safe_open(str(path),framework='pt',device='cpu') as f:
            meta=json.loads(f.metadata()['trace'])
        self.meta=dict(decoder=sha(path),type=meta['kind'],quantize=int8)
        self.int8=int8
        self.model=self.backbone=self.cond=self.scorer=None
        if meta['kind']=='inverse-v1':
            self.model=restore(path)
            if int8 and meta['precision']!='int8':self.model=quantize_model(self.model)
            self.meta['decoder_precision']='int8' if int8 else meta['precision']
        elif meta['kind']=='conditional-v1':
            from bind import Conditional,Backbone
            self.cond=Conditional(path)
            if self.cond.context:
                if not backbone:raise ValueError('provide pinned TinyLlama directory')
                self.backbone=Backbone(Path(backbone),int8)
                self.meta['pretrained_backbone']=meta['sha']
                self.meta['backbone_precision']='dynamic-int8' if int8 else 'float32'
        else:raise ValueError('unknown model')
        if scorer:
            from learn import Scorer
            self.scorer=Scorer(scorer,int8)
            self.meta['word_value']=sha(scorer)
    def condition(self,source,top):
        if self.cond:return self.cond.instantiate(source,top,self.backbone,q8=self.int8)
        return self.model

def generate(mod,top,net,*,approach='carry',scorer=None,plan=None,beam=20,limit=24,radix=1,abc_id=1):
    from study import abc,Plan
    from fusion import Fusion
    from broadcast import Broadcast
    from radix import lower
    if not (1<=beam<=48 and 1<=limit<=128 and abc_id in range(4) and radix in range(5)):
        raise ValueError('search bounds')
    cfg=plan or Plan()
    if approach in ('carry','parallel'):
        engine=Fusion(mod,cfg,net,beam=beam)
    elif approach=='broadcast':engine=Broadcast(mod,cfg,net,beam=beam)
    elif approach in ('shared','shared-plus'):
        from quotient import Synthesis
        if scorer is None:raise ValueError('supply a word value model')
        engine=Synthesis(mod,cfg,net,beam=beam,scorer=scorer,limit=limit)
    else:raise ValueError('approach')
    engine.plus=approach in ('parallel','shared-plus')
    h=engine.run()
    if radix:h,k=lower(h,radix)
    else:k=0
    z=abc(h,abc_id)
    out=z.verilog(top,engine.ports).encode()
    return out,dict(approach=approach,beam=beam,limit=limit,radix=radix,switches=k,abc=abc_id,
                    stats=dict(engine.g.hist),paths=getattr(engine.g,'pathlog',[]),words=engine.trials,
                    graph=z.score(),candidate=digest(out))

def confirm(report,source,candidate,required=False):
    if (report.get('source')!=digest(source) or report.get('candidate')!=digest(candidate) or
            not report.get('verified') or not report.get('sat') or not report.get('eligible')):
        return False
    if required and (not report.get('eqy') or not report.get('simulation',{}).get('count')):return False
    a,b=report['original_impl'],report['result_impl']
    return (0<b['area']<a['area'] and a['constants']==b['constants'] and
            all(z['met'] and z['cec'] and 0<=z['slack']<=2 for z in (a,b)))

def same(left,right):
    for k in ['top','source','spec','candidate','mapping','canonical','interface']:
        if left[k]!=right[k]:return False
    return all(left[k][z]==right[k][z] for k in ('original_impl','result_impl')
               for z in ['area','slack','met','sha','constants','cec'])

def certify(d,source,candidate,top,*,canonical=False,baseline='abc',route=None):
    """Run twice in separate directories. The final pass also uses EQY and simulation."""
    first=audit(d/'check',source,candidate,top,canonical=canonical,style=baseline,replay=False)
    info=dict(accepted=False,check=first)
    if not confirm(first,source,candidate):
        info['reason']=first.get('error','mapped timing or area criterion not met')
        return info
    replay=audit(d/'replay',source,candidate,top,canonical=canonical,style=baseline,replay=True)
    info['independent']=replay
    if not confirm(replay,source,candidate,True) or not same(first,replay):
        info['reason']=replay.get('error','independent audit mismatch')
        return info
    old,new=first['original_impl'],first['result_impl']
    info['mapped_fraction']=1-new['area']/old['area']
    if route is not None:
        from physical import route as physical
        items={}
        for name in ['original','candidate']:
            items[name]=physical(d/'replay',d/('route-'+name),Path(route),name,repair=True)
        info['routing']=items
        a,b=items['original'],items['candidate']
        if not all(t.get('verified') and t.get('cec') and t.get('violations')==0 and
                   t.get('meets') and 0<=t['slack']<=2 for t in [a,b]):
            info['reason']='invalid routed equivalence, timing or design rules'
            return info
        if a['side']!=b['side'] or a['density']!=b['density'] or not 0<b['area']<a['area']:
            info['reason']='incomparable or unimproved route'
            return info
        info['routed_fraction']=1-b['area']/a['area']
    info['accepted']=True
    info['reason']='verified improvement'
    return info

def optimize(source,top,output,*,weights,contract=None,scorer=None,backbone=None,int8=False,
             benchmark=False,route=None,approach='carry',baseline='abc',beam=20,limit=24,radix=1,abc_id=1):
    """Return result bytes and a JSON-compatible report. The destination must be fresh."""
    source=bytes(source)
    d=Path(output)
    d.mkdir(exist_ok=False,parents=True)
    out=d/'result.v'
    out.write_bytes(source)
    path=d/'report.json'
    t=cpu();tic=time.monotonic()
    rep=dict(source=digest(source),top=top,accepted=False,result=digest(source),reason='incomplete',
             contract=contract,baseline=baseline,require_routing=route is not None)
    write(path,rep)
    try:
        if contract!=CONTRACT:raise ValueError('explicit fixed constraint contract required')
        if baseline not in MAPS:raise ValueError('unknown synthesis strategy')
        rep['library']=LIB_SHA
        mod,canonical=inspect_source(source,top,d/'front',benchmark)
        before=cpu()
        runner=weights if isinstance(weights,Proposer) else Proposer(weights,scorer=scorer,backbone=backbone,int8=int8)
        rep['load_cpu']=cpu()-before;rep['model']=runner.meta
        before=cpu()
        policy=runner.condition(source,top)
        candidate,info=generate(mod,top,policy,approach=approach,beam=beam,limit=limit,radix=radix,
                                abc_id=abc_id,scorer=runner.scorer)
        rep['infer_cpu']=cpu()-before;rep['proposal']=info
        (d/'proposal.v').write_bytes(candidate)
        if source==candidate:raise ValueError('unchanged bytes')
        decision=certify(d,source,candidate,top,canonical=canonical,baseline=baseline,route=route)
        rep['evidence']=decision
        rep['reason']=decision['reason']
        if decision['accepted']:
            tmp=d/'result.partial'
            tmp.write_bytes(candidate)
            tmp.replace(out)
            rep.update(accepted=True,result=digest(candidate))
    except Exception as err:
        rep['reason']=type(err).__name__+' '+str(err)[:200]
    rep.update(cpu=round(cpu()-t,4),wall=round(time.monotonic()-tic,4))
    write(path,rep)
    return out.read_bytes(),rep

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('top')
    p.add_argument('output',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--scorer',type=Path)
    p.add_argument('--backbone',type=Path)
    p.add_argument('--route',type=Path,help='require routed validation with this Nangate45 platform directory')
    p.add_argument('--nangate45-2ns',dest='contract',action='store_const',const=CONTRACT)
    p.add_argument('--benchmark',action='store_true',help='allow hash-pinned normalized research modules')
    p.add_argument('--int8',action='store_true')
    p.add_argument('--approach',choices=['carry','parallel','broadcast','shared','shared-plus'],default='carry')
    p.add_argument('--baseline',choices=tuple(MAPS),default='abc')
    for k,v in [('beam',20),('limit',24),('radix',1),('abc_id',1)]:p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    args=vars(p.parse_args())
    src=args.pop('source').read_bytes()
    _,report=optimize(src,**args)
    print(json.dumps({k:report[k] for k in ('accepted','reason','source','result','cpu','wall')}))
