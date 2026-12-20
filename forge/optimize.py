"""Local optimization of a trusted, combinational Verilog module.

The result is initialized to the exact input bytes. Only a fully verified,
timing-clean improvement is atomically substituted. No remote inference.
"""
from pathlib import Path
import argparse,json,re,sys,time
ROOT=Path(__file__).resolve().parent
for d in (ROOT,ROOT/'engine',ROOT/'pairs',ROOT/'recover',ROOT/'lift',ROOT/'credit',ROOT/'choice',ROOT/'scope'):
    if str(d) not in sys.path:sys.path.insert(0,str(d))
for d in (ROOT/'agent',ROOT/'relation',ROOT/'phase'):
    if str(d) not in sys.path:sys.path.append(str(d))
from audit import check_protected,validate,check_syntax,frontend,unrestricted,audit,cpu,write,MAPS
from flow import digest,run,LIB_SHA

CONTRACT='nangate45-2ns-binary-combinational'
def trusted(top,src):
    """Only byte-identical, published benchmark front ends can use the wider parser."""
    for entry in (ROOT/'agent/results.jsonl').read_text().splitlines():
        r=json.loads(entry)
        if r.get('variant')=='base' and r['name']==top and r.get('src')==digest(src):return True
    # Normalized evaluation shells are pinned by bytes and top name.
    # The registry is data, separate from the frozen algorithms and weights.
    registry=ROOT/'evaluation/normalized.json'
    if registry.is_file():
        return any(r['top']==top and r['sha256']==digest(src) for r in json.loads(registry.read_text()))
    return False

def inspect_source(src,top,path,benchmark=False):
    validate(top)
    canonical=benchmark and trusted(top,src)
    if benchmark and not canonical:raise ValueError('unrecognized benchmark source')
    spec=unrestricted(src) if canonical else src
    process=check_syntax(spec,canonical)
    if not canonical and not process:
        from dialect import lexical
        visible=lexical(spec)[0]
        # This small dialect has no elaboration, ambiguous values, special
        # net types, synthesis directives, procedural or timing semantics.
        if not visible.isascii() or re.search(rb"(?i)\b(?:casex|casez|real|event|wor|wand|uwire|supply0|supply1|force|large|tri\w*|pull\w*|specparam|time|alias|let|fork|wait|config|synthesis|synopsys|pragma|translate_\w*|full_case|parallel_case)\b|[\\$@]|\x00|===|!==|/\*",visible):
            raise ValueError('unsupported continuous assignment syntax')
        if not re.search(rb'\bassign\b',visible):raise ValueError('no continuous assignment')
    path.mkdir()
    (path/'spec.v').write_bytes(spec)
    interface=frontend(path,'spec',top)
    check_protected(path,'spec',top,interface,canonical)
    if not canonical and any(a[3] not in (0,1) or a[5] not in (0,1) or
            a[4]<0 or a[4]+a[2]>2**30 for a in interface):
        raise ValueError('unsupported port index')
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
    def __init__(self,model,*,scorer=None,backbone=None,prices=None,int8=False,threads=1):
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
        elif meta['kind']=='conditional-ffn-operand-v1':
            from cached_switch import Policy
            base=ROOT/'weights/wide-scratch-327.safetensors'
            self.model=Policy(path,base,int8=int8)
            self.meta.update(mode='scratch',scratch=sha(base),parameters=meta['parameters'],
                             shards=len(meta['shards']),residual_precision='int8-row',
                             decoder_precision='dynamic-int8' if int8 else 'float32')
        elif meta['kind']=='operand-int8-v1':
            from portable import Portable
            self.model=Portable(path)
            self.meta.update(mode='scratch',decoder_precision='int8',quantize=True,
                             unquantized=meta['float_sha'])
        elif meta['kind']=='operand-attention-v1':
            from operand import Policy
            base=ROOT/'weights/paired-f17.safetensors'
            self.model=Policy(path,base,int8)
            self.meta['mode']=meta['config']['mode']
            if meta['decoder']:self.meta['projection_model']=sha(base)
        elif meta['kind']=='pair-rel-v1':
            from network_joint import obtain
            self.model=obtain(('q8:' if int8 else '')+str(path))
        elif meta['kind']=='conditioned-operands-v1':
            from set_policy import Policy
            from set_encoder import Backbone,REV,SHA
            base=ROOT/'weights/operand-early.safetensors'
            if not backbone:raise ValueError('provide the pinned encoder')
            self.backbone=Backbone(Path(backbone),int8)
            self.model=Policy(path,base,self.backbone,q8=int8)
            self.meta.update(mode=meta['config']['mode'],scratch=sha(base),
                   pretrained_backbone=SHA,revision=REV,backbone_precision='dynamic-int8' if int8 else 'float32')
        elif meta['kind']=='conditional-rel-v1':
            from deep import Policy,REV,SHA
            base=ROOT/'weights/paired-f17.safetensors'
            self.model=Policy(path,base,backbone,quantized=int8)
            self.meta['projection_model']=sha(base)
            self.meta['mode']=self.model.net.mode
            if self.model.net.context:
                self.meta.update(pretrained_backbone=SHA,revision=REV,
                                 backbone_precision='dynamic-int8' if int8 else 'float32')
        else:raise ValueError('unknown model')
        if scorer:
            from learn import Scorer
            self.scorer=Scorer(scorer,int8)
            self.meta['word_value']=sha(scorer)
        self.prices=None
        if prices:
            with safe_open(str(prices),framework='pt',device='cpu') as f:
                price_kind=json.loads(f.metadata()['trace'])['kind']
            if price_kind=='signed-cut-charge-v1':
                from charge import Score
            else:
                from fit import Score
            self.prices=Score(prices,int8)
            self.meta['gate_prices']=sha(prices)
    def condition(self,source,top):
        if self.cond:return self.cond.instantiate(source,top,self.backbone,q8=self.int8)
        return self.model

def generate(mod,top,net,*,approach='carry',scorer=None,plan=None,prices=None,blend=.65,discover=0,beam=20,limit=24,radix=None,abc_id=1,paired=None,judge=None,strength=1.35):
    from study import abc,Plan
    from fusion import Fusion
    from broadcast import Broadcast
    from radix import lower
    if radix is None:radix=0 if approach in ('choice','relation','assemble','weave') else 1
    if not (1<=beam<=48 and 1<=limit<=128 and abc_id in range(4) and radix in range(5)):
        raise ValueError('search bounds')
    if approach=='weave':
        from compete import weave
        if prices is None or scorer is None or judge is None or paired or plan or radix or discover:
            raise ValueError('weave requires scorer, prices and comparator')
        return weave(mod,top,net,scorer,prices,judge,beam=beam,limit=limit,strength=strength,
                     blend=blend,abc_id=abc_id)
    if judge is not None:raise ValueError('comparator requires weave')
    if approach=='assemble':
        from assemble import construct
        if prices is None or scorer is None or plan or radix!=0 or abc_id!=1 or not 0<=discover<=512:
            raise ValueError('assemble requires scorer, prices and default lowering')
        if discover and paired is None:raise ValueError('supply paired model to discover programs')
        return construct(mod,top,net,scorer,prices,beam=beam,limit=limit,
                         specialized=('contract',2,paired) if paired is not None else None,sites=discover or 96)
    if paired is not None:raise ValueError('paired auxiliary requires assemble')
    if approach=='relation':
        from compiler import Compiler
        from observe import apply
        if plan or radix!=0 or beam>32 or not 0<=discover<=512:
            raise ValueError('relation configuration')
        first=abc(Compiler(mod,1).run(),1)
        result,stats,edits=apply(first,('contract',2,net),amount=discover or 96,
                                 samples=192,iterations=3,beam=beam,limit=min(limit,7))
        z=abc(result,abc_id)
        out=z.verilog(top,mod['ports']).encode()
        return out,dict(approach=approach,beam=beam,limit=min(limit,7),abc=abc_id,
                        sites=discover or 96,samples=192,iterations=3,before=first.score(),
                        after=result.score(),graph=z.score(),stats=stats,edits=edits,candidate=digest(out))
    if approach=='choice':
        from mix import build,extract
        if scorer is None or prices is None:raise ValueError('supply --scorer and --prices')
        if plan or radix or not 0<=blend<=1 or not 0<=discover<=1024:
            raise ValueError('choice configuration')
        arena,items,graphs=build(mod,net,scorer,prices,beam=beam,limit=limit)
        try:
            added={}
            if discover:
                from derive import derive
                added=derive(arena,net,discover,beam,blend,True)
            g,info=extract(arena,'flow',blend)
            z=abc(g,abc_id)
            out=z.verilog(top,mod['ports']).encode()
            return out,dict(approach=approach,beam=beam,limit=limit,abc=abc_id,blend=blend,
                            discover=discover,programs=graphs,merged=arena.report(),extensions=added,
                            extraction=info,graph=z.score(),candidate=digest(out))
        finally:arena.close()
    if discover:raise ValueError('cut discovery requires choice mode')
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
            not report.get('all_outputs_defined') or not report.get('verified') or
            not report.get('sat') or not report.get('eligible')):
        return False
    from procedural import translation
    drivers=translation(unrestricted(source) if report.get('canonical') else source)
    if drivers:
        item=report.get('process',{})
        if not (item.get('sat') and item.get('defined') and item.get('explicit')==digest(drivers)):return False
    if report.get('proof')=='bdd':
        state=report.get('diagram',{})
        if not report.get('all_outputs_defined') or not state.get('proved') or len(state.get('networks',[]))!=8:
            return False
    if required and (not report.get('eqy') or not report.get('simulation',{}).get('count')):return False
    a,b=report['original_impl'],report['result_impl']
    return (0<b['area']<a['area'] and a['constants']==b['constants'] and
            all(z['met'] and z['cec'] and 0<=z['slack']<=2 for z in (a,b)))

def same(left,right):
    for k in ['top','source','spec','candidate','mapping','canonical','interface','proof']:
        if left[k]!=right[k]:return False
    return all(left[k][z]==right[k][z] for k in ('original_impl','result_impl')
               for z in ['area','slack','met','sha','constants','cec'])

def certify(d,source,candidate,top,*,canonical=False,baseline='abc',route=None,proof='direct',targeted=False):
    """Run twice in separate directories. The final pass also uses EQY and simulation."""
    if targeted and route is None:raise ValueError('targeted sizing requires routing')
    first=audit(d/'check',source,candidate,top,canonical=canonical,style=baseline,replay=False,proof=proof)
    info=dict(accepted=False,check=first)
    if not confirm(first,source,candidate):
        info['reason']=first.get('error','mapped timing or area criterion not met')
        return info
    replay=audit(d/'replay',source,candidate,top,canonical=canonical,style=baseline,replay=True,proof=proof)
    info['independent']=replay
    if not confirm(replay,source,candidate,True) or not same(first,replay):
        info['reason']=replay.get('error','independent audit mismatch')
        return info
    old,new=first['original_impl'],first['result_impl']
    info['mapped_fraction']=1-new['area']/old['area']
    if route is not None:
        from physical import route as physical,comparable,consistent
        for label,folder,prefix in [('routing','check','route-'),('routing_replay','replay','reroute-')]:
            items={}
            for name in ['original','candidate']:
                items[name]=physical(d/folder,d/(prefix+name),Path(route),name,repair=True,targeted=targeted)
            info[label]=items
            a,b=items['original'],items['candidate']
            if not comparable(a,b):
                info['reason']='unverified route or no routed improvement'
                return info
        if not consistent(info['routing'],info['routing_replay']):
            info['reason']='routed replay mismatch'
            return info
        info['routed_fraction']=1-b['area']/a['area']
    info['accepted']=True
    info['reason']='verified improvement'
    return info

def optimize(source,top,output,*,weights,contract=None,scorer=None,backbone=None,prices=None,blend=.65,discover=0,int8=False,
             benchmark=False,route=None,targeted=False,paired=None,judge=None,strength=1.35,approach='carry',baseline='abc',proof='direct',beam=20,limit=24,radix=None,abc_id=1):
    """Return result bytes and a JSON-compatible report. The destination must be fresh."""
    source=bytes(source)
    d=Path(output)
    d.mkdir(exist_ok=False,parents=True)
    out=d/'result.v'
    out.write_bytes(source)
    path=d/'report.json'
    t=cpu();tic=time.monotonic()
    rep=dict(source=digest(source),top=top,accepted=False,result=digest(source),reason='incomplete',
             contract=contract,baseline=baseline,proof=proof,require_routing=route is not None)
    write(path,rep)
    try:
        if contract!=CONTRACT:raise ValueError('explicit fixed constraint contract required')
        if baseline not in MAPS:raise ValueError('unknown synthesis strategy')
        rep['library']=LIB_SHA
        mod,canonical=inspect_source(source,top,d/'front',benchmark)
        before=cpu()
        runner=weights if isinstance(weights,Proposer) else Proposer(weights,scorer=scorer,backbone=backbone,prices=prices,int8=int8)
        rep['model']=runner.meta
        aux=None
        if paired is not None:
            other=paired if isinstance(paired,Proposer) else Proposer(paired,backbone=backbone,int8=int8)
            if other.meta['type'] not in ('pair-rel-v1','conditional-rel-v1','operand-attention-v1','operand-int8-v1','conditioned-operands-v1','conditional-ffn-operand-v1'):raise ValueError('need paired weights')
            rep['paired_model']=other.meta
            aux=other.model
        comparator=None
        if judge is not None:
            from duel import Duel
            from package import sha
            comparator=Duel(judge,int8)
            rep['comparison_model']=sha(judge)
        rep['load_cpu']=cpu()-before
        before=cpu()
        joint=runner.meta['type'] in ('pair-rel-v1','conditional-rel-v1','operand-attention-v1','operand-int8-v1','conditioned-operands-v1','conditional-ffn-operand-v1')
        if joint!=(approach=='relation'):raise ValueError('relation weights and approach must agree')
        policy=runner.condition(source,top)
        prior={tag:decoder.visits.copy() for tag,decoder in [('model',policy),('paired_model',aux)]
               if rep.get(tag,{}).get('type')=='conditional-ffn-operand-v1'}
        candidate,info=generate(mod,top,policy,approach=approach,beam=beam,limit=limit,radix=radix,
                                abc_id=abc_id,scorer=runner.scorer,prices=runner.prices,blend=blend,discover=discover,paired=aux,
                                judge=comparator,strength=strength)
        from dialect import inherit
        candidate=inherit(source,candidate,canonical)
        rep['infer_cpu']=cpu()-before;rep['proposal']=info
        for tag,decoder in [('model',policy),('paired_model',aux)]:
            if rep.get(tag,{}).get('type')=='conditional-ffn-operand-v1':
                # Weights may be cached across API calls. Preserve only
                # per-call counts in the result, even for a reused proposer.
                visits=decoder.visits-prior[tag]
                rep[tag]=dict(rep[tag],distinct_routes=len(visits),decisions=sum(visits.values()))
        (d/'proposal.v').write_bytes(candidate)
        if source==candidate:raise ValueError('unchanged bytes')
        decision=certify(d,source,candidate,top,canonical=canonical,baseline=baseline,route=route,proof=proof,targeted=targeted)
        rep['evidence']=decision
        rep['reason']=decision['reason']
        if decision['accepted']:
            tmp=d/'result.partial'
            tmp.write_bytes(candidate)
            rep.update(accepted=True,result=digest(candidate))
    except Exception as err:
        rep['reason']=type(err).__name__+' '+str(err)[:200]
    rep.update(cpu=round(cpu()-t,4),wall=round(time.monotonic()-tic,4))
    # Keep the source at the result path until the final receipt exists.
    # Readers must also check the result digest against the receipt.
    write(path,rep)
    if rep['accepted']:tmp.replace(out)
    return out.read_bytes(),rep

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('top')
    p.add_argument('output',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--scorer',type=Path)
    p.add_argument('--backbone',type=Path)
    p.add_argument('--prices',type=Path)
    p.add_argument('--paired',type=Path)
    p.add_argument('--judge',type=Path)
    p.add_argument('--strength',type=float,default=1.35)
    p.add_argument('--blend',type=float,default=.65)
    p.add_argument('--discover',type=int,default=0)
    p.add_argument('--route',type=Path,help='require routed validation with this Nangate45 platform directory')
    size=p.add_mutually_exclusive_group()
    size.add_argument('--targeted',action='store_true',help='restrict broad sizing to violating cells during repair on both routes')
    size.add_argument('--minimal',action='store_const',const='minimal',dest='targeted',help='increase drive only as required before setup optimization on both routes')
    size.add_argument('--guarded',action='store_const',const='guarded',dest='targeted')
    p.add_argument('--nangate45-2ns',dest='contract',action='store_const',const=CONTRACT)
    p.add_argument('--benchmark',action='store_true',help='allow hash-pinned normalized research modules')
    p.add_argument('--int8',action='store_true')
    p.add_argument('--approach',choices=['carry','parallel','broadcast','shared','shared-plus','choice','relation','assemble','weave'],default='carry')
    p.add_argument('--proof',choices=('direct','bdd'),default='direct')
    p.add_argument('--baseline',choices=tuple(MAPS),default='abc')
    for k,v in [('beam',20),('limit',24),('radix',None),('abc_id',1)]:p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    args=vars(p.parse_args())
    src=args.pop('source').read_bytes()
    _,report=optimize(src,**args)
    print(json.dumps({k:report[k] for k in ('accepted','reason','source','result','cpu','wall')}))
