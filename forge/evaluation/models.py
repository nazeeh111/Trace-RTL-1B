"""One proposal interface for learned programs and control algorithms."""
from pathlib import Path
import importlib.util,sys,hashlib,math
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from optimize import Proposer,generate
# The word decoder imports lift.corpus. Legacy unqualified imports in the
# joint gate trainer must resolve to its own dataset, as in standalone use.
sys.path.remove(str(ROOT/'relation'))
sys.path.insert(0,str(ROOT/'relation'))
for name in ('opponent','backbone','factor','order','prefix'):
    sys.path.append(str(ROOT/name))
from study import abc
from compiler import Compiler
from assemble import construct,Typed
from virtual import Analytic
from package import read,sha,quantize_model
from deep import Policy,Backbone
from fit import Score as GraphScore
from charge import Score as CellScore
from learn import Scorer
from observe import apply
from search import configure
from build import load_model
from graph import Graph
import torch

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,ROOT/path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
codex=load('agent/rewrite.py','independent_agent')
opponent=load('opponent/agent.py','local_agent')

def compiler(module,top,mode):
    # Use the independent proposal algorithm, including its no-change
    # threshold, with a shared, pre-parsed front end and common time budget.
    comp=Compiler(module,mode)
    g=comp.run()
    if not 0<g.score()[0]<=30000:return None,{}
    original=codex.size(g,top,comp.ports)
    options=[(original,g)] if mode==1 else []
    for index in ([1,2,3] if mode==1 else [mode]):
        from study import RECIPES
        if RECIPES[index]!=codex.RECIPES[index]:raise ValueError('recipe mismatch')
        h=abc(g,index)
        options.append((codex.size(h,top,comp.ports),h))
    metric,chosen=min(options,key=lambda p:codex.score(p[0]))
    trace=dict(mode=mode,original=original,selected=metric,choices=[s for s,_ in options])
    arithmetic={'add','neg','sub','le','lt','ge','gt','mul'}
    if (mode==1 and not comp.override and not arithmetic.intersection(comp.kind.values())
            and (metric[0]>.92*original[0] or metric[1]>.92*original[1])):
        return None,trace
    return chosen.verilog(top,comp.ports,mode!=3).encode(),trace

def bind(path,role,quantized=False,base=None):
    meta,weights=read(path)
    kind=meta['kind']
    if role=='prefix':
        from scan_model import Policy as Prefix
        return Prefix(path,q8=quantized)
    if role=='allocation':
        from allocation import Policy as Split
        return Split(path,q8=quantized)
    if role=='order' and kind=='coordinate-delta-v1':
        from change_axes import Change,Policy as Pivot
        return Change(Pivot(path,q8=quantized))
    if role=='order':
        from axis_model import Policy as Axis
        return Axis(path,int8=quantized)
    if role=='factor':
        from incidence import Policy as Divisor
        return Divisor(path,int8=quantized)
    if role=='value':
        from ripple import Score as Value
        return Value(path,quantized)
    if role=='predictor':
        from posterior import Score as Predictor
        return Predictor(path,quantized)
    if role=='relative' or (role=='price' and kind=='aligned-demand-v1'):
        from cohort import Score as Cohort
        result=Cohort(path,quantized)
        result.compare_all=True
        return result
    if role=='price':
        factory={'circuit-credit-v1':GraphScore,'signed-cut-charge-v1':CellScore}[kind]
        return factory(path,quantized)
    if role=='word':return Scorer(path,quantized)
    if role=='guard':return Proposer(path,int8=quantized).model
    if role=='pair':
        if kind=='conditioned-operands-v1':
            from set_policy import Policy as SetPolicy
            return SetPolicy(path,ROOT/'weights/operand-early.safetensors',base,q8=quantized)
        if kind=='conditional-rel-v1':
            return Policy(path,ROOT/'weights/paired-f17.safetensors',base,quantized=quantized)
        if kind=='operand-attention-v1':
            from operand import Policy as OperandPolicy
            return OperandPolicy(path,ROOT/'weights/paired-f17.safetensors',q8=quantized)
        if kind=='pair-rel-v1':
            from network_joint import obtain
            return obtain(('q8:' if quantized else '')+str(path))
        raise ValueError('invalid paired weights')
    raise ValueError('policy role')

class Models:
    def __init__(self,compact=None,backbone=None,extra=None):
        torch.set_num_threads(1)
        self.compact=compact
        self.backbone=backbone
        self.extra=extra
        self.cache={};self.meta={}
    def net(self,key,role,q8=False,ablation=''):
        tag=(key,role,q8,ablation)
        if tag in self.cache:return self.cache[tag]
        if key=='none':return None
        def create():
            if role=='agent':
                if not self.compact:raise ValueError('missing comparison model')
                bot=opponent.Agent(self.compact,key)
                self.meta[key]=opponent.MODELS[key]
                return bot
            if role=='guard' and key in ('fold','random','entropy','error'):return load_model(key)
            if role=='word' and key in ('uniform','random','analytic'):return None if key=='analytic' else key
            if role=='writer' and key in ('greedy','uniform'):
                from rect_policy import Policy as Writer
                return Writer(key)
            if role=='prefix' and key in ('size','cover'):return key
            if role=='allocation' and key in ('equal','active','derivative','flow'):return key
            if role=='order' and key in ('identity','first','reuse','depend','variation','density'):
                from change_axes import Change
                return Change(key)
            if role=='order' and key in ('natural','size','swap','lookahead','influence','support'):return key
            if role=='factor' and key in ('greedy','equal','lookahead'):return key
            if role=='value' and key in ('nodes','typed','virtual','blend'):return key
            if role=='price' and key in ('virtual','unit','typed'):
                return Analytic() if key=='virtual' else Typed(key=='unit')
            if role=='judge':
                if key in ('typed','virtual','nodes'):return key
                from duel import Duel
            if role=='pair' and key in ('fold','entropy','contract'):return key
            if role=='pair' and key.startswith('base:'):return ('base',self.net(key[5:],'guard',q8))
            if not key.replace('-','').isalnum():raise ValueError('model key')
            path=ROOT/'weights'/(key+'.safetensors')
            if self.extra and not path.is_file():path=Path(self.extra)/path.name
            self.meta[key]=sha(path)
            if role=='writer':
                from rect_policy import Policy as Writer
                return Writer(path,int8=q8)
            if role=='judge':return Duel(path,q8)
            if role=='pair' and read(path)[0]['kind']=='conditional-ffn-operand-v1':
                from cached_switch import Policy as ConditionalFFN
                trunk=ROOT/'weights/wide-scratch-327.safetensors'
                self.meta[trunk.stem]=sha(trunk)
                return ConditionalFFN(path,trunk,int8=q8,ablation=ablation)
            base=None
            if role=='pair' and read(path)[0].get('backbone') and ablation!='off':
                if not self.backbone:raise ValueError('missing pinned backbone')
                if ('backbone',q8) not in self.cache:
                    self.cache['backbone',q8]=Backbone(Path(self.backbone),q8)
                base=self.cache['backbone',q8]
            if ablation:
                if role=='pair' and read(path)[0]['kind']=='conditioned-operands-v1':
                    from set_policy import Policy as SetPolicy
                    return SetPolicy(path,ROOT/'weights/operand-early.safetensors',base,q8=q8,mode=ablation)
                if ablation=='mask' and role=='pair' and read(path)[0]['kind']=='operand-attention-v1':
                    from operand import Policy as OperandPolicy
                    return OperandPolicy(path,ROOT/'weights/paired-f17.safetensors',q8=q8,ablate=True)
                if ablation not in ('remove','off') or role!='pair':raise ValueError('ablation')
                return Policy(path,ROOT/'weights/paired-f17.safetensors',base,quantized=q8,
                               remove=ablation=='remove',off=ablation=='off')
            return bind(path,role,q8,base)
        self.cache[tag]=create()
        return self.cache[tag]
    def prepare(self,cfg):
        if cfg['method'] in opponent.MODELS:return {'bot':self.net(cfg['method'],'agent')}
        nets={k:self.net(cfg[k],k,cfg.get('int8',False),cfg.get('ablation','') if k=='pair' else '')
              for k in ('guard','word','price','pair','judge','predictor','value','factor','order','relative','allocation','prefix','writer') if k in cfg}
        if cfg.get('correction'):
            name=cfg['correction']
            if not name.replace('-','').isalnum():raise ValueError('correction')
            path=ROOT/'weights'/(name+'.safetensors')
            if self.extra and not path.is_file():path=Path(self.extra)/path.name
            self.meta[name]=sha(path)
            tag=('correction',name,id(nets['pair']),bool(cfg.get('int8')),bool(cfg.get('mask')),cfg.get('bypass',''))
            if tag not in self.cache:
                meta,_=read(path)
                if meta['kind'] in ('cross-scale-correction-v1','literal-displacement-v1'):
                    if meta['kind']=='literal-displacement-v1':
                        from relay import Policy as Adjustment,STEMS
                    else:
                        from arbitrate import Policy as Adjustment,STEMS
                    companion=ROOT/'weights'/(STEMS[1]+'.safetensors')
                    self.meta[STEMS[1]]=sha(companion)
                    if (cfg.get('pair')!=STEMS[2] or
                        any(self.meta[k]!=meta['sources'][k] for k in STEMS)):
                        raise ValueError('expected complete policy set')
                    option=dict(compact=companion,ablation=cfg.get('bypass',''))
                elif meta['kind']=='bounded-error-mixture-v1':
                    from repair import Policy as Adjustment
                    option=dict(hide=bool(cfg.get('mask')))
                else:
                    from triangle import Policy as Adjustment
                    option=dict(mask=bool(cfg.get('mask')))
                self.cache[tag]=Adjustment(path,nets['pair'],int8=bool(cfg.get('int8')),**option)
            nets['pair']=self.cache[tag]
        if 'forecast' in cfg:
            if not cfg.get('correction') or cfg.get('contraction')!=1 or cfg.get('lookahead'):
                raise ValueError('forecast needs a distance head and single contraction')
            from forecast import Forecast
            nets['pair']=Forecast(nets['pair'],weight=cfg['forecast'],mode=cfg.get('priority','learned'))
        if cfg.get('lookahead'):
            from endgame import Guide
            nets['pair']=Guide(nets['pair'],cfg['lookahead'])
        return nets
    def propose(self,cfg,module,top,history):
        nets=self.prepare(cfg)
        pair=nets.get('pair')
        # Report actual sparse activity rather than crediting the model
        # for proposals where no applicable subproblem was found.
        tracked=getattr(pair,'model',pair)
        before=tracked.visits.copy() if hasattr(tracked,'visits') else None
        stats_before=getattr(pair,'statistics',{}).copy()
        answer,trace=self.run(cfg,module,top,history,nets)
        if getattr(pair,'statistics',None):
            trace['guidance_stats']={k:v-stats_before.get(k,0) for k,v in pair.statistics.items()}
        if before is not None:
            routed=tracked.visits-before
            total=sum(routed.values())
            effective=math.exp(-sum(c/total*math.log(c/total) for c in routed.values())) if total else 0.
            trace['routing_stats']=dict(states=total,distinct=len(routed),effective=effective)
        return answer,trace
    def run(self,cfg,module,top,history,nets):
        kind=cfg['method']
        if kind=='compiler':return compiler(module,top,cfg['variant'])
        if kind in opponent.MODELS:
            trial=nets['bot'].request(module,history)
            try:out=opponent.emit(module,top,trial['program'])
            except (ValueError,ArithmeticError,KeyError,IndexError) as error:
                # The motif checker is exhaustive over independent leaves.
                # Only its short, structured failures can enter the next prompt.
                import re
                note=str(error)
                if re.fullmatch(r'counterexample [a-e]=[01](?:,[a-e]=[01]){0,4} wanted [01]',note):
                    trial['error']=note
                else:trial['error']='invalid synthesis program'
                return None,trial
            return out,trial
        guard=nets.get('guard')
        word=nets.get('word')
        price=nets.get('price')
        if 'relative' in nets:
            from assemble import Together
            if kind!='assemble':raise ValueError('cohort requires assembly')
            price=Together(price,nets['relative'],cfg.get('share',.45))
        pair=('contract',cfg.get('contraction',2),nets['pair']) if 'pair' in nets else None
        beam=cfg.get('beam',12)
        limit=cfg.get('limit',18)
        planner=None
        if 'prefix' in nets:
            from evolve_scan import Planner
            planner=Planner(nets['prefix'],amount=cfg.get('population',32),rounds=cfg.get('generations',3),
                limit=cfg.get('target_ns',1.66),guide=cfg.get('guide',True),sites=cfg.get('prefix_sites',8))
        if kind=='scan':
            from evolve_scan import compiler as with_scan
            from quotient import Synthesis
            from study import Plan
            if planner is None:raise ValueError('no prefix policy')
            if guard is not None:
                obj=with_scan(Synthesis,planner)(module,Plan(),guard,beam=beam,scorer=word,limit=limit)
                obj.plus=True
            else:obj=with_scan(Compiler,planner)(module,1)
            y=obj.run()
            if not planner.calls:return None,dict(error='no arithmetic site')
            z=abc(y,cfg.get('abc',1))
            return z.verilog(top,module['ports']).encode(),dict(prefix_stats=planner.stats(),graph=z.score())
        if kind=='calibrated':
            from calibrate import guided
            return guided(module,top,cfg,nets,history)
        if kind=='weave':
            from compete import weave
            return weave(module,top,guard,word,price,nets['judge'],beam=beam,limit=limit,
                         strength=cfg.get('strength',1.35),blend=cfg.get('blend',.6),penalty=cfg.get('penalty',.1),
                         cycles=cfg.get('cycles',2),abc_id=cfg.get('abc',1))
        encoding=None
        if kind=='encoding' or cfg.get('encode'):
            mode=cfg.get('encode','policy')
            if mode not in ('policy','diagram'):raise ValueError('encoder')
            encoder='diagram' if mode=='diagram' else nets['pair']
            options=dict(capacity=cfg.get('variables',8),stages=cfg.get('stages',0),
                         sites=cfg.get('code_limit',80),alternatives=cfg.get('alphabets',8),
                         beam=cfg.get('code_beam',4),limit=cfg.get('code_depth',7),growth=cfg.get('growth',1.2))
            encoding=encoder,options
        bank=None
        if 'writer' in nets:
            from rect_infer import generate as broadcast
            opts=dict(width=cfg.get('leaf_limit',8),cap=cfg.get('bank_limit',120),
                      maximum=cfg.get('max_matrices',240))
            bank=broadcast,nets['writer'],opts
            if kind=='matrix':
                initial=abc(Compiler(module,1).run(),cfg.get('input_abc',0))
                new,record=broadcast(initial,nets['writer'],**opts)
                z=abc(new,cfg.get('abc',1))
                return z.verilog(top,module['ports']).encode(),dict(sheet_stats=record,graph=z.score())
        elif kind=='sheets' or cfg.get('sheets'):
            from sheets import apply as sheet_change
            opts=dict(width=cfg.get('leaf_limit',8),cap=cfg.get('bank_limit',120),
                      requests=cfg.get('sheet_requests',64),beam=cfg.get('sheet_beam',4),
                      flexible=cfg.get('flexible',True),limit=cfg.get('sheet_limit',7))
            bank=sheet_change,pair,opts
            if kind=='sheets':
                initial=abc(Compiler(module,1).run(),cfg.get('input_abc',0))
                new,record=sheet_change(initial,pair,**opts)
                z=abc(new,cfg.get('abc',1))
                return z.verilog(top,module['ports']).encode(),dict(sheet_stats=record,graph=z.score())
        if kind=='encoding':
            from encoding import design
            start=abc(Compiler(module,1).run(),cfg.get('input_abc',0))
            new,record=design(start,encoder,**options)
            z=abc(new,cfg.get('abc',1))
            return z.verilog(top,module['ports']).encode(),dict(encoding_stats=record,graph=z.score())
        if kind=='assemble':
            if cfg.get('coding'):
                from scalar_bridge import Guard
                guard=Guard(nets['pair'],guard,coding=cfg['coding'],limit=cfg.get('guard_limit',48))
            cross=None
            if cfg.get('cross'):
                opts=dict(sites=cfg.get('cross_sites',80),beam=cfg.get('cross_beam',4),
                          borrow=cfg.get('borrow',3),limit=cfg.get('cross_limit',7),
                          single=cfg.get('single',False))
                cross=pair,opts,cfg['cross']
            if not cfg.get('windows',True):pair=None
            relaxation=None
            if cfg.get('relax'):
                relaxation=dict(steps=cfg.get('steps',36),bias=cfg.get('bias',1.6),anchor=cfg.get('anchor',True))
            allocation=None
            if 'allocation' in nets:
                if relaxation:raise ValueError('choose one sharing solver')
                allocation=dict(policy=nets['allocation'],steps=cfg.get('steps',10))
            bundles=None
            if cfg.get('bundles'):
                bundles=dict(cap=cfg.get('cuts_per_root',36),neural=cfg.get('neural_cells',True))
            proposal,trace=construct(module,top,guard,word,price,beam=beam,limit=limit,encoding=encoding,cross=cross,bank=bank,bundles=bundles,
                    relax=relaxation,allocation=allocation,planner=planner,
                    cycles=cfg.get('cycles',2),rank=cfg.get('rank',0),refresh=cfg.get('refresh',True),
                    specialized=pair,sites=cfg.get('sites',96),divisor=nets.get('factor'),
                    cover=cfg.get('cover',1),learned_cost=nets.get('value'),ordering=nets.get('order'),
                    order_width=cfg.get('variables',9),
                    intervention=cfg.get('intervention','reference'),iterations=cfg.get('iterations',3),
                    exclude={item['graph_id'] for item in history if item.get('graph_id')} if cfg.get('unique') else ())
            if cfg.get('coding'):trace['guard_stats']=guard.stats()
            return proposal,trace
        if kind=='order':
            from reorder import bind as ordered
            from quotient import Synthesis
            from study import Plan
            if guard is not None:
                host=Synthesis(module,Plan(),guard,beam=beam,scorer=word,limit=limit)
                host.plus=True
            else:host=Compiler(module,1)
            start=abc(host.run(),cfg.get('input_abc',0))
            h,stats=ordered(start,nets['order'],capacity=cfg.get('variables',9),stages=cfg.get('stages',0),
                            growth=cfg.get('growth',1.2),limit=cfg.get('sites',96))
            z=abc(h,cfg.get('abc',1))
            return z.verilog(top,module['ports']).encode(),dict(stats=stats,graph=z.score())
        if kind=='factor':
            from recompose import synthesize
            from quotient import Synthesis
            from study import Plan
            if guard is not None:
                host=Synthesis(module,Plan(),guard,beam=beam,scorer=word,limit=limit)
                host.plus=True
            else:host=Compiler(module,1)
            start=abc(host.run(),cfg.get('input_abc',0))
            h,stats=synthesize(start,nets['factor'],cover_mode=cfg.get('cover',0),
                         variables=cfg.get('variables',10),cap=cfg.get('cap',12))
            z=abc(h,cfg.get('abc',1))
            return z.verilog(top,module['ports']).encode(),dict(stats=stats,graph=z.score())
        if kind=='intervention':
            from guided_change import apply as intervention
            start=abc(Compiler(module,1).run(),cfg.get('input_abc',1))
            stats=[];edits=[]
            rounds=cfg.get('rounds',1)
            if not 1<=rounds<=3:raise ValueError('rounds')
            for i in range(rounds):
                out,step,items=intervention(start,pair,nets['value'],amount=cfg.get('sites',128),
                        beam=cfg.get('beam',6),depth=cfg.get('depth',3),limit=cfg.get('limit',7),
                        alpha=cfg.get('alpha',.6),margin=cfg.get('margin',.14))
                stats.append(step);edits.append(items)
                start=out
                if not items:break
            z=abc(start,cfg.get('abc',1))
            return z.verilog(top,module['ports']).encode(),dict(stats=stats,edits=edits,graph=z.score())
        if kind=='retrieve':
            from retrieve import apply as wider
            start=abc(Compiler(module,1).run(),cfg.get('input_abc',1))
            out,stats,edits=wider(start,pair,kind=cfg.get('retrieval','active'),
                count=cfg.get('count',3),sites=cfg.get('sites',80),iterations=cfg.get('iterations',3),
                beam=cfg.get('beam',4),limit=cfg.get('limit',7),scorer=price)
            z=abc(out,cfg.get('abc',1))
            return z.verilog(top,module['ports']).encode(),dict(stats=stats,edits=edits,graph=z.score())
        if kind=='relation':
            start=abc(Compiler(module,1).run(),1)
            out,stats,edits=apply(start,pair,amount=cfg.get('sites',96),samples=cfg.get('samples',192),
                    iterations=cfg.get('iterations',3),beam=cfg.get('beam',4),limit=cfg.get('limit',7),
                    relation=cfg.get('relation','joint'),feedback=cfg.get('feedback','counterexample'),
                    novelty=cfg.get('novelty','plain'))
            z=abc(out,cfg.get('abc',1))
            return z.verilog(top,module['ports']).encode(),dict(stats=stats,edits=edits,graph=z.score())
        return generate(module,top,guard,approach=kind,scorer=word,prices=price,
                blend=cfg.get('blend',.65),discover=cfg.get('discover',0),beam=beam,limit=limit,
                abc_id=cfg.get('abc',1),radix=cfg.get('radix'))
