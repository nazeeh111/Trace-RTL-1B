"""Policies for the common transfer interface.

Only the parent verification host sees source RTL, proof workspaces and
baseline implementation. The branch and slot determine the constructor.
"""
from pathlib import Path
from handoff import serialize,receive,boundary
import base64
from contextlib import nullcontext
from dataclasses import dataclass,replace,asdict
import json,sys,subprocess
HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
sys.path.insert(0,str(STUDY/'holdout'))
sys.path.insert(0,str(HERE))
from continuation import activate,experiment,identity
import panel
from panel import (Programs,read,check,digest,match,models,resynthesis,methods,paths,
             patch,torch,encode,raw,aiger_adapter,bounded,cpu,PROPOSAL_CPU,pretty,argparse)
import competitors
from wirebench import fill,checked_binary,tool


@dataclass(frozen=True)
class Branch:
    previous:str=''
    command:tuple=()
    word:tuple=()
    control:str=''
    expert:str=''
    rank:str=''
    width:int=64
    influence:int=0
    scale:float=1.
    shift:bool=False
    seeds:tuple=(5131,6901,9539)


def internal():
    arms={'abc_direct':Branch(command=competitors.CLASSICAL),
          'abc_partition':Branch(command=competitors.NARROW)}
    for k in ('respond','strongword','smallresponse','blindresponse','rankresponse',
              'parentresponse','flipresponse','fastresponse','searchresponse','nolearn',
              'strongsearch','compiler','structural','classic','fixed','compact',
              'unchanged','int8v2','q25','q35','editor','whole','direct','fixedword',
              'compactword','localanalytic','breadth','sweeppair','int8','trace'):
        arms[k]=Branch(previous=k)
    for name in ('learned','hand','nearest','wide','scramble'):
        arms['control_'+name]=Branch(control=name)
    for name in ('policy','joint_adapt','basis_first','hardware','blend','linear','kernel',
                 'scramble_adapt','joint','fixed','prior','cover','per_width','shuffle',
                 'policy_adapt'):
        arms['word_'+name]=Branch(word=('panel',name))
    for name in ('portfolio_set','portfolio_price','portfolio_width','portfolio_shuffle',
                 'portfolio_unary','portfolio_individual','actor','mirror','shuffled','analytic',
                 'grid','standard','linear_roots','structural'):
        arms['group_'+name]=Branch(word=('grouped',name))
    for name in ('delayed','myopic','shuffle','cold','direct','means','structural','price',
                 'fixed_delayed','fixed_myopic'):
        arms['delay_'+name]=Branch(word=('delayed',name))
    full=Branch(previous='respond',expert='full87',rank='joint',influence=16)
    arms.update(sparse4=full,sparse4_only=replace(full,rank='',influence=0),
         sparse4_blind=replace(full,previous='blindresponse'),
         sparse4_previous=replace(full,expert=''),
         sparse4_scramble=replace(full,expert='scr87'),
         sparse4_imitate=replace(full,expert='sft87'),
         sparse4_counter=replace(full,expert='cex87'),
         sparse4_mapping=replace(full,expert='imp87'),
         sparse4_shift=replace(full,shift=True),sparse4_off=replace(full,scale=0.),
         sparse4_linear=replace(full,rank='linear'),
         sparse4_bag=replace(full,rank='bag'),sparse4_random=replace(full,rank='shuffled'),
         sparse4_default=replace(full,rank='default'),sparse4_cuts=replace(full,rank='cut4'),
         sparse4_only_cuts=replace(full,rank='cut4',expert='',influence=0),
         sparse4_only_net=replace(full,expert='',influence=0))
    return arms


def body(path):
    check(path.is_file() and not path.is_symlink(),'missing frozen artifact')
    return digest(path.read_bytes())


def short(module):
    ni,no=[sum(len(v['bits']) for v in module['ports'].values() if v['direction']==k)
           for k in ('input','output')]
    return 2<=ni<=8 and 1<=no<=16


def public(v):return json.loads(encode(v))


class System:
    def __init__(self,a,arms):
        self.debug=bool(getattr(a,'debug',False))
        self.spec={}
        self.tools={}
        self.stores={}
        self.checks={}
        self.labels={}
        self.abc=None
        self.cache=None
        self.branches=arms
        required={spec.previous for spec in arms.values() if spec.previous}
        self.parent=Programs(a,sorted(required))
        self.original=read(panel.PLAN)
        for k in required:
            check(encode(self.original[k])==encode(self.parent.plans[k]),'previous recipe changed '+k)
        for k,spec in arms.items():
            self.labels[k]=self.information(k,spec,a)
        self.meta=dict(self.parent.meta,interventions=self.labels)
        self.ready=False

    def information(self,k,v,a):
        data=dict(decisions=asdict(v))
        check(int(bool(v.command))+int(bool(v.previous or v.word or v.control))==1,
            'ambiguous branch')
        if v.command:
            check(len(v.command)==3 and a.abc is not None,'ABC required')
            self.abc=a.abc
            if not self.tools:self.tools=tool(self.abc)
            data.update(synthesis=self.tools,recipes=competitors.config())
        if v.rank or v.expert:
            check(v.previous and (v.rank or not v.influence),'missing proposal host')
            cfg={}
            graph=[]
            if v.rank:
                method=v.rank
                if v.rank in ('joint','point','shuffled','bag','linear'):
                    method='network'
                    graph=[a.critic/f'{v.rank}-{seed}.int8.safetensors' for seed in v.seeds]
                cfg=dict(method=method,width=v.width,root=v.influence)
            idx=a.extensions/v.expert/'index.json' if v.expert else None
            spec=experiment(index=idx,graph=graph,config=cfg,scale=v.scale,shift=v.shift)
            self.spec[k]=spec
            data.update(post_training={j:x for j,x in spec.items() if j not in ('index','graphs')},
                        continuation=identity(spec))
        for kind in (('control',) if v.control else ())+((v.word[0],) if v.word else ()):
            if kind not in self.stores:
                location,f={'panel':(a.panel_weights,'manifest.json'),
                     'control':(STUDY/'choicecontrol/results','lock.json'),
                     **{i:(STUDY/'intervals'/('writer-'+i),'writer.json')
                         for i in ('grouped','delayed')}}[kind]
                self.stores[kind]=(location.resolve(),f)
                self.checks[kind]=body(location/f)
            data[kind]=self.checks[kind]
        return public(data)

    def seal(self,engine):
        check(not self.ready and type(engine) is str and len(engine)==64,'registration')
        self.plans={}
        for k,b in self.branches.items():
            if b.previous:options=self.parent.plans[b.previous]
            else:options=[dict(method='independent',slot=j) for j in range(3)]
            self.plans[k]=[dict(x,trial=k,transfer=engine,extension=self.labels[k]) for x in options]
        self.ready=True
        return public(self.plans)

    def verify(self,cfg,j=None):
        k=cfg['trial']
        check(self.ready and k in self.plans,'unregistered method')
        if j is None:j=[encode(x) for x in self.plans[k]].index(encode(cfg))
        check(0<=j<3 and encode(self.plans[k][j])==encode(cfg),'unregistered proposal')
        return k,self.branches[k],j

    def prepare(self,cfg):
        k,b,j=self.verify(cfg)
        if b.previous:return self.parent.prepare(self.parent.plans[b.previous][j])

    def invoke(self,kind,mode,top,module,history):
        base,f=self.stores[kind]
        check(body(base/f)==self.checks[kind],'different constructor')
        data=dict(store=str(base),weights=self.checks[kind],module=module,top=top,kind=kind,
                  mode=mode,history=history)
        child=subprocess.run([sys.executable,str(HERE/'craft.py')],input=serialize(data),
                             capture_output=True,timeout=3600)
        if self.debug and child.returncode:sys.stderr.buffer.write(child.stderr[-4096:])
        check(child.returncode==0,'constructor process failed')
        group=json.loads(child.stdout)
        check(1<=len(group)<=3 and all(set(z)=={'trace','rtl'} and
              z['trace']['stats']['weight']==self.checks[kind] for z in group),'wrong constructor results')
        return group


    def custom(self,k,kind,mode,top,module,history):
        index=len(history)
        keyed=digest(raw([k,kind,mode,top,module,boundary(module),self.checks[kind]]))
        if mode.endswith('_adapt'):
            seen=[{key:v for key,v in r.items() if key in ('program','area','slack')} for r in history]
            group=self.invoke(kind,mode,top,module,seen)
            check(len(group)==1,'adaptive budget')
            answer=group[0]
        else:
            # A complete static batch is paid for in slot one. Never
            # condition a recomputation on later evidence after recovery.
            if index==0 or not self.cache or self.cache[0]!=keyed:
                self.cache=(keyed,self.invoke(kind,mode,top,module,[]))
            group=self.cache[1]
            if index==2:self.cache=None
            if group[0]['trace'].get('error') and not group[0]['rtl']:
                check(len(group)==1,'partial fallback')
                answer=group[0]
            elif index>=len(group):return None,dict(error='no further proposals')
            else:answer=group[index]
        trace=answer['trace']
        data=answer['rtl']
        return (base64.b64decode(data,validate=True) if data else None),trace

    def propose(self,cfg,module,top,history):
        k,b,j=self.verify(cfg,len(history))
        fixed,n=fill(module)
        check(module['ports']==fixed['ports'],'changed boundary')
        def result(y,t,route):
            return y,dict(t,dispatch=route,x_slots=n,method_id=digest(raw(self.labels[k])))
        if b.command:
            binary=checked_binary(self.abc,self.tools)
            return result(*competitors.emit(fixed,top,b.command[j],binary),'abc')
        if b.control and short(fixed):
            y,t=self.custom(k,'control',b.control,top,fixed,history)
            if not b.previous or t.get('error')!='trivial control':
                return result(y,t,'control')
        elif b.word:
            y,t=self.custom(k,*b.word,top,fixed,history)
            if not b.previous or t.get('error') not in ('no complete word','unsupported carry shape'):
                return result(y,t,b.word[0])
        if not b.previous:return result(None,dict(error='outside supported dimensions'),'outside')
        context=activate(self.spec[k],self.debug) if k in self.spec else nullcontext()
        item=self.parent.plans[b.previous][j]
        with context:
            y,t=Programs.propose.__wrapped__(self.parent,item,fixed,top,history)
        return result(y,t,b.previous)


System.propose=bounded.guard(System.propose,cpu,PROPOSAL_CPU)

