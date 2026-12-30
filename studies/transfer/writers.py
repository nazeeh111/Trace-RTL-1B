"""Attach a frozen program writer to the transfer harness.

The first output is the result of a single greedy rollout. It is kept
separate even when it is empty and later sampling succeeds. Search is
blind to the outcome of that first output. All three opportunities are
accounted for, including failed constructions, duplicates and abstention.
"""
from contest import (System,Branch,replace,asdict,public,body,serialize,check,sys,
           json,raw,digest,boundary,base64,subprocess,HERE,Path,internal)
sys.path.insert(0,str(HERE.parent))
from foundry.registry import Writer,catalogue


def roster():
    arms=internal()
    for key in catalogue():
        arms['cell_'+key]=Branch(word=('writer',key))
    # The word and controller subgraphs have disjoint arity guards.
    # These interventions share an identical machine on every other task.
    root=arms['sparse4']
    for name in ('policy','hardware','joint_adapt','scramble_adapt','basis_first','kernel','linear'):
        arms['assembled_'+name]=replace(root,word=('panel',name),control='learned')
    for method in ('posterior_routed','posterior_mapped','imitation_routed','classical_routed',
                   'direct_routed','posterior_scale','predecessor_routed','posterior_shuffle'):
        arms['assembled_'+method]=replace(root,word=('writer',method),control='learned')
    arms['assembled_hand']=replace(root,word=('panel','hardware'),control='hand')
    arms['assembled_wide']=replace(root,word=('panel','hardware'),control='wide')
    arms['assembled_delayed']=replace(root,word=('delayed','delayed'),control='learned')
    arms['assembled_grouped']=replace(root,word=('grouped','actor'),control='learned')
    arms['assembled_conventional']=replace(arms['strongsearch'],word=('panel','hardware'),control='wide')
    return arms


class Writers(System):
    def __init__(self,a,arms):
        self.files={}
        self.decoders=catalogue()
        super().__init__(a,arms)

    def information(self,k,v,a):
        if not v.word or v.word[0]!='writer':return super().information(k,v,a)
        mode=v.word[1]
        cfg=self.decoders[mode]
        check(not v.command and a.material is not None,'unexpected writer operator')
        base=super().information(k,replace(v,word=()),a) if v.previous or v.control else {}
        files={}
        for key,path in (('store',cfg.model),('estimate',cfg.estimate)):
            if not path:continue
            p=a.material/path
            check(p.resolve().is_relative_to(a.material.resolve()),'bad relative path')
            files[key]=(p,body(p))
        self.files[mode]=files
        return public(dict(base,decisions=asdict(v),decoder=asdict(cfg),
               measurements={key:v for key,(_,v) in files.items()}))

    def generate(self,mode,module,top):
        files=self.files[mode]
        recipe=self.decoders[mode]
        for f,h in files.values():check(body(f)==h,'changed writer weights')
        policy=asdict(recipe)
        del policy['model'],policy['estimate']
        policy.update(estimation=files['estimate'][1] if recipe.estimate else '')
        data=dict(kind='writer',top=top,module=module,policy=policy,weights=files['store'][1],
                **{k:str(path) for k,(path,h) in files.items()})
        child=subprocess.run([sys.executable,str(HERE/'movement.py')],input=serialize(data),
                             capture_output=True,timeout=3600)
        if self.debug and child.returncode:sys.stderr.buffer.write(child.stderr[-4096:])
        check(child.returncode==0,'writer failed')
        group=json.loads(child.stdout)
        check(isinstance(group,list) and len(group) in (1,3)
              and all(set(x)=={'trace','rtl'} and
             x['trace']['stats']['weight']==data['weights'] for x in group),'writer output')
        return group

    def invoke(self,kind,mode,top,module,history):
        if kind=='control':return super().invoke(kind,mode,top,module,history)
        base,f=self.stores[kind]
        check(body(base/f)==self.checks[kind],'different constructor')
        data=dict(store=str(base),weights=self.checks[kind],module=module,top=top,kind=kind,
                  mode=mode,history=history)
        child=subprocess.run([sys.executable,str(HERE/'movement.py')],input=serialize(data),
                             capture_output=True,timeout=3600)
        if self.debug and child.returncode:sys.stderr.buffer.write(child.stderr[-4096:])
        check(child.returncode==0,'constructor process failed')
        group=json.loads(child.stdout)
        check(1<=len(group)<=3 and all(set(z)=={'trace','rtl'} and
              z['trace']['stats']['weight']==self.checks[kind] for z in group),'wrong constructor results')
        return group


    def custom(self,k,kind,mode,top,module,history):
        if kind!='writer':return super().custom(k,kind,mode,top,module,history)
        addr=digest(raw([self.labels[k],k,kind,mode,top,module,boundary(module)]))
        i=len(history)
        if i==0 or not self.cache or self.cache[0]!=addr:
            self.cache=(addr,self.generate(mode,module,top))
        group=self.cache[1]
        if i==2:self.cache=None
        if len(group)==1:
            t=group[0]['trace']
            check(t.get('error') in ('no complete word','unsupported word shape') and not group[0]['rtl'],
                  'unrecognized abstention')
            return None,dict(t,error='no complete word')
        z=group[i]
        return (base64.b64decode(z['rtl'],validate=True) if z['rtl'] else None),z['trace']
