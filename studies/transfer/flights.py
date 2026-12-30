"""Matched design and intervention arms for arithmetic and movement."""
from writers import (Writers,roster as previous,Branch,replace,asdict,public,body,serialize,
                   check,sys,json,raw,digest,subprocess,HERE,Path)
from fusion_plan import Options,assumptions
from continuation import identity,experiment
STUDY=HERE.parent


def recipes():
    full=Options()
    plans={'junction':full}
    for arm in ('graph','independent','cut','unchanged','teacher','implementation','counter',
                'shuffle','off'):
        plans['junction_'+arm]=replace(full,rewrite=arm)
    for scheme in ('pass','inject','separate','reverse'):
        plans['junction_'+scheme]=replace(full,movement=scheme)
    for tag in ('symbolic','size','short'):
        plans['junction_'+tag]=replace(full,compare=tag)
    plans['junction_library']=replace(full,rewrite='off',source='library',limit=12)
    plans['junction_classic']=replace(full,rewrite='independent',source='library',compare='symbolic')
    plans['junction_retrieval']=replace(full,rewrite='independent',source='library')
    plans['junction_beam']=replace(full,rewrite='off',limit=12)
    return plans


def roster():
    all_arms=previous()
    for key in recipes():
        # Only the word dispatcher differs. The rest of the policy is shared.
        all_arms[key]=replace(all_arms['sparse4'],word=('writer',key),control='learned')
    return all_arms


def header(root,policy):
    def sources(root,mode):
        which={'unchanged':'','teacher':'sft87','counter':'cex87',
               'implementation':'imp87','shuffle':'scr87'}.get(mode,'full87')
        learned=mode not in ('independent','graph')
        price='cut4' if mode in ('cut','independent') else 'network'
        inputs=[root/'forest/crit85'/f'joint-{seed}.int8.safetensors' for seed in (5131,6901,9539)]
        return None,experiment(index=root/'outcomes'/which/'index.json' if learned and which else None,
              graph=inputs if price=='network' else [],
              config=dict(method=price,width=64,root=16 if learned else 0))
    data,paths,_=assumptions(root,policy,sources,identity,STUDY,digest)
    for key,path in paths.items():check(body(path)==data['hashes'][key],'invalid weight')
    return data


class Flights(Writers):
    def __init__(self,a,arms):
        self.material=a.material
        self.joint=recipes()
        self.tags={}
        super().__init__(a,arms)

    def information(self,k,v,a):
        if not v.word or v.word[0]!='writer' or v.word[1] not in self.joint:
            return super().information(k,v,a)
        mode=v.word[1]
        parent=super().information(k,replace(v,word=()),a)
        definition=header(a.material,self.joint[mode])
        self.tags[mode]=digest(raw(definition))
        check(a.parts.resolve()==(a.material/'liveness/common56/policy').resolve() and
              a.extensions.resolve()==(a.material/'outcomes').resolve() and
              a.critic.resolve()==(a.material/'forest/crit85').resolve(),'incorrect auxiliary corpus')
        return public(dict(parent,decisions=asdict(v),cell=definition,cell_identity=self.tags[mode]))

    def generate(self,mode,module,top):
        if mode not in self.joint:return super().generate(mode,module,top)
        data=dict(kind='junction',top=top,module=module,policy=asdict(self.joint[mode]),
              weights=self.tags[mode],store=str(self.material.resolve()))
        child=subprocess.run([sys.executable,str(HERE/'flight.py')],input=serialize(data),
                  capture_output=True,timeout=3600)
        if self.debug and child.returncode:sys.stderr.buffer.write(child.stderr[-4096:])
        check(child.returncode==0,'arithmetic junction worker failed')
        group=json.loads(child.stdout)
        check(type(group) is list and len(group) in (1,3) and
              all(set(item)=={'trace','rtl'} and item['trace']['stats']['weight']==self.tags[mode]
                  for item in group),'unrecognized junction output')
        return group

