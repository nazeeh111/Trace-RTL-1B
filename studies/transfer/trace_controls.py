"""Test the effect of learning the function at an internal logic boundary.

In this experiment a model changes the function, not just the order in
which sites are visited. The previous policies always use their original
control constructor. The completion cohort shares the site selector.
"""
from flights import (Flights,roster as earlier,Branch,replace,asdict,public,body,serialize,
          check,sys,json,raw,digest,subprocess,HERE,STUDY)

OPTIONS=('learned','shuffled','compact','replicate','smooth','nearest','exhaustive')
NAME='completion_'
ROOT=STUDY/'choicecontrol/completion/deploy'


def roster():
    bank=earlier()
    for arm in OPTIONS:
        bank[NAME+arm]=Branch(control='word_'+arm)
        bank['assembled_'+NAME+arm]=replace(bank['assembled_posterior_routed'],control='word_'+arm)
    return bank


class Systems(Flights):
    def information(self,k,v,a):
        if not v.control.startswith('word_'):return super().information(k,v,a)
        check(v.control[5:] in OPTIONS,'unknown target policy')
        parent=super().information(k,v,a)
        self.checks['completion']=body(ROOT/'lock.json')
        self.stores['completion']=(ROOT,'lock.json')
        return public(dict(parent,completion=self.checks['completion']))

    def custom(self,k,kind,mode,top,module,history):
        if kind=='control' and mode.startswith('word_'):kind='completion'
        return super().custom(k,kind,mode,top,module,history)

    def invoke(self,kind,mode,top,module,history):
        if kind!='completion':return super().invoke(kind,mode,top,module,history)
        expected=self.checks[kind]
        check(not history and body(ROOT/'lock.json')==expected,'invalid completion request')
        msg=dict(mode=mode,module=module,top=top,weights=expected)
        child=subprocess.run([sys.executable,str(HERE/'complete_worker.py')],input=serialize(msg),
                 capture_output=True,timeout=3600)
        if self.debug and child.returncode:sys.stderr.buffer.write(child.stderr[-4096:])
        check(child.returncode==0,'completion worker failed')
        group=json.loads(child.stdout)
        check(type(group) is list and 1<=len(group)<=3 and all(set(z)=={'trace','rtl'} and
              z['trace']['stats']['weight']==expected for z in group),'invalid completion result')
        return group
