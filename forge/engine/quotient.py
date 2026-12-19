"""Shared-control decoding on real word boundaries and latent carries."""
import sys
from pathlib import Path
from predicate import ROOT
from broadcast import Broadcast
from lanes import Window
sys.path.append(str(ROOT/'lift'))
from decoder import Task,search,verify
from cells import execute

def load_scorer(path):
    if path in ('random','uniform'):return path
    if path=='analytic':return None
    from learn import Scorer
    return Scorer(path[3:],True) if str(path).startswith('q8:') else Scorer(path)

class Synthesis(Broadcast):
    """Use a learned cost-to-go for shared programs, with optional gate-level search."""
    def __init__(self,*args,scorer=None,limit=16,additional=False,weight=1.55,**kw):
        super().__init__(*args,**kw)
        self.g.quotient=self.synthesize
        self.g.additional=additional
        self.scorer=scorer;self.limit=limit;self.weight=weight
        self.g.pathlog=[]

    def synthesize(self,window):
        g=self.g
        if g.hist['quotient_nodes']>=800:return
        if not 1<=window.d<=5 or len(window.patterns)<2:return
        terms,cols=Window.columns(window,False)
        atoms=[];rows=[]
        for (typ,j),v in zip(terms,cols):
            if typ=='scalar':continue
            columns=window.buses[j] if typ=='wire' else j
            atoms.append(columns);rows.append(v&window.one)
        if not atoms:return
        task=Task(tuple(rows),window.one,tuple(window.patterns))
        result=search(task,self.scorer,limit=self.limit,weight=self.weight,ceiling=137,seed=g.seed)
        g.hist['quotient_queries']+=1
        g.hist['quotient_nodes']+=result['expanded']
        g.hist['quotient_success']+=int(result['cost'] is not None)
        trace=dict(inputs=rows,width=window.n,mask=window.one,targets=window.patterns,**result)
        g.pathlog.append(trace)
        if result['plan'] is None:return
        verify(task,result['plan'])
        answers=[execute(g,result['plan'],len(task.targets),a,window.signal) for a in zip(*atoms)]
        window.trace=trace
        yield answers,len(result['plan'][1])

if __name__=='__main__':
    from study import Plan,abc,argparse,json,load_model,cpu
    from radix import lower
    from screen import diagnostic
    from hashlib import sha256
    from torch import set_num_threads
    set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument('dev',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('tops',nargs='+')
    p.add_argument('--models',nargs=2,action='append',required=True)
    p.add_argument('--guard',default='none')
    p.add_argument('--limit',type=int,default=20)
    p.add_argument('--beam',type=int,default=20)
    p.add_argument('--radix',type=int,default=1)
    p.add_argument('--abc',type=int,default=1)
    p.add_argument('--plus',action='store_true')
    p.add_argument('--additional',action='store_true')
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    guard=None if args.guard=='none' else load_model(args.guard)
    for top in args.tops:
        source=(args.dev/(top+'.v')).read_bytes()
        mod=json.loads((args.dev/(top+'.json')).read_text())['modules'][top]
        seen={}
        generated=[]
        for name,path in args.models:
            t=cpu()
            e=Synthesis(mod,Plan(),guard,beam=args.beam,scorer=load_scorer(path) if path!='none' else None,
                        limit=args.limit,additional=args.additional)
            e.plus=args.plus
            if path=='none':e.g.quotient=None
            g=e.run()
            if args.radix:g,n=lower(g,args.radix)
            h=abc(g,args.abc)
            data=h.verilog(top,e.ports).encode()
            key=sha256(data).hexdigest()
            rec=dict(top=top,model=name,limit=args.limit,beam=args.beam,plus=args.plus,abc=args.abc,
                     radix=args.radix,stats=dict(e.g.hist),paths=e.g.pathlog,trials=e.trials,sha=key,cpu=cpu()-t)
            print('generated',name,top,round(rec['cpu'],2),key[:9],dict(gates=h.score(),paths=len(e.g.pathlog),
                  chosen=rec['stats'].get('macro_words',0),lanes=rec['stats'].get('lane_programs',0)),flush=True)
            dest=args.out/f'{top}-{name}.v'
            dest.write_bytes(data)
            dest.with_suffix('.json').write_text(json.dumps(rec,indent=2)+'\n')
            generated.append((name,key,dest,rec))
        for name,key,dest,rec in generated:
            if key not in seen:seen[key]=(name,diagnostic(source,dest.read_bytes(),top,formal=True))
            first,obs=seen[key]
            rec['implementation']=obs
            dest.with_suffix('.json').write_text(json.dumps(rec,indent=2)+'\n')
            print('mapped',name,top,first,obs.get('area'),obs.get('slack'),obs.get('ok'),flush=True)
