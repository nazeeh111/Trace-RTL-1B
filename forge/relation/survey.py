"""Window inventory on development circuits. No training here."""
from windows import *
from specification import finish
from pathlib import Path
from compiler import Compiler
from study import abc
import argparse,json,time

def build(f,top,recipe):
    mod=json.loads((f/(top+'.json')).read_text())['modules'][top]
    return abc(Compiler(mod,1).run(),recipe).prune()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    p.add_argument('tops',nargs='+')
    for name,default in [('limit',256),('cap',8),('depth',3),('abc',1)]:
        p.add_argument('--'+name,type=int,default=default)
    args=p.parse_args()
    for top in args.tops:
        t=time.process_time()
        try:
            g=build(args.directory,top,args.abc)
            data=Enumerate(g).proposals(args.limit,args.depth,args.cap)
            stats=Counter()
            for task,sites in data:
                stats['functions']+=1
                stats['occurrences']+=len(sites)
                cat='exact' if task.exact() else 'independent' if task.cartesian() else 'joint'
                stats[cat]+=1
                if not finish(task.inputs,task):stats[cat+'_hard']+=1
            print(top,g.score(),dict(stats),'cpu',round(time.process_time()-t,2),flush=True)
        except (ValueError,KeyError) as e:
            print(top,str(e)[:140],flush=True)

