from rewrite import *
import argparse,tempfile,sys
p=argparse.ArgumentParser()
p.add_argument('dev',type=Path)
p.add_argument('out',type=Path)
p.add_argument('model')
p.add_argument('tops',nargs='+')
p.add_argument('--beam',type=int,default=3)
p.add_argument('--scope',type=int,default=6)
p.add_argument('--limit',type=int,default=280)
p.add_argument('--depth',type=int,default=2)
p.add_argument('--retries',type=int,default=2)
p.add_argument('--passes',type=int,default=1)
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
net=load_model(a.model) if a.model!='none' else None
for name in a.tops:
    with tempfile.TemporaryDirectory() as td:
        g=compile_graph(a.dev/(name+'.v'),name,Path(td))
    for k in range(a.passes):
        g,r=one_pass(g,net,beam=a.beam,scope=a.scope,limit=a.limit,depth=a.depth,retries=a.retries,seed=233+k)
        print(name,k,json.dumps(r),flush=True)
        (a.out/f'{name}_{k}.json').write_text(json.dumps(r))
        (a.out/f'{name}_{k}.v').write_text(g.emit())
