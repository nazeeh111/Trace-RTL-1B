"""Development ablations for identical grammar, switch grouping and ABC choice."""
from study import *
from fusion import Fusion
from radix import lower
from hashlib import sha256
sys.path.append(str(ROOT))
from screen import diagnostic

def main(args):
    args.out.mkdir(parents=True,exist_ok=True)
    if args.broadcast:
        from broadcast import Broadcast
        engine=Broadcast
    else:engine=Fusion
    backbone=None
    if args.backbone:
        sys.path.insert(0,str(ROOT/'pairs'))
        from bind import Conditional,Backbone,normalize,condition_data,torch
        torch.set_num_threads(1)
        t=cpu()
        backbone=Backbone(args.backbone,args.q8)
        print('loaded backbone',round(cpu()-t,3),flush=True)
    for top in args.tops:
        mod=json.loads((args.dev/(top+'.json')).read_text())['modules'][top]
        source=(args.dev/(top+'.v')).read_bytes()
        seen={}
        if backbone is not None:
            t=cpu()
            ctx=condition_data(normalize(source,top),backbone)
            print('encoded',top,round(cpu()-t,3),flush=True)
        for name,path in args.models:
            hp=path if path in ('none','analytic','random','error','fold','compact:fold','entropy') else sha256(Path(path).read_bytes()).hexdigest()
            if name.startswith('adapt-'):
                net=Conditional(path).bind(ctx,remove=name.endswith('-remove'),disable=name.endswith('-off'),q8=args.q8)
            else:net=None if path in ('none','analytic') else load_model(path)
            t=cpu()
            e=engine(mod,Plan(),net,beam=args.beam)
            e.plus=args.plus
            e.split=not args.no_split
            e.templates=path=='analytic'
            h=e.run()
            if args.radix:h,n=lower(h,args.radix)
            else:n=0
            z=abc(h,args.abc)
            candidate=z.verilog(top,e.ports).encode()
            key=sha256(candidate).hexdigest()
            row=dict(top=top,label=name,model=hp,beam=args.beam,plus=args.plus,broadcast=args.broadcast,split=not args.no_split,radix=args.radix,abc=args.abc,
                     sha=key,metrics=dict(e.g.hist),switches=n,cpu=round(cpu()-t,4),programs=e.trials)
            (args.out/(top+'-'+name+'.v')).write_bytes(candidate)
            if key not in seen:
                seen[key]=(name,diagnostic(source,candidate,top,formal=True))
            first,obs=seen[key]
            row['implementation']=obs;row['first']=first
            print(name,top,first,round(row['cpu'],2),obs.get('area'),obs.get('slack'),obs.get('ok'),flush=True)
            (args.out/(top+'-'+name+'.json')).write_text(json.dumps(row,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dev',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('tops',nargs='+')
    p.add_argument('--models',nargs=2,action='append',required=True)
    p.add_argument('--beam',type=int,default=20)
    p.add_argument('--radix',type=int,default=1)
    p.add_argument('--abc',type=int,default=1)
    p.add_argument('--plus',action='store_true')
    p.add_argument('--broadcast',action='store_true')
    p.add_argument('--no-split',action='store_true')
    p.add_argument('--backbone',type=Path)
    p.add_argument('--q8',action='store_true')
    main(p.parse_args())
