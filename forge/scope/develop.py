"""Compare observable resubstitution policies before mapping and after ABC."""
from observable import *
import argparse,json,hashlib,torch
sys.path.extend([str(ROOT),str(ROOT/'choice')])
from mix import build,extract
from fit import Score
from quotient import load_scorer,Synthesis
from study import abc,Plan,Datapath,cpu
from screen import diagnostic
from compiler import Compiler

def generate(m,mode,guard,word,credit):
    if mode=='compiler':return Compiler(m,1).run()
    if mode=='simple':return Datapath(m,Plan()).run()
    if mode=='word':
        e=Synthesis(m,Plan(),guard,beam=12,scorer=word,limit=18)
        e.plus=True
        return e.run()
    arena,_,_=build(m,guard,word,credit)
    try:return extract(arena,'flow','typed' if mode=='typed' else .65)[0]
    finally:arena.close()

def main(args):
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    guard=load_model(args.guard) if args.guard else None
    word=load_scorer(args.word)
    scorer=Score(args.credit) if args.credit else None
    arms=[]
    for label,kind in args.models:
        net=load_model(kind) if kind not in ('none','skip') else None
        arms.append((label,kind,net))
    for top in args.tops:
        source=(args.dev/(top+'.v')).read_bytes()
        m=json.loads((args.dev/(top+'.json')).read_text())['modules'][top]
        t=cpu()
        z=generate(m,args.mode,guard,word,scorer)
        if args.before:z=abc(z,args.before)
        elapsed=cpu()-t
        print(top,'start',z.score(),'cpu',round(elapsed,2),flush=True)
        results=[];cache={}
        for label,kind,model in arms:
            h=z
            t=cpu()
            stats=[]
            if kind!='skip':
                for i in range(args.passes):
                    sweep=Sweep(h,model,seed=421+i,amount=args.amount,beam=args.beam,
                         credit=scorer if args.pricing else None,rounds=args.rounds,depth=args.depth,
                         use_feedback=label!='no-feedback')
                    h,r,trace=sweep.run()
                    stats.append(dict(counters=r,trace=trace,graph=h.score()))
                    if not r['patches']:break
            g=abc(h,args.after)
            rtl=g.verilog(top,m['ports']).encode()
            path=args.out/(top+'-'+label+'.v')
            path.write_bytes(rtl)
            sha=hashlib.sha256(rtl).hexdigest()
            rec=dict(top=top,arm=label,initial=z.score(),graph=h.score(),score=g.score(),digest=sha,
                     analysis=stats,compiler_cpu=elapsed,rewrite_cpu=cpu()-t)
            print('proposal',top,label,h.score(),g.score(),round(rec['rewrite_cpu'],2),sha[:9],
                [v['counters'] for v in stats],flush=True)
            if not args.dry:
                if sha not in cache:cache[sha]=diagnostic(source,rtl,top,formal=True)
                rec['measurement']=obs=cache[sha]
                print('mapped',top,label,obs.get('area'),obs.get('slack'),obs.get('ok'),flush=True)
            results.append(rec)
            (args.out/(top+'.json')).write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dev',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('tops',nargs='+')
    p.add_argument('--mode',choices=['simple','compiler','word','typed','blend'],default='typed')
    p.add_argument('--models',action='append',nargs=2,required=True)
    p.add_argument('--guard')
    p.add_argument('--word',default='analytic')
    p.add_argument('--credit',type=Path)
    for k,v in [('before',0),('after',1),('amount',192),('beam',5),('rounds',4),('depth',6),('passes',1)]:
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--pricing',action='store_true')
    p.add_argument('--dry',action='store_true')
    main(p.parse_args())
