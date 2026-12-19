"""Paired development run. Grow proved e-classes with a decoder, then extract."""
from mix import *
from derive import derive

def rerun(source,model,budget=160,beam=6,price='typed',masked=True):
    prior=flow(source,price)
    initial,_=realize(source,prior)
    if not model:return initial,{}
    metrics=derive(source,model,budget,beam,price,masked,prior)
    table=flow(source,price)
    metrics['novel']=sum('synthesized' in source.candidates[k][op][3] and len(source.candidates[k][op][3])==1
                         for k,op in table.items())
    result,bad=realize(source,table)
    if bad:raise ArithmeticError('cycle')
    return result,metrics

def test(args):
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    guard=load_model(args.guard) if args.guard!='none' else None
    word=load_scorer(args.word)
    score=Score(args.credit) if args.credit else None
    price=args.price if args.price in ('unit','typed') else float(args.price)
    models=[(label,load_model(path) if path!='none' else None) for label,path in args.model]
    for top in args.tops:
        source=(args.dev/(top+'.v')).read_bytes()
        mod=json.loads((args.dev/(top+'.json')).read_text())['modules'][top]
        seen={}
        records=[]
        for label,model in models:
            start=cpu()
            pool,_,_=build(mod,guard,word,score)
            try:
                g,stats=rerun(pool,model,args.amount,args.beam,price,not args.no_mask)
                stats['classes']=len(pool.candidates)
                stats['excluded_outputs']=pool.stats['excluded_outputs']
                h=abc(g,args.abc)
                data=h.verilog(top,mod['ports']).encode()
                key=sha(data)
                elapsed=cpu()-start
            finally:pool.close()
            if key not in seen:seen[key]=diagnostic(source,data,top,formal=True)
            obs=seen[key]
            print(top,label,key[:9],h.score(),round(elapsed,3),obs.get('area'),obs.get('slack'),obs['ok'],stats,flush=True)
            rec=dict(model=label,digest=key,score=h.score(),cpu=elapsed,measurement=obs,statistics=stats)
            records.append(rec)
            (args.out/f'{top}-{label}.v').write_bytes(data)
            (args.out/f'{top}.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dev',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('tops',nargs='+')
    p.add_argument('--model',nargs=2,action='append',required=True)
    p.add_argument('--guard',default=str(ROOT/'weights/paired-f17.safetensors'))
    p.add_argument('--word',default=str(ROOT/'weights/word.safetensors'))
    p.add_argument('--credit',type=Path)
    p.add_argument('--price',default='typed')
    p.add_argument('--no-mask',action='store_true')
    for k,v in [('amount',160),('beam',6),('abc',1)]:p.add_argument('--'+k,type=int,default=v)
    test(p.parse_args())
