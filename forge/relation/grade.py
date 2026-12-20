"""Blind proposal ranking and a separate join with the local mapping results."""
from contest import graphs,sha,digest,write,cpu,torch
from ripple import Score,costs
from collections import Counter
from pathlib import Path
import argparse,sqlite3,json,time,math,resource

def score(args,pool,name,path,mode):
    available={k:g for k,g in pool.items() if g.score()[0]>0}
    if mode=='fixed':
        if path not in ('typed','nodes','virtual','blend','nominal','first'):raise ValueError('analytic')
        model=path
        token=path
    else:
        if mode not in ('normal','mask','int8'):raise ValueError('weights')
        model=Score(path,q8=mode=='int8',mask=mode=='mask')
        token=sha(Path(path).read_bytes())
    all_keys=list(available)
    print('predict',name,token,len(all_keys),flush=True)
    preds={}
    if path not in ('nominal','first'):
        for i in range(0,len(all_keys),args.batch):
            keys=all_keys[i:i+args.batch]
            value=costs([available[k] for k in keys],model)
            if any(not math.isfinite(x) or x<=0 for x in value):raise ValueError('scores')
            preds.update(zip(keys,value,strict=True))
    return token,preds

def choose(rows,path,predictions):
    result=[]
    for key,seed,overlap,opts in rows:
        if len(opts)==1 or any(k in ('free',) for k,_ in opts):
            index=0
        elif path=='first':index=1
        elif path=='nominal':
            index=min(range(len(opts)),key=lambda j:opts[j][1])
        elif not all(k in predictions for k,_ in opts):
            index=0
        else:index=min(range(len(opts)),key=lambda j:predictions[opts[j][0]])
        result.append((key,index))
    return result

def summarize(rows,choices,labels,exclude):
    summary=Counter()
    items=[]
    for (key,seed,overlap,opts),(tag,j) in zip(rows,choices,strict=True):
        if tag!=key or not 0<=j<len(opts):raise ValueError('mismatched proposals')
        if exclude and overlap:continue
        actual=[labels[k] for k,_ in opts]
        a,s=actual[0]
        b,t=actual[j]
        ok=s is not None and s>=0 and t is not None and t>=0 and a*b>0
        valid=[z for z,y in actual if y is not None and y>=0 and z>0]
        best=min(valid) if ok and valid else a
        requested=b if ok else a
        keep=min(a,requested)
        summary.update(n=1,overlap=overlap,alternatives=len(opts)-1,multiple=int(len(opts)>1),
                   proposed=int(j!=0),eligible=int(ok),original=a,requested=requested,kept=keep,
                   wins=int(keep<a),losses=int(requested>a),available=int(best<a),
                   missed=int(keep>best),minimum=best)
        items.append((key,seed,j,a,b,s,t,best))
    row={k:round(v,6) for k,v in summary.items()}
    total=summary['original']
    if total<=0:raise ValueError('no timed area')
    row.update(gain=round(1.-summary['kept']/total,8),raw=round(1.-summary['requested']/total,8),
               oracle=round(1.-summary['minimum']/total,8))
    return row,items

def run(args):
    torch.set_num_threads(1)
    report=json.loads((args.data/'report.json').read_text())
    with sqlite3.connect(f'file:{args.data}/programs.sqlite?mode=ro',uri=True) as db:
        state=db.execute('select token from settings').fetchone()
        if state!=(report['prepare'][0],):raise ValueError('wrong graph set')
        pool=dict(graphs(db))
        rows=[(k,s,o,json.loads(opts)) for k,s,o,opts in db.execute('select * from choices order by id')]
    if digest([(k,s) for k,s,*_ in rows])!=report['meta']['manifest']:raise ValueError('request list changed')
    settings=dict(source=report['meta'],manifest=digest(rows),batch=args.batch,
             measurements=report['costs'],implementation=sha(Path(__file__).read_bytes()))
    args.out.mkdir(exist_ok=True,parents=True)
    path=args.out/'report.json'
    result=json.loads(path.read_text()) if path.exists() else dict(config=settings,arms={})
    if result['config']!=settings:raise ValueError('changed experiment')
    for name,model,mode in args.arm:
        if not name.replace('-','').isalnum():raise ValueError('label')
        dest=args.out/(name+'.json')
        if name in result['arms']:
            token=model if mode=='fixed' else sha(Path(model).read_bytes())
            old=result['arms'][name]
            if (old['model']!=token or old['mode']!=mode or old['receipt']!=sha(dest.read_bytes())):
                raise ValueError('different item')
            continue
        start=cpu();wall=time.monotonic()
        token,predictions=score(args,pool,name,model,mode)
        selected=choose(rows,model,predictions)
        elapsed=[cpu()-start,time.monotonic()-wall]
        # The predictor runs before the labels are opened. Its only inputs
        # are the candidate graphs, with ties going to the original.
        labels=json.loads((args.data/'costs.json').read_text())
        if digest(labels)!=report['costs']:raise ValueError('modified targets')
        all_rows,items=summarize(rows,selected,labels,False)
        unique,_=summarize(rows,selected,labels,True)
        del labels
        write(dest,items)
        result['arms'][name]=dict(mode=mode,model=token,summary=all_rows,disjoint=unique,
            cpu_wall=elapsed,decisions=digest(selected),receipt=sha(dest.read_bytes()),
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        write(path,result)
        print(name,all_rows['gain'],unique['gain'],all_rows['raw'],elapsed,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','out'):p.add_argument(k,type=Path)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--arm',action='append',nargs=3,required=True)
    run(p.parse_args())
