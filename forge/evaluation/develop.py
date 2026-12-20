"""Fast diagnostic only. Runs known development inputs and cannot promote RTL."""
from models import Models,ROOT,torch
from screen import diagnostic,sha
from audit import cpu,write
from pathlib import Path
import json,time,resource,argparse,subprocess,traceback

def run(args):
    torch.set_num_threads(1)
    arms=json.loads(args.arms.read_text())
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    runner=Models(args.compact,args.base,args.extra)
    for tag,policy in arms.items():
        if not tag.replace('-','').isalnum():raise ValueError('invalid label')
        runner.prepare(policy)
    print('loaded',runner.meta,flush=True)
    for top in args.tops:
        src=(args.dev/(top+'.v')).read_bytes()
        mod=json.loads((args.dev/(top+'.json')).read_text())['modules'][top]
        seen={}
        for tag,policy in arms.items():
            f=out/f'{top}-{tag}.json'
            record=dict(top=top,cfg=policy,source=sha(src),name=tag,models=runner.meta)
            if f.is_file():
                prior=json.loads(f.read_text())
                if not all(prior.get(k)==z for k,z in record.items()):raise ValueError('existing measurements')
                if 'digest' in prior and prior.get('screen',{}).get('ok'):seen[prior['digest']]=prior['screen']
                continue
            t=cpu();w=time.monotonic()
            try:
                data,trace=runner.propose(policy,mod,top,[])
                if data is None:data=src
                key=sha(data)
                record.update(digest=key,trace=trace,cpu=round(cpu()-t,4),wall=round(time.monotonic()-w,4))
                f.with_suffix('.v').write_bytes(data)
                print('built',top,tag,key[:8],trace.get('selection'),record['cpu'],flush=True)
                if key not in seen:seen[key]=diagnostic(src,data,top)
                m=seen[key]
                record['screen']=m
                print('test',top,tag,key[:8],m.get('area'),m.get('slack'),m.get('ok'),flush=True)
            except Exception as e:
                if args.debug:raise
                record.update(error=str(e)[:140],cpu=round(cpu()-t,4))
                print('error',top,tag,str(e)[:90],flush=True)
            record['rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            write(f,record)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('dev','arms','out'):p.add_argument(k,type=Path)
    p.add_argument('tops',nargs='+')
    p.add_argument('--extra',type=Path)
    p.add_argument('--compact',type=Path)
    p.add_argument('--base',type=Path)
    p.add_argument('--debug',action='store_true')
    run(p.parse_args())
