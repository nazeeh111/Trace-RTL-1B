"""Run a frozen optimization plan on trusted local RTL and recheck the result.

The destination is a new directory. No input is sent to a service. Use
the fixed timing contract only when it matches your actual specification.
"""
from pathlib import Path
import sys,json,argparse,time
HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))
from match import invoke,rank,verify_ref,peak
from lock import verify,environment,digest,encode,ATTEMPTS
from proof import (inspect_source,CONTRACT,MAPS,LIB_SHA,same_impl,reason,
                   certify,cpu,write)

def export(source,top,directory,*,contract=None,program='trace',attempts=ATTEMPTS,
           benchmark=False,platform=None,backbone=None,compact=None,best_of_eight=False):
    src=bytes(source)
    d=Path(directory)
    d.mkdir(parents=True,exist_ok=False)
    out=d/'result.v'
    out.write_bytes(src)
    path=d/'report.json'
    t=cpu();start=time.monotonic()
    receipt=dict(source=digest(src),top=top,contract=contract,benchmark=benchmark,program=program,
                 requested_attempts=attempts,require_route=platform is not None,
                 best_of_eight=best_of_eight,accepted=False,result=digest(src),reason='incomplete')
    write(path,receipt)
    result=src
    try:
        if contract!=CONTRACT:raise ValueError('explicit fixed constraint contract required')
        if type(attempts)!=int or not 1<=attempts<=ATTEMPTS:raise ValueError('proposal count')
        data,canonical=inspect_source(src,top,d/'front',benchmark)
        frozen=verify()
        plan=frozen['recipe']['plans'][program][:attempts]
        runtime=environment()
        receipt.update(frozen=frozen['identity'],tools=runtime,library=LIB_SHA,plan=plan)
        from models import Models
        before=cpu()
        runner=Models(compact,backbone)
        for cfg in plan:runner.prepare(cfg)
        receipt.update(models=runner.meta,load_cpu=round(cpu()-before,5))
        stamp=digest(encode([frozen['identity'],runtime,digest(src),top,contract,canonical]))
        info=dict(top=top,id='local')
        refs=verify_ref(d/'references',stamp,src,info,canonical,MAPS if best_of_eight else ['abc'])
        base=refs['abc']
        receipt['references']={k:dict(valid=r['valid'],area=r.get('area'),slack=r.get('slack'),
                        reason=r.get('reason'),request=r['request']) for k,r in refs.items()}
        if not base['valid']:raise ValueError('original not verified under contract')
        if not all(r['verified'] for r in refs.values()):raise ValueError('unverified synthesis comparator')
        best=min((k for k,r in refs.items() if r['valid']),key=lambda k:refs[k]['area'])
        receipt['comparator']=best
        dest=d/'attempts'
        rows=invoke(dest,stamp,src,info,data,canonical,runner,program,plan,base,True)
        pick=rank(rows,src,base)
        receipt.update(first=rank(rows[:1],src,base),best=pick,proposal_cpu=sum(x['proposal_cpu'] for x in rows),
                       verification_cpu=sum(x.get('verification',{}).get('cpu',0.) for x in rows))
        if not pick['accepted']:raise ValueError('no verified improvement')
        if not pick['area']<refs[best]['area']:raise ValueError('no gain over the strongest valid synthesis')
        choice=rows[pick['selected']-1]
        candidate=(dest/('candidate-%d.v'%pick['selected'])).read_bytes()
        if digest(candidate)!=pick['result']:raise ValueError('candidate changed')
        # Keep full new tool logs for the winning attempt. These runs start
        # from the source and emitted RTL, never an intermediate checkpoint.
        evidence=certify(d,src,candidate,top,canonical=canonical,route=platform,
                         targeted='guarded' if platform is not None else False)
        receipt['evidence']=evidence
        if not evidence['accepted']:raise ValueError(evidence['reason'])
        final=evidence['independent']
        if (not same_impl(final['original_impl'],base['second']['impl']) or
                not same_impl(final['result_impl'],choice['verification']['evidence']['check']['result_impl'])):
            raise ValueError('inconsistent implementation on independent replay')
        if best_of_eight and platform is not None:
            from physical_comparison import compare
            check=compare(d/'strongest',src,top,canonical,refs,platform,evidence)
            receipt['routed_comparator']=check
            if not check['verified']:raise ValueError('strongest mapped reference not beaten after routing')
        result=candidate
        receipt.update(accepted=True,result=digest(result),reason='verified improvement',
                       gain_vs_comparator=1.-pick['area']/refs[best]['area'])
    except Exception as err:
        receipt.update(accepted=False,result=digest(src),reason=reason(err))
    receipt.update(cpu=round(cpu()-t,4),wall=round(time.monotonic()-start,4),peak_kib=peak())
    # If writing the receipt fails or the process is interrupted before
    # the final rename, the only file named result.v contains the source.
    if receipt['accepted']:
        temp=d/'candidate.partial'
        temp.write_bytes(result)
        if digest(temp.read_bytes())!=receipt['result']:raise ValueError('write failed')
    write(path,receipt)
    if receipt['accepted']:temp.replace(out)
    return out.read_bytes(),receipt

def replay(source,top,previous,directory,*,contract=None,benchmark=False,platform=None):
    """Check a delivered result again without invoking any neural proposer."""
    src=bytes(source);prev=Path(previous);d=Path(directory)
    d.mkdir(parents=True,exist_ok=False)
    out=d/'result.v'
    out.write_bytes(src)
    t=cpu();start=time.monotonic()
    receipt=dict(top=top,source=digest(src),accepted=False,result=digest(src))
    try:
        if contract!=CONTRACT:raise ValueError('explicit fixed constraint contract required')
        report=json.loads((prev/'report.json').read_text())
        candidate=(prev/'result.v').read_bytes()
        if (report['top']!=top or report['source']!=digest(src) or report['result']!=digest(candidate)
                or not report['accepted'] or report['contract']!=contract or report['library']!=LIB_SHA
                or bool(benchmark)!=report['benchmark'] or report['frozen']!=verify()['identity']):
            raise ValueError('source, tool contract or proposal changed')
        if report['require_route'] and platform is None:raise ValueError('require routed comparison')
        _,canonical=inspect_source(src,top,d/'front',benchmark)
        result=certify(d,src,candidate,top,canonical=canonical,route=platform,
                       targeted='guarded' if platform is not None else False)
        receipt['evidence']=result
        if not result['accepted']:raise ValueError('no verified gain')
        for key in ('original_impl','result_impl'):
            if not same_impl(result['independent'][key],report['evidence']['independent'][key]):
                raise ValueError('mapped implementation changed')
        if report['require_route']:
            from physical import consistent
            if not consistent(report['evidence']['routing_replay'],result['routing_replay']):
                raise ValueError('routed implementation changed')
        if report['best_of_eight']:
            refs=verify_ref(d/'references',digest(src),src,dict(id='replay',top=top),canonical,MAPS)
            if not all(r['verified'] for r in refs.values()) or not refs['abc']['valid']:
                raise ValueError('missing comparator')
            if min(r['area'] for r in refs.values() if r['valid'])<=result['independent']['result_impl']['area']:
                raise ValueError('no advantage over synthesis')
            from physical_comparison import compare,winner
            if winner(refs)!=report['comparator']:raise ValueError('synthesis comparator changed')
            if platform is not None:
                check=compare(d/'strongest',src,top,canonical,refs,platform,result)
                receipt['routed_comparator']=check
                if not check['verified']:raise ValueError('stronger routed comparator or incomplete check')
                if report['require_route'] and not consistent(report['routed_comparator']['second'],check['second']):
                    raise ValueError('alternate route changed')
        receipt.update(accepted=True,result=digest(candidate),reason='verified replay')
    except Exception as err:receipt.update(reason=reason(err))
    receipt.update(cpu=round(cpu()-t,4),wall=round(time.monotonic()-start,4))
    write(d/'report.json',receipt)
    if receipt['accepted']:
        temp=d/'candidate.partial'
        temp.write_bytes(candidate)
        temp.replace(out)
    return out.read_bytes(),receipt

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('top')
    parser.add_argument('directory',type=Path)
    parser.add_argument('--nangate45-2ns',action='store_const',const=CONTRACT,dest='contract')
    parser.add_argument('--benchmark',action='store_true')
    parser.add_argument('--best-of-eight',action='store_true')
    parser.add_argument('--attempts',type=int,default=ATTEMPTS)
    parser.add_argument('--program',default='trace')
    parser.add_argument('--route',type=Path,dest='platform')
    parser.add_argument('--backbone',type=Path)
    parser.add_argument('--compact',type=Path)
    parser.add_argument('--replay',type=Path)
    kw=vars(parser.parse_args())
    source=kw.pop('source').read_bytes()
    previous=kw.pop('replay')
    if previous is not None:
        if kw.get('best_of_eight'):parser.error('replay uses the original comparison settings')
        for k in ('program','compact','attempts','backbone','best_of_eight'):kw.pop(k)
        _,r=replay(source,previous=previous,**kw)
    else:_,r=export(source,**kw)
    print(json.dumps({k:r[k] for k in ('accepted','reason','source','result','cpu','wall')}))
