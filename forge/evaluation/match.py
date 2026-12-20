"""Checkpointed evaluation. Every design and every failed attempt stays in the denominator."""
from pathlib import Path
import tempfile,sys,os,json,random,argparse,time,re,resource
from proof import (ROOT,inspect_source,CONTRACT,trial,reference,reason,MAPS,write,cpu,digest,LIB_SHA)
from lock import verify,environment,PROPOSAL_CPU,encode,h

def peak():
    return {k:resource.getrusage(v).ru_maxrss for k,v in
        [('self',resource.RUSAGE_SELF),('largest_child',resource.RUSAGE_CHILDREN)]}

def manifest(args):
    rows=json.loads(args.cases.read_text())
    used=set()
    for q in rows:
        label=q['id']
        if (not re.fullmatch(r'[A-Za-z0-9_-]+',label) or label in used or type(q['benchmark']) is not bool
                or not re.fullmatch('[a-f0-9]{64}',q['sha256'])):
            raise ValueError('invalid manifest entry')
        used.add(label)
        path=(args.input/q['file']).resolve()
        if not path.is_relative_to(args.input.resolve()) or h(path)!=q['sha256']:
            raise ValueError('source mismatch '+label)
    if args.only and not set(args.only)<=used:raise ValueError('unknown design')
    return [q for q in rows if not args.only or q['id'] in args.only]

def summary(row):
    return {k:row[k] for k in ('id','sha256','group','family','repository','top','benchmark')}

def record(d,identity,make):
    d.parent.mkdir(exist_ok=True,parents=True)
    if d.is_file():
        val=json.loads(d.read_text())
        if val.get('request')!=identity:raise ValueError('checkpoint mismatch')
        return val
    val=make()
    val['request']=identity
    write(d,val)
    return val

def original(dest,tag,src,method,reason,store):
    pick=dict(result=digest(src),selected=0,accepted=False,area=None,slack=None,gain=0.)
    record(dest/'result.json',tag,
           lambda:dict(method=method,reason=reason,first=pick,best=pick,proposal_cpu=0.,verification_cpu=0.))
    if store:(dest/'result.v').write_bytes(src)

def describe(trace):
    # Program hashes include full traces. The portable receipt excludes
    # module bodies, raw graph fragments and intermediate tool paths.
    take=['method','mode','approach','beam','limit','selection','graph','seed_graphs','count',
          'queries','candidate','rank','program','prompt','moments','observer','observer_q8','observations','excluded','seed','prefill','generated','completion_sha','stats','guard_stats','sheet_stats','bundle_stats','encoding_stats','cross_stats','routing_stats','guidance_stats','selected','choices']
    item={k:trace[k] for k in take if k in trace}
    if 'prefix_stats' in trace:
        item['prefix_stats']={k:v for k,v in trace['prefix_stats'].items() if k!='searches'}
    if 'selection' in trace:
        entry=next(x for x in trace['programs'] if x['name']==trace['selection'])
        item['selected_graph']=entry['sha']
        for key in ('extraction','bundle','stage','predicted_area','predicted_delay'):
            if key in entry:item[key]=entry[key]
    item['trace_sha']=digest(encode(trace))
    return item

def verify_ref(out,stamp,src,info,canonical,maps):
    items={}
    for style in maps:
        dest=out/(style+'.json')
        def generate():
            with tempfile.TemporaryDirectory(dir=out) as td:
                return reference(Path(td),src,info['top'],canonical,style)
        rec=record(dest,digest(encode([stamp,style])),generate)
        items[style]=rec
        print(info['id'],style,rec['valid'],rec.get('area'),rec.get('slack'),rec.get('reason'),flush=True)
    return items

def bench_trial(out,stamp,src,data,top,canonical,base,memo,attempt):
    """Share completed proof work only for exactly identical requests.

    The memo is private to a single design in one benchmark invocation.
    Persisted receipts and failed checks can never populate this cache.
    The installable optimizer always requests fresh proofs.
    """
    key=(stamp,src,data,top,canonical,base['request'])
    if memo is not None and key in memo:
        value,provenance=memo[key]
        return value,provenance
    with tempfile.TemporaryDirectory(dir=out) as td:
        value=trial(Path(td),src,data,top,canonical,base)
    if memo is not None and value.get('verified') and (value['accepted'] or not value['eligible']):
        memo[key]=value,attempt
    return value,None

def invoke(out,stamp,src,info,mod,canonical,runner,arm,plan,base,store,memo=None):
    history=[];results=[];spent=0.
    for i,cfg in enumerate(plan):
        tag=digest(encode([stamp,arm,i,cfg,history,base['request']]))
        path=out/f'attempt-{i+1}.json'
        def generate():
            result=dict(index=i+1,method=arm,parameters=cfg,source=digest(src),cpu_before=spent,
                        accepted=False,proposal_cpu=0.,proposal_wall=0.,status='failed')
            if spent>=PROPOSAL_CPU:
                result.update(reason='proposal CPU exhausted',status='unavailable')
                return result
            tic=time.monotonic();t=cpu()
            try:
                if cfg['method']=='structural':
                    from resynthesis import propose
                    data,info0=propose(src,info['top'],cfg['style'])
                else:
                    data,info0=runner.propose(cfg,mod,info['top'],history)
                from dialect import inherit
                data=inherit(src,data,canonical)
                result['proposal_cpu']=round(cpu()-t,6)
                result['proposal_wall']=round(time.monotonic()-tic,6)
                result['trace']=describe(info0)
                if spent+result['proposal_cpu']>PROPOSAL_CPU:
                    result.update(reason='proposal CPU exceeded',status='overrun')
                    return result
                if data is None:
                    result.update(reason=info0.get('error','no proposal'),status='unchanged')
                    return result
                result['candidate']=digest(data)
                evidence,reused=bench_trial(out,stamp,src,data,info['top'],canonical,base,memo,[arm,i+1])
                result.update(verification=evidence,accepted=evidence['accepted'],status='checked')
                if reused is not None:result['shared_verification']=reused
                if evidence['accepted']:
                    if store:
                        (out/f'candidate-{i+1}.v').write_bytes(data)
                else:result['reason']=evidence.get('reason','no verified gain')
            except Exception as exc:
                if 'trace' not in result:
                    result.update(proposal_cpu=round(cpu()-t,6),proposal_wall=round(time.monotonic()-tic,6))
                result.update(reason=reason(exc),accepted=False,status='failed')
            return result
        row=record(path,tag,generate)
        q=row.get('verification',{})
        results.append(row)
        spent+=row['proposal_cpu']
        message=dict(program=row.get('trace',{}).get('program',''))
        trace=row.get('trace',{})
        if 'selected_graph' in trace:message['graph_id']=trace['selected_graph']
        if 'moments' in trace:
            message.update({k:trace[k] for k in ('moments','observer','observer_q8')})
        if q.get('verified') and q.get('area') is not None:
            message.update(area=q['area'],slack=q['slack'])
        else:
            why=row.get('reason','')
            message['error']=why if why.startswith('counterexample ') else 'failed'
        history.append(message)
        print(info['id'],arm,i+1,row['accepted'],q.get('area'),q.get('slack'),
              round(row['proposal_cpu'],2),str(row.get('reason',''))[:70],flush=True)
    return results

def rank(results,src,base):
    best=min((q for q in results if q['accepted']),
             key=lambda r:(r['verification']['area'],r['index']),default=None)
    if best:
        val=best['verification']
        return dict(result=best['candidate'],selected=best['index'],accepted=True,
                    area=val['area'],slack=val['slack'],gain=val['saved'])
    return dict(result=digest(src),selected=0,accepted=False,
                area=base.get('area'),slack=base.get('slack'),gain=0.)

def evaluate(args):
    begin=time.monotonic();t=cpu()
    if not args.nangate45_2ns:raise ValueError('explicit fixed constraint contract required')
    if args.development:
        plans=json.loads(args.development.read_text())
        fixed='dev-'+digest(encode(plans))
    else:
        if args.extra:raise ValueError('unsealed weight path')
        lock=verify()
        plans=lock['recipe']['plans']
        fixed=lock['identity']
    rows=manifest(args)
    env=environment()
    args.out.mkdir(exist_ok=True,parents=True)
    arms=args.arms if args.arms is not None else list(plans)
    if not set(arms)<=set(plans):raise ValueError('unknown method')
    if args.references_only:arms=[]
    if not args.references_only and not arms:raise ValueError('missing method')
    if arms:
        from models import Models
        runner=Models(args.compact,args.backbone,args.extra)
        for arm in arms:
            for cfg in plans[arm]:runner.prepare(cfg)
    stamp=digest(encode([fixed,env]))
    load_cpu=round(cpu()-t,5)
    header=dict(frozen=fixed,development=bool(args.development),tools=env,arms=arms,
                setup_cpu=load_cpu,models=runner.meta if arms else {},contract=CONTRACT,
                budget=PROPOSAL_CPU,library=LIB_SHA)
    print('setup',fixed,len(rows),arms,load_cpu,flush=True)
    for row in rows:
        d=args.out/row['id'];d.mkdir(exist_ok=True)
        src=(args.input/row['file']).read_bytes()
        data=summary(row)
        if data['sha256']!=digest(src):raise ValueError('edited input')
        key=digest(encode([stamp,data]))
        with tempfile.TemporaryDirectory(dir=d) as folder:
            t0=cpu()
            try:mod,canonical=inspect_source(src,data['top'],Path(folder)/'front',data['benchmark'])
            except Exception as exc:
                message=dict(design=data,reason=reason(exc),status='unsupported',front_cpu=round(cpu()-t0,5),
                             accepted=False,gain=0.,result=digest(src))
                print(data['id'],'unsupported',message['reason'],flush=True)
                old=record(d/'front.json',key,lambda:message)
                if old['status']!='unsupported':raise ValueError('different eligibility')
                for arm in arms:
                    original(d/arm,digest(encode([key,arm,'unsupported'])),src,arm,'unsupported',args.store_rtl)
                continue
        supported=dict(design=data,status='supported',front_cpu=round(cpu()-t0,5))
        cached=record(d/'front.json',key,lambda:supported)
        if cached['status']!='supported':raise ValueError('inconsistent eligibility')
        if args.existing:
            file=d/'references/abc.json'
            if not file.is_file():raise ValueError('missing reference')
            base=record(file,digest(encode([key,'abc'])),lambda:{})
        else:
            values=verify_ref(d/'references',key,src,data,canonical,MAPS)
            base=values['abc']
        memo={}
        for arm in arms:
            dest=d/arm
            if not base['valid']:
                original(dest,digest(encode([key,arm,base['request']])),src,arm,
                         'reference failed equivalence or timing',args.store_rtl)
                continue
            result=invoke(dest,key,src,data,mod,canonical,runner,arm,plans[arm],base,args.store_rtl,memo)
            pick=rank(result,src,base)
            body=dict(method=arm,first=rank(result[:1],src,base),best=pick,
                      proposal_cpu=round(sum(r['proposal_cpu'] for r in result),6),
                      verification_cpu=round(sum(r.get('verification',{}).get('cpu',0.) for r in result),6),
                      actual_verification_cpu=round(sum(r.get('verification',{}).get('cpu',0.)
                           for r in result if 'shared_verification' not in r),6))
            record(dest/'result.json',digest(encode([key,arm,[x['request'] for x in result]])),lambda:body)
            if args.store_rtl:
                code=(dest/('candidate-%d.v'%pick['selected'])).read_bytes() if pick['accepted'] else src
                if digest(code)!=pick['result']:raise ValueError('result hash mismatch')
                (dest/'result.v').write_bytes(code)
    header.update(execution_cpu=round(cpu()-t,5),execution_wall=round(time.monotonic()-begin,5),rss_kib=peak())
    ident=digest(encode([stamp,arms,[r['id'] for r in rows]]))[:18]
    path=args.out/('session-'+ident+'.json')
    if not path.exists():write(path,header)
    print('complete',ident,header['execution_cpu'],header['execution_wall'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('input','cases','out'):p.add_argument(k,type=Path)
    for k in ('development','extra','compact','backbone'):p.add_argument('--'+k,type=Path)
    for k in ('nangate45-2ns','references-only','existing','store-rtl'):p.add_argument('--'+k,action='store_true')
    p.add_argument('--only',nargs='+')
    p.add_argument('--arms',nargs='+')
    evaluate(p.parse_args())
