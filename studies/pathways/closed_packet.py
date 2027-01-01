"""Bounded proposal adapter for complete normalized processor modules.

Read only an explicitly supplied module and a frozen safetensors inventory.
No input, mapping or route reports from other methods are consumed here.
All emitted candidates require separate external verification and timing.
"""
from pathlib import Path
from contextlib import redirect_stdout
from collections import Counter
from dataclasses import dataclass
import argparse,base64,io,json,subprocess
import closed_mount as mount
from closed_template import api,solution,raw,sha,check
from dispatch_cell import torch
import sys,resource
from dispatch_audit import build,verify_all,rtl
from adaptive_packet import resolve,supported
from inspect import getsource
import signed_rows,joint_flags

FORMAT='closed-word-1'
MAX_CPU=145.
MAX_REPORTS=3
MAX_PROGRAMS=52
MAX_COLUMNS=16384
MAX_STATES=512
CHECKS=(ValueError,ArithmeticError,RecursionError,subprocess.TimeoutExpired,StopIteration)
MODELS={
    'mapper':('mapper',),'initial':('initial',),'editor':('editor',),'editor_init':('editor_init',),
    'cut':(),'greedy':(),'size':(),'flow':(),'global':(),'baseline':(),
    'nearest':('mapper',),'phase':('mapper',),'energy':('mapper','energy'),
    'energy_init':('mapper','energy_init'),'energy_blind':('mapper','energy_blind'),
    'energy_shuffled':('mapper','energy_shuffled')}
COLUMNS=('nearest','phase','energy','energy_init','energy_blind','energy_shuffled')


def cpu():
    def used(kind):
        r=resource.getrusage(kind)
        return r.ru_utime+r.ru_stime
    return used(resource.RUSAGE_SELF)+used(resource.RUSAGE_CHILDREN)


def code():
    deps=(mount.code()+signed_rows.code()+joint_flags.code()+
          getsource(resolve)+getsource(supported)+getsource(build)+getsource(verify_all))
    worker=Path(__file__).with_name('closed_rank.py')
    return sha(Path(__file__).read_bytes()+worker.read_bytes()+deps.encode())


def run_worker(payload):
    worker=Path(__file__).with_name('closed_rank.py')
    p=subprocess.run([sys.executable,'-u',str(worker)],input=raw(payload),
                     stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=1800)
    if p.returncode<0:raise TimeoutError('worker limit')
    if p.returncode:raise ValueError(p.stderr[-1200:].decode('utf8',errors='replace'))
    return json.loads(p.stdout)


def release(folder,out,seed=10861,energy=False):
    result=run_worker(dict(command='release',training=str(folder.resolve()),
                           out=str(out.resolve()),seed=seed,energy=energy))
    modes=[name for name,need in MODELS.items() if set(need)<=set(result['models'])]
    manifest=dict(format=FORMAT,engine=code(),seed=seed,modes=modes,**result,
                  budget=dict(programs=MAX_PROGRAMS,reports=MAX_REPORTS,columns=MAX_COLUMNS,
                              states_per_cell=MAX_STATES,check_cpu=MAX_CPU))
    b=raw(manifest)+b'\n'
    p=out/'manifest.json'
    if p.exists():check(p.read_bytes()==b,'frozen release changed')
    else:p.write_bytes(b)
    return sha(b)


def open_models(data,mode):
    folder=Path(data['store'])
    blob=(folder/'manifest.json').read_bytes()
    check(sha(blob)==data['weights'],'model manifest fingerprint')
    info=json.loads(blob)
    check(info['format']==FORMAT and info['engine']==code() and mode in info['modes']
          and mode in MODELS,'software or policy mismatch')
    b=(folder/'library.json').read_bytes()
    check(sha(b)==info['library'],'circuit library digest')
    bank=json.loads(b)
    check(bank['engine']==mount.templates.code() and bank['source']==info['source'] and
          1<=len(bank['entries'])<=mount.MAX_BANK and bank['parents']==1024,'library mismatch')
    for key in MODELS[mode]:
        path=folder/(key+'.safetensors')
        check(sha(path.read_bytes())==info['models'][key],'incorrect state')
    return bank,dict(store=str(folder.resolve()),weights=data['weights']),info


@dataclass(frozen=True)
class Proposal:
    cell:object
    path:tuple
    label:str
    candidate:str

    def identity(self):
        c=self.cell
        return [self.path,self.label,self.candidate,c.n,c.program.gates,c.program.roots,
                c.codes,c.law.k,c.law.readout,c.law.mode]


def compile_all(site,bank,models,mode,guard):
    seeds,summary=mount.select(site.values,bank,guard)
    count=Counter(summary)
    all_graphs={}
    tried=[]
    roots=[]
    def cost(instance):
        size,depth=instance[1].score()
        return size+8*max(0,depth-42),depth,instance[0]
    cells=[mount.view(item) for item in seeds]
    if not cells:return [],dict(count),sha(b'')
    requests=[m.request for m in cells]
    examples=[[[q.program.gates,q.program.roots],q.bits,q.words] for q in requests]
    guard()
    result=run_worker(dict(command='score',mode=mode,needed=MODELS[mode],
                           columns=mode in COLUMNS,seeds=examples,**models))
    guard()
    count.update(result['count'])
    for m,(offers,indices) in zip(cells,result['rows'],strict=True):
        check(1<=len(offers)<=13 and 0<=len(indices)<=3,'local grammar exceeded')
        check(all(type(j) is int and 0<=j<len(offers) for j in indices),'invalid path')
        instances=[]
        for v in offers:
            guard()
            check(len(tried)<MAX_PROGRAMS,'program ceiling')
            entry=Proposal(m.check(solution(v['gate']),v['words']),tuple(v['path']),
                           v['label'],v['candidate'])
            graph=build(site,entry.cell,tree='bk',movement='retain' if site.d else 'none')
            h=sha(graph.binary())
            token=sha(raw([m.table,m.law,entry.identity()]))
            tried.append((token,h))
            inst=(h,graph,token,m,entry)
            all_graphs.setdefault(h,inst)
            instances.append(inst)
        roots.append((instances[0],[instances[j] for j in indices]))
    original=sha(site.rec.subject.g.binary())
    # Template selection is identical for every edit policy. Within the
    # preferred template only the choice of local gate trajectory changes.
    roots.sort(key=lambda t:cost(t[0]))
    if mode=='global':order=sorted(all_graphs.values(),key=cost)
    else:
        order=[j for base,choices in roots for j in choices]
        order.extend(base for base,_ in roots)
    chosen={}
    for instance in order:
        if instance[0]!=original:chosen.setdefault(instance[0],instance)
        if len(chosen)==MAX_REPORTS:break
    count.update(templates=len(roots),queries=len(tried),unique=len(all_graphs),screened=len(chosen))
    return list(chosen.values()),dict(count),sha(raw(tried))


def absent(mode,reason,slot=1):
    return [dict(rtl=None,trace=dict(engine=code(),program=sha(raw([mode,reason,slot])),
        error=reason,choices=dict(policy=mode,slot=slot),stats=dict(queries=0,coverage='abstain')))]


def propose(data,mode='mapper'):
    """Submit at most three static offers for a normalized Forge packet."""
    start=cpu()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check(not data.get('history',[]),'static strategies accept no feedback')
    bank,models,info=open_models(data,mode)
    def guard():
        if cpu()-start>MAX_CPU:raise TimeoutError('proposal CPU limit')
    try:
        with redirect_stdout(io.StringIO()):
            site,norm=resolve(data['top'],data['module'])
            reason=supported(site)
            if reason:return absent(mode,reason)
            guard()
            pool,counts,seal=compile_all(site,bank,models,mode,guard)
    except TimeoutError:return absent(mode,'proposal CPU limit')
    except CHECKS:return absent(mode,'no verified control program')
    if not pool:return absent(mode,'empty program pool')
    results=[]
    for slot,(h,g,token,m,entry) in enumerate(pool,1):
        stats=dict(counts,width=site.w,modes=len(site.values),normalizations=norm,
                   taps=int(bool(site.taps)),mobile=int(bool(site.d)),proxy_rows=len(m.request.words),
                   coverage='complete word')
        choices=dict(policy=mode,slot=slot,seal=seal,weights=data['weights'],seed=info['seed'],
                     template=m.table,law=m.law,path=entry.path,action=entry.label)
        trace=dict(engine=info['engine'],program=token,candidate=h,choices=choices,stats=stats,
                   seed_graphs=[site.rec.subject.g.score()],graph=g.score())
        t=cpu()
        text=None
        try:
            guard()
            with redirect_stdout(io.StringIO()):
                rebuilt=build(site,entry.cell.check(),tree='bk',movement='retain' if site.d else 'none')
                check(sha(rebuilt.binary())==h,'reconstruction disagreement')
                proof=verify_all(site,rebuilt,bool(site.taps))
                check(proof and sha(g.binary())==h,'unverified processor graph')
                source=rtl(site.rec.subject,g)
                guard()
            stats['proof']=proof
            trace['rtl']=sha(source)
            text=base64.b64encode(source).decode('ascii')
        except CHECKS+(TimeoutError,) as err:trace['error']='proof '+type(err).__name__
        stats.update(proof_cpu=cpu()-t,packet_cpu=cpu()-start)
        results.append(dict(rtl=text,trace=trace))
    return results


if __name__=='__main__':
    ap=argparse.ArgumentParser(description='Freeze a public synthetic-library proposal bundle.')
    for k in ('input','out'):ap.add_argument(k,type=Path)
    ap.add_argument('--seed',type=int,default=10861)
    ap.add_argument('--energy',action='store_true')
    a=ap.parse_args()
    torch.set_num_threads(1)
    print(release(a.input,a.out,a.seed,a.energy),flush=True)
