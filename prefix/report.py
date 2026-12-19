"""Summarize frozen choices. Emit only independently rechecked neural improvements."""
from learn import *
def recheck(job):
    n,op,k,p=job
    with tempfile.TemporaryDirectory(dir='.') as td:
        d=Path(td)/'replay'
        setup(d)
        for which,plan in [('gold',None),('gate',p)]:
            (d/(which+'.v')).write_text(construct(n,op,plan))
        run(d,'eqy',['eqy','-f','check.eqy'],'''[gold]
read_verilog gold.v
prep -top top
[gate]
read_verilog gate.v
prep -top top
[collect *]
group *
[strategy proof]
use sat
depth 1
''')
        if not (d/'check/PASS').is_file():raise ValueError('no EQY proof')
        return [measure(d,name) for name in ['gold','gate']]

def main():
    frozen=json.loads(Path('frozen.json').read_text())
    assert hashlib.sha256(Path('prefix.npz').read_bytes()).hexdigest()==frozen['weights']
    jobs=frozen['jobs']
    rows={r['sha']:r for r in map(json.loads,Path('test.jsonl').read_text().splitlines())}
    if 'audit' in sys.argv:
        jobs+=json.loads(Path('audit-frozen.json').read_text())
        rows.update({r['sha']:r for r in map(json.loads,Path('audit.jsonl').read_text().splitlines())})
    methods=list(dict.fromkeys(k for n,o,k,p in jobs))
    by_id={}
    scores={k:[] for k in methods}
    for n,o,k,p in jobs:
        src=construct(n,o,p)
        sha=hashlib.sha256(src.encode()).hexdigest()
        r=rows[sha]
        if (r['n'],r['op'])!=(n,o):raise ValueError('wrong row')
        by_id[n,o,k]=r
    report=[]
    replays=[]
    for n,o in TEST:
        gold=by_id[n,o,'default']
        row=dict(n=n,op=o,default=gold.get('area'),slack=gold.get('slack_ns'),delta={})
        for k in methods:
            r=by_id[n,o,k]
            ok=(gold.get('slack_ns',-1)>=0 and r.get('slack_ns',-1)>=0 and r.get('sat') and r['area']<gold['area'])
            row['delta'][k]=round(100*(1-r['area']/gold['area']),4) if ok else 0.
            if k=='neural':
                row.update(area=r.get('area'),neural_slack=r.get('slack_ns'),sat=r.get('sat',False))
                if ok:replays.append((n,o,k,r['p']))
        report.append(row)
    start=time.monotonic()
    cpu=resource.getrusage(resource.RUSAGE_CHILDREN)
    def confirm(job):
        n,o,k,p=job
        try:
            a,b=recheck(job)
            for x,y in [(a,by_id[n,o,'default']),(b,by_id[n,o,k])]:
                if any(x[m]!=y[m] for m in ['area','slack_ns']):raise ValueError('replay mismatch')
            return dict(eqy=True,gold=a,gate=b)
        except Exception as e:
            return dict(eqy=False,error=type(e).__name__+': '+str(e))
    with ThreadPoolExecutor(2) as pool:
        replay={(j[0],j[1]):v for j,v in zip(replays,pool.map(confirm,replays))}
    end=resource.getrusage(resource.RUSAGE_CHILDREN)
    cost=dict(wall=time.monotonic()-start,cpu=end.ru_utime+end.ru_stime-cpu.ru_utime-cpu.ru_stime,replayed=len(replays))
    for row in report:
        n,o=row['n'],row['op']
        v=replay.get((n,o),{})
        row['replay']=v
        if not v.get('eqy'):row['delta']['neural']=0.
        for k in methods:scores[k].append(row['delta'][k])
        p=by_id[n,o,'neural']['p'] if v.get('eqy') else None
        out=Path('selected');out.mkdir(exist_ok=True)
        (out/f'{o}_{n}.v').write_text(construct(n,o,p))
        print(n,o,row['delta'],v.get('error',''))
    summary={k:dict(mean_pct=round(sum(vals)/len(vals),4),wins=sum(x>0 for x in vals),
                    misses=sum(by_id[n,o,k].get('slack_ns',-1)<0 for n,o in TEST)) for k,vals in scores.items()}
    print(summary,cost)
    Path('results.json').write_text(json.dumps(dict(summary=summary,recheck=cost,designs=report),indent=2)+'\n')
if __name__=='__main__':main()
