"""Emit the reference and one measured synthetic proposal from the ledger.

The default example is the transfer source with the smallest digest.
Select a different recorded training-bank index with --index. The two
files define top separately. Read command bits first from the low end of
x, followed by the two width-bit operands. Every y bit is specified.
"""
from rtl_replay import (Field,Site,Path,library,best,sha,raw,require,parents,
    argparse,json,torch,render,synthesis)
from infer import vars_
from truth_bench import testbench
import gzip


def run(a):
    torch.set_num_threads(1)
    pages=json.loads(gzip.decompress(a.ledger.read_bytes()))
    panel=pages['datasets']['transfer']
    pool=parents(a.book,'transfer')
    require(panel['config']['parents']==sha(raw(pool)),'parent population')
    if a.index is None:
        i,row=min(pool,key=lambda t:t[1]['digest'])
    else:
        i=a.index
        row=dict(pool)[i]
    rec,=[v for v in panel['records'] if v['i']==i]
    require(rec['parent']==row['digest'],'source identity')
    f=Field(Site.synthetic(row),library()).explore()
    require(f.seal()==rec['panel'],'implementation panel')
    target=best(rec['metrics'],rec['nominated'][a.arm])
    ref=next(h for p,h in f.history if p==dict(cell='static',tree='bk'))
    fallback=target is None
    target=target or ref
    checked=dict(f.check(sorted({ref,target})))
    result=dict(training_index=i,source=row,policy=a.arm,truth_tables=[list(vars_(t)) for t in f.site.values],
          fallback=fallback,fields=['origin','emit','transition','flag','end'],
          packed_high_to_low=['b','a','opcode'])
    files=[]
    for name,h in (('reference',ref),('proposal',target)):
        g=f.graph[h]
        text=render(g)
        require(checked[h]>0 and sha(g.binary())==h,'functional mismatch')
        facts=dict(graph=h,rtl=sha(text),program=f.plan[h],measured=rec['metrics'][h])
        if a.remap:
            run=synthesis(g)
            facts['resynthesis']={k:run[k] for k in ('area','slack','sha','met','emitted','cec')}
        result[name]=facts
        files.append((name+'.v',text))
    files.append(('testbench.sv',testbench(result)))
    files.append(('specification.json',raw(result)+b'\n'))
    a.out.mkdir(parents=True,exist_ok=True)
    for name,b in files:
        dest=a.out/name
        if dest.exists():require(dest.read_bytes()==b,'existing output differs')
        else:
            with dest.open('xb') as fd:fd.write(b)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','ledger','out'):p.add_argument(k,type=Path)
    p.add_argument('--arm',default='joint_adapt')
    p.add_argument('--index',type=int)
    p.add_argument('--remap',action='store_true')
    run(p.parse_args())

