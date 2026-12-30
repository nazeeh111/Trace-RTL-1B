"""Pre-score functional overlap filter for small combinational controllers.

Only total counts, the exclusion reason and the earlier cohort are public.
Signed truth classes, internal tables and the lookup remain local.
"""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import json,sys
HERE=Path(__file__).resolve().parent
CONTROL=HERE.parent/'choicecontrol'
sys.path.insert(0,str(CONTROL))
import overlap


def check(ok,note):
    if not ok:raise ValueError(note)


def reduced(graph):return overlap.fingerprint(graph)['reduced']


def small(proof):
    return 2<=proof['input_bits']<=8 and 1<=proof['output_bits']<=16


def graph(source,proof,fingerprint):
    text=source.read_text()
    check(fingerprint(text)==proof['signature'],'different AIG in overlap audit')
    rows=iter(text.splitlines())
    fmt,m,n,l,out,a=next(rows).split()
    n=int(n)
    check(fmt=='aag' and int(l)==0 and n==proof['input_bits'] and
          int(out)==proof['output_bits'] and int(a)==proof['aig_and'] and
          int(m)>=n+int(a) and small(proof),'unexpected controller dimensions')
    order={0:0}
    def bind(lit):
        check(lit not in order and not lit&1 and 0<lit<=2*int(m),'invalid AIG key')
        order[lit]=2*len(order)
    def read(lit):return order[lit&~1]^(lit&1)
    for _ in range(n):bind(int(next(rows)))
    outputs=[int(next(rows)) for _ in range(int(out))]
    cells=[None]*(n+1)
    for _ in range(int(a)):
        dst,x,y=map(int,next(rows).split())
        cells.append((read(x),read(y)))
        bind(dst)
    return SimpleNamespace(n=n,out=[read(x) for x in outputs],gates=cells)


def screen(root,earlier,index,table,fingerprint):
    meta=json.loads((CONTROL/'results/overlap.json').read_bytes())
    prior=overlap.load_index(index,meta)
    seen={}
    tally=Counter()
    previous=json.loads((HERE.parent/'holdout/eligibility.json').read_bytes())
    for item in previous:
        if 'proof' not in item or not small(item['proof']):continue
        key=item['stamp']['id']
        old=graph(earlier/'screen'/key/'logic.aag',item['proof'],fingerprint)
        signature=reduced(old)
        if signature is not None:seen[signature]='previous processor'
        tally['prior_small']+=1
    reasons={}
    for item in table:
        if 'boundary' not in item or not small(item['proof']):continue
        key=item['stamp']['id']
        g=graph(root/'screen'/key/'logic.aag',item['proof'],fingerprint)
        hit=overlap.check(g,prior)
        sig=reduced(g)
        tally.update(small=1,full=int(hit['whole']),any_column=int(hit['any_column']),
                     columns=hit['counts']['columns'],nontrivial=hit['nontrivial_columns'])
        if hit['whole']:reasons[key]='synthetic controller'
        elif sig in seen:reasons[key]=seen[sig]
        if sig is not None:seen.setdefault(sig,'earlier controller')
    tally['overlap']=len(reasons)
    return reasons,dict(index=meta['index_sha256'],counts=dict(tally))

