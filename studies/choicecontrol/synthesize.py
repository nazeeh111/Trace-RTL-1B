"""One learned attempt on an independent small multi-output specification.

Each hexadecimal output string stores one bit per unsigned input word,
least significant bit first. All rows are required. The result stays at
the fixed Shannon source unless a strictly smaller implementation passes
both the exact function and timing checks.
"""
import argparse
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from archive import conventional
from design import confirmed
from domain import HERE, axes, checked, cpu, raw, sha, shannon
from mapping import measured, platform
from advantages import policy as load_policy
from score import valid
from trial import decide,verify_graph


def parse(data):
    n = data['inputs']
    literals = data['outputs']
    checked(type(n) is int and 3<=n<=7,'three to seven inputs')
    checked(isinstance(literals,list) and 1<=len(literals)<=8,'one to eight outputs')
    m,pins = axes(n)
    blocked = {min(h,h^m) for h in (0,*pins)}
    out = []
    for text in literals:
        checked(type(text) is str and len(text)<=34,'hexadecimal truth table expected')
        v = int(text,16)
        checked(0<=v<=m and min(v,v^m) not in blocked,
                'output out of range, constant, a literal or repeated up to phase')
        out.append(v)
        blocked.add(min(v,v^m))
    return SimpleNamespace(n=n,out=tuple(out))


def compare(e,where):
    lock = json.loads((where/'lock.json').read_bytes())
    spec = lock['recipes']['learned']
    name = spec['model']
    checked(name.replace('-','').isalnum() and 'cone' not in spec,'unsupported model')
    policy = load_policy(where/'models'/name/'price.npz')
    checked(policy.key==lock['models'][name],'changed model')
    tech = platform()
    checked(tech['library']==lock['technology']['library'],'library mismatch')
    gold = shannon(e.n,e.out)
    conventional(gold)
    estimator = None
    if 'estimate' in spec:
        label = spec['estimate']
        checked(label.replace('-','').isalnum(),'unexpected estimator')
        estimator = load_policy(where/'models'/label/'price.npz')
        checked(estimator.key==lock['models'][label],'changed forecast')
    candidates,stats = decide(e,spec,policy,cpu(),cone=estimator)
    begin = cpu()
    source = verify_graph(e.out,gold)
    graphs = {source['aig']:gold}
    for g,info in candidates:
        try:
            evidence = verify_graph(e.out,g)
            checked(evidence['aig']==info['aig'],'wrong candidate')
            confirmed(g,e.out,info,True)
            info['proof'] = evidence['rows']
            graphs[info['aig']] = g
        except Exception as error:
            info['error'] = type(error).__name__
        stats['proposals'].append(info)
    keys = sorted(graphs)
    values = measured([graphs[k] for k in keys])
    table = dict(zip(keys,values,strict=True))
    key = source['aig']
    best = None
    if valid(table[key]):
        for j,(_,info) in enumerate(candidates,1):
            k = info['aig']
            if 'error' not in info and valid(table[k]) and table[k]['area']<table[key]['area']:
                key,best = k,j
    receipt = dict(inputs=e.n,outputs=list(map(hex,e.out)),model=policy.key,source=source,
                   writer=stats,technology=tech,table=table,result=key,accepted_slot=best,
                   verification_cpu=cpu()-begin)
    return receipt,gold,graphs[key]


def write(folder,receipt,gold,result):
    folder.mkdir(parents=True,exist_ok=False)
    ports = dict(control=dict(direction='input',bits=list(range(gold.n))),
                 outputs=dict(direction='output',bits=list(range(len(gold.out)))))
    def emit(g):
        return g.verilog('top',ports,recover=False)
    source,proposal = emit(gold),emit(result)
    (folder/'source.v').write_text(source)
    (folder/'check.v').write_text(proposal)
    before = cpu()
    script = ('read_verilog source.v; rename top spec; '
              'read_verilog check.v; rename top impl; '
              'miter -equiv -flatten spec impl pair; '
              'hierarchy -check -top pair; check -assert; '
              'sat -verify -prove trigger 0 -show-inputs pair')
    process = subprocess.run(['yosys','-Q','-T','-p',script],cwd=folder,
                             stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                             timeout=60)
    log = process.stdout.decode(errors='replace')
    (folder/'proof.txt').write_text(log)
    checked(process.returncode==0 and 'no model found: SUCCESS!' in log,'Verilog comparison failed')
    (folder/'check.v').rename(folder/'result.v')
    receipt['verilog'] = dict(source=sha(source.encode()),result=sha(proposal.encode()),
                               miter=True,cpu=cpu()-before)
    (folder/'report.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:receipt[k] for k in ('accepted_slot','source','table','result','verilog')},
                     sort_keys=True,indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('table',type=Path)
    p.add_argument('destination',type=Path)
    p.add_argument('--results',type=Path,default=HERE/'results')
    a = p.parse_args()
    e = parse(json.loads(a.table.read_bytes()))
    write(a.destination,*compare(e,a.results))
