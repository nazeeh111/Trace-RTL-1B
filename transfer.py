"""Freeze all selectors before evaluating the hash-pinned, external collections."""
import sys, statistics
from policy import *

def run_transfer(rtl,ys):
    files=[f for f in sorted(rtl.glob('*/*.*v')) if not f.parent.name.endswith('_ref') and f.stem==f.parent.name]
    sources=[('RTL-OPT',f) for f in files]+[('yosys-simple',f) for f in sorted(ys.glob('*.v'))]
    expected={(r['group'],r['file']):r['sha256'] for r in json.loads(Path('results/external.json').read_text())}
    items=[(group+'/'+f.name,f.read_bytes()) for group,f in sources]
    assert len(items)==126 and {tuple(name.split('/')):digest(src) for name,src in items}==expected
    assert not {digest(src) for _,src in fixtures()} & set(expected.values())
    seeds=[11,23,37]
    frozen={name:[ranking(src,i) for i in seeds] for name,src in items}
    selector_hashes={str(s):digest(Path(f'weights/selector-{s}.npz').read_bytes()) for s in seeds}
    rows=batch(items,'results/transfer.json')
    summarize(rows,selector_hashes,frozen)

def summarize(rows,selector_hashes,frozen):
    summary={'selectors':selector_hashes,'predictions':frozen}
    for group in ['RTL-OPT','yosys-simple','all','except-debug','exclude-development']:
        subset=[r for r in rows if group=='all' or r['name'].startswith(group+'/') or
                (group=='except-debug' and r['name']!='RTL-OPT/comparator_4bit.v') or
                (group=='exclude-development' and r['name'] not in {'RTL-OPT/comparator_4bit.v','RTL-OPT/sub_4bit.v'})]
        # Each credited action has its own replay and simulation.
        def credit(r,k):
            return next((a['verified_gain'] for a in r['attempts'] if a['method']==k),0)
        summary[group]=dict(count=len(subset),accepted=sum(r['accepted'] for r in subset),
            measured=sum(any('gain' in a for a in r['attempts']) for r in subset),
            first={k:statistics.mean(credit(r,k) for r in subset) for k in METHODS},
            learned_first=[statistics.mean(credit(r,frozen[r['name']][i][0]) for r in subset) for i in range(3)],
            best_two=statistics.mean(r['gain'] for r in subset))
    Path('results/transfer_summary.json').write_text(json.dumps(summary,indent=2))
    print(summary['all'])

if __name__=='__main__':run_transfer(Path(sys.argv[1]),Path(sys.argv[2]))
