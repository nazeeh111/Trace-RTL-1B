"""Only inspect raw source bytes. Never run external designs outside the grammar."""
import tempfile,sys,json
from optimize import optimize,Path,digest
sets={'RTL-OPT':[f for f in sorted(Path(sys.argv[1]).glob('*/*.*v')) if not f.parent.name.endswith('_ref') and f.stem==f.parent.name],
      'yosys-simple':sorted(Path(sys.argv[2]).glob('*.v'))}
assert len(sets['RTL-OPT'])==40 and len(sets['yosys-simple'])==86
results=[]
with tempfile.TemporaryDirectory() as tmp:
    for group,files in sets.items():
        for f in files:
            d=Path(tmp)/str(len(results))
            src=f.read_bytes()
            r=optimize(src,d,'binary-2ns')
            assert not r['accepted'] and (d/'result.v').read_bytes()==src
            results.append(dict(group=group,file=f.name,sha256=digest(src),reason=r['reason'],gain=0))
Path('results/external.json').write_text(json.dumps(results,indent=2))
print(len(results),len(set(r['sha256'] for r in results)))
