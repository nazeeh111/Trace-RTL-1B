"""Live independent check of a pinned external file using the frozen selector."""
import sys,json
from pathlib import Path
from general import optimize_general
from policy import ranking
if __name__=='__main__':
    src=Path(sys.argv[1]).read_bytes()
    out=Path(sys.argv[2])
    expected=next(r for r in json.loads(Path('results/transfer.json').read_text())['rows']
                  if r['name']=='RTL-OPT/'+Path(sys.argv[1]).name)
    r=optimize_general(src,out,'binary-2ns',ranking(src))
    assert expected['input_sha']==r['input_sha']
    assert r['accepted'] and expected['accepted'],r
    for key in ['sha','method','gold','gate','gain']:
        assert r['best'][key]==expected['best'][key],key
    assert r['vectors']==expected['vectors']
    print(json.dumps(r,indent=2))
