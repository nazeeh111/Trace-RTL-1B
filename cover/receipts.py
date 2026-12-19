"""Extract reproducibility evidence without publishing upstream-derived RTL."""
import hashlib,json,sys
from pathlib import Path
def collect(d):
    j=json.loads((d/'decision.json').read_text())
    j['output_sha256']=hashlib.sha256((d/'result.v').read_bytes()).hexdigest()
    if j['accepted']:
        for f,s in [('source.log','SAT proof finished - no model found: SUCCESS!'),('replay/eqy.log','DONE (PASS'),('replay/candidate_mappedcec.log','Networks are equivalent'),('replay/candidatesta.log','worst slack'),('replay/candidate.log','Chip area for module')]:
            j[f]=[l.strip() for l in (d/f).read_text().splitlines() if s in l][-1]
    return j
if __name__=='__main__':
    print(json.dumps({Path(d).name:collect(Path(d)) for d in sys.argv[1:]},indent=2))
