"""Post hoc matched single-model and extra fixed-stride controls."""
from learn import *
def main():
    frozen=json.loads(Path('frozen.json').read_text())
    assert hashlib.sha256(Path('prefix.npz').read_bytes()).hexdigest()==frozen['weights']
    assert frozen['jobs']==[list(j) for j in jobs()]
    model=dict(np.load('prefix.npz'))
    extra=[]
    for n,o in TEST:
        for k,p in choose(n,o,model,audit=True).items():
            extra.append([n,o,k,p])
    Path('audit-frozen.json').write_text(json.dumps(extra))
    seen={r['sha'] for r in map(json.loads,Path('test.jsonl').read_text().splitlines())}
    batch([j for j in extra if hashlib.sha256(construct(j[0],j[1],j[3]).encode()).hexdigest() not in seen],'audit')
if __name__=='__main__':main()
