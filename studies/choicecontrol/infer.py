"""Generate at most three unmeasured AIG proposals for a small controller.

Python usage
    from infer import ControlWriter
    writer = ControlWriter()
    graphs = writer(n, output_columns)
    graphs = writer(source_graph)

The parent process owns any deadline when using Python directly. The CLI
accepts a repository Graph.binary() file or a JSON table and uses its own
CPU deadline, including startup. Both interfaces leave all technology
mapping, timing checks and acceptance to the caller.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
from types import SimpleNamespace
from advantages import policy
from domain import Graph,HERE,axes,checked,cpu,evaluate,raw,sha
from writer_tools import budget


def specification(n,outputs=None):
    if outputs is None:
        source = n
        n = source.n
        outputs = evaluate(source)
    columns = tuple(int(h) for h in outputs)
    checked(type(n) is int and 2<=n<=8 and 1<=len(columns)<=16,'unsupported control shape')
    mask,pins = axes(n)
    checked(all(0<=v<=mask for v in columns),'out-of-range truth table')
    leaves = {min(v,v^mask) for v in (0,*pins)}
    checked(any(min(v,v^mask) not in leaves for v in columns),'no nontrivial control')
    return SimpleNamespace(n=n,out=columns)


class ControlWriter:
    def __init__(self,arm='learned',results=HERE/'results'):
        results = Path(results)
        cfg = json.loads((results/'lock.json').read_bytes())
        self.protocol = sha(raw(cfg))
        self.arm = arm
        self.recipe = cfg['recipes'][arm]
        self.weights = {}
        def load(label):
            if label is None:
                return None
            checked(label.replace('-','').isalnum(),'unexpected model name')
            model = policy(results/'models'/label/'price.npz')
            checked(model.key==cfg['models'][label],'weight file changed')
            self.weights[label] = model.key
            return model
        self.controller = load(self.recipe.get('model'))
        self.estimator = load(self.recipe.get('estimate'))
        checked('cone' not in self.recipe,'unsupported exploratory recipe')

    def candidates(self,n,outputs=None):
        e = specification(n,outputs)
        if self.recipe.get('kind')=='single':
            from single import run as branch
            answers,self.stats = branch(e.n,e.out,self.recipe,self.controller)
        else:
            from trial import offer
            answers,self.stats = offer(e,self.recipe,self.controller,self.estimator)
        checked(len(answers)<=3,'too many candidates')
        for g,r in answers:
            checked(g.n==e.n and evaluate(g)==e.out,'proposal function mismatch')
            checked(sha(g.binary())==r['aig'],'proposal digest mismatch')
        return answers

    def __call__(self,n,outputs=None):
        return [g for g,_ in self.candidates(n,outputs)]


def propose(n,outputs=None,*,arm='learned',results=HERE/'results'):
    return ControlWriter(arm,results)(n,outputs)


def read_source(data):
    if data.startswith(b'aig '):
        header = data.split(b'\n',1)[0].split()
        checked(len(header)==6 and header[3]==b'0','combinational AIGER expected')
        n,m = int(header[2]),int(header[4])
        checked(2<=n<=8 and 1<=m<=16,'unsupported control shape')
        return specification(Graph.load(data,n,m))
    table = json.loads(data)
    values = [int(x,16) if isinstance(x,str) else int(x) for x in table['outputs']]
    return specification(table['inputs'],values)


def run(args):
    out = args.destination
    out.mkdir(parents=True,exist_ok=False)
    checked(1.<args.cpu<=180.,'CPU budget range')
    record = dict(arm=args.arm,budget=args.cpu,candidates=[])
    binaries = []
    try:
        with budget(args.cpu-cpu()):
            data = args.source.read_bytes()
            e = read_source(data)
            writer = ControlWriter(args.arm,args.results)
            record.update(input=sha(data),inputs=e.n,outputs=len(e.out),weights=writer.weights,
                          protocol=writer.protocol)
            for i,(g,r) in enumerate(writer.candidates(e.n,e.out),1):
                label = f'candidate-{i}.aig'
                binaries.append((label,g.binary()))
                record['candidates'].append(dict(file=label,aig=r['aig'],score=r['score']))
            record['search'] = {k:v for k,v in writer.stats.items() if k!='available'}
            if cpu()>args.cpu:
                raise TimeoutError('CPU cap')
            for name,blob in binaries:
                (out/name).write_bytes(blob)
    except Exception as error:
        for name,_ in binaries:
            (out/name).unlink(missing_ok=True)
        record.update(candidates=[],error=type(error).__name__)
    record['process_and_children_cpu'] = cpu()
    (out/'proposal.json').write_text(json.dumps(record,sort_keys=True,indent=2)+'\n')
    print(json.dumps(record,sort_keys=True))
    return int('error' in record)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    p.add_argument('--results',type=Path,default=HERE/'results')
    p.add_argument('--arm',default='learned')
    p.add_argument('--cpu',type=float,default=180.)
    raise SystemExit(run(p.parse_args()))
