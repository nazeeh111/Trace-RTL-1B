"""Propose up to three circuits from an in-memory graph or integer columns."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import json
import sys
MODULE = Path(__file__).resolve().parent
for folder in (MODULE.parent, MODULE):
    if str(folder) not in sys.path:
        sys.path.insert(0,str(folder))
from word_search import Config, candidate_list
from initial import starts
from decoder import Decoder
from infer import specification
from domain import HERE, checked, cpu, evaluate, raw, sha


FORMAT = 'hidden-word-v1'
PARAMETERS = ('learned','replicate','shuffled')
FIXED = ('compact','smooth','nearest','exhaustive')


class WordWriter:
    """Generate graphs only. The caller owns enforcement of any CPU limit."""
    def __init__(self, arm='learned', results=MODULE/'deploy'):
        self.arm = arm.removeprefix('word_')
        results = Path(results)
        cfg = json.loads((results/'lock.json').read_bytes())
        checked(cfg['version']==FORMAT and cfg['config']==asdict(Config()),'unknown recipe')
        checked(cfg['parent']==sha((HERE/'results'/'lock.json').read_bytes()),'different impact rule')
        checked(tuple(cfg['fixed'])==FIXED and set(cfg['weights'])==set(PARAMETERS),'changed panel')
        checked(self.arm in (*PARAMETERS,*FIXED),'unknown word policy')
        self.protocol = sha(raw(cfg))
        self.weights = {}
        self.method = self.arm
        if self.arm in PARAMETERS:
            expected = cfg['weights'][self.arm]
            path = results/(self.arm+'.npz')
            checked(sha(path.read_bytes())==expected,'decoder changed')
            self.method = Decoder(path)
            self.weights[self.arm] = expected
        self.stats = {}

    def candidates(self, n, outputs=None):
        start = cpu()
        e = specification(n,outputs)
        roots = starts(e)
        proposals = candidate_list(roots,self.method,Config())
        checked(1<=len(proposals)<=3,'invalid submission count')
        result = []
        totals = Counter()
        for graph, proof in proposals:
            checked(graph.n==e.n and evaluate(graph)==e.out,'changed function')
            digest = sha(graph.binary())
            checked(digest==proof['output'],'changed AIG')
            totals.update(proof['search'])
            result.append((graph,dict(aig=digest,score=graph.score(),edits=len(proof['steps']),
                                      direct=len(proof['surviving']))))
        self.stats = dict(submitted=len(result), starts=len(roots), cpu=cpu()-start,
                          submitted_search=dict(totals))
        return result

    def __call__(self,n,outputs=None):
        return [graph for graph,_ in self.candidates(n,outputs)]
