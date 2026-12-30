"""Sealed whole-table comparisons. Every proposal precedes implementation."""
import argparse
import json
from pathlib import Path
import resource
import time
from archive import representations
from writer_tools import budget, conventional
from baselines import classic, sift
from design import Method, confirmed, generate, select
from domain import (COUNT, PARTS, PROTOCOL, REPO, LICENSE, Graph, checked, corpus, cpu,
                    raw, sha, shannon)
from mapping import database, measured, packed, platform, signature
from advantages import policy
from surrogate import Value


def program():
    code = signature(('design.py','baselines.py','price.py','trial.py','runtime.py','surrogate.py','score.py','hidden.py',
                      'contrasts.py','advantages.py','experiments.py','counter_teacher.py',
                      'opportunity.py','provisional.py','single.py','writer_tools.py','infer.py'))
    parts = REPO/'studies/decoders'
    return sha((code+representations()).encode()+
               b''.join((parts/p).read_bytes() for p in ('states.py','latent_nodes.py')))


def verify_graph(out,g):
    """Independent scalar replay of the actual serialized AIG."""
    wire = g.binary()
    net = Graph.load(wire,g.n,len(out))
    checked(net.binary()==wire,'AIG round trip')
    for k in range(1<<g.n):
        values = [0]+[(k>>i)&1 for i in range(g.n)]
        def line(w):
            return values[w//2]^(w&1)
        for a,b in net.gates[g.n+1:]:
            values.append(line(a)&line(b))
        checked(all(line(w)==(y>>k&1) for w,y in zip(net.out,out,strict=True)),
                'serialized result differs')
    return dict(rows=1<<g.n,outputs=len(out),aig=sha(wire))


def offer(e,recipe,model,cone=None):
    kind = recipe.get('kind','writer')
    if kind=='catalog':
        return classic(e.n,e.out)
    if kind=='orders':
        return sift(e.n,e.out,recipe.get('keep',14))
    if kind=='single':
        from single import run as branch
        return branch(e.n,e.out,recipe,model)
    if kind=='experiment':
        from experiments import experiment as choose,Budget
        return choose(e.n,e.out,model,cone,Budget(**recipe.get('budget',{})))
    checked(kind=='writer','unknown method')
    spec = Method(**recipe.get('method',{}))
    bank,stats = generate(e.n,e.out,model,spec,cone)
    answers = select(bank,recipe.get('order','analytic'),recipe.get('weight',.5))
    return answers,stats


def decide(e,recipe,model,setup,strict=False,cone=None):
    begin = cpu()
    clock = time.monotonic()
    error = None
    q = {}
    answers = []
    try:
        with budget(180.-setup):
            answers,q = offer(e,recipe,model,cone)
            checked(len(answers)<=3,'more than three submissions')
            checked(len({item['aig'] for g,item in answers})==len(answers),'duplicate submission')
    except Exception as ex:
        if strict:
            raise
        error = type(ex).__name__
        answers = []
    elapsed = cpu()-begin
    if elapsed+setup>180.:
        error = 'BudgetExceeded'
        answers = []
    stats = dict(search=q,elapsed=elapsed,wall=time.monotonic()-clock,setup=setup,
                 charged=elapsed+setup,submitted=len(answers),proposals=[])
    if error:
        stats['error'] = error
    return answers,stats


def experiment(e,recipes,models,setup,strict):
    start = cpu()
    gold = shannon(e.n,e.out)
    reference = verify_graph(e.out,gold)
    reference['score'] = gold.score()
    graphs = {reference['aig']:gold}
    commands = {}
    arms = {}
    for label,recipe in recipes.items():
        model = models.get(recipe.get('model'))
        cone = models.get(recipe.get('estimate',recipe.get('cone')))
        commands[label],arms[label] = decide(e,recipe,model,setup,strict,cone)
    before = cpu()
    # No decision receives evidence from another decision or the mapper.
    for label,answers in commands.items():
        for g,r in answers:
            try:
                evidence = verify_graph(e.out,g)
                checked(evidence['aig']==r['aig'],'wrong AIG identity')
                if 'trace' in r:
                    confirmed(g,e.out,r)
                graphs[r['aig']] = g
                r['proof'] = evidence['rows']
            except Exception as ex:
                if strict:
                    raise
                r['error'] = type(ex).__name__
            arms[label]['proposals'].append(r)
    proof = cpu()-before
    before = cpu()
    measured_all = {}
    keys = sorted(graphs)
    for i in range(0,len(keys),40):
        group = keys[i:i+40]
        records = measured([graphs[q] for q in group])
        measured_all.update(zip(group,records,strict=True))
    checked(measured_all.keys()==graphs.keys(),'incomplete measurement')
    mapping = cpu()-before
    return dict(card=e.card(),source=reference,arms=arms,table=measured_all,
                proof_cpu=proof,mapper_cpu=mapping,total_cpu=cpu()-start)


def inputs(path,directory,fold):
    recipes = json.loads(path.read_bytes())
    checked(recipes and all(len(k)<41 and k.isidentifier() for k in recipes),'arm names')
    names = sorted({q[k] for q in recipes.values() for k in ('model','estimate') if k in q})
    checked(all(k.replace('-','').isalnum() for k in names),'model names')
    models = {k:policy(directory/k/'price.npz') for k in names}
    cones = sorted(set(q['cone'] for q in recipes.values() if 'cone' in q))
    checked(all(k.replace('-','').isalnum() and k not in models for k in cones),'cone names')
    auxiliary = {k:Value(directory/k/'value.npz') for k in cones}
    all_rows,rejected = corpus(fold)
    rows = [e for e in all_rows if e.split==fold]
    rows.sort(key=lambda e:(e.index,e.family))
    checked(len(rows)==COUNT[fold]*len(PARTS[fold]),'missing origin')
    for model in models.values():
        if fold=='test':
            checked(model.meta['parents']==COUNT['fit']*len(PARTS['fit']),'incomplete training')
    cfg = dict(protocol=PROTOCOL,license=LICENSE,code=program(),technology=platform(),
               recipes=recipes,models={k:m.key for k,m in models.items()},
               cones={k:m.key for k,m in auxiliary.items()},
               partitions=PARTS,fold=fold,count=len(rows),exclusions=rejected,
               corpus=sha(raw([e.card() for e in all_rows])),
               limit=180,slots=3,selection='minimum verified area including source')
    if fold=='test':
        checked({'learned','hand','wide','replicate','proxy','permuted','static','scramble'}<=recipes.keys(),
                'missing controls')
        cfg['primary'] = dict(left='learned',right='hand',slots=3,
                              endpoint='equal parent mean area saved with source fallback',
                              units='percentage points',cluster='family',
                              inference='two-sided exact family sign flip and descriptive bootstrap')
    return rows,recipes,models|auxiliary,cfg


def run(a):
    rows,recipes,models,cfg = inputs(a.recipes,a.models,a.fold)
    if a.freeze:
        with a.destination.open('x') as f:
            json.dump(cfg,f,sort_keys=True,indent=2)
            f.write('\n')
        print('sealed',sha(raw(cfg)),flush=True)
        return
    if a.fold=='test' or a.lock:
        checked(a.lock and raw(json.loads(a.lock.read_bytes()))==raw(cfg),'missing or changed seal')
    if a.fold=='test':
        checked(a.limit is None and not a.strict,'test must account for all outcomes')
    checked(a.shards>0 and 0<=a.part<a.shards,'invalid partition')
    db = database(a.destination,dict(cfg=cfg,part=a.part,shards=a.shards))
    known = {i for i, in db.execute('select idx from blocks')}
    # Charge the entire fresh process setup, including preparation of
    # all models and the common virtual cover, to every arm independently.
    conventional(shannon(rows[0].n,rows[0].out))
    setup = cpu()
    print('begin',sha(raw(cfg)),len(known),round(setup,3),flush=True)
    checked(setup<180,'startup exceeded budget')
    for i in range(a.part,len(rows) if a.limit is None else min(len(rows),a.limit),a.shards):
        if i in known:
            continue
        r = experiment(rows[i],recipes,models,setup,a.strict)
        with db:
            db.execute('insert into blocks values(?,?)',(i,packed(r)))
        print(i,r['card']['family'],len(r['table']),round(r['total_cpu'],3),
              round(r['mapper_cpu'],3),sum('error' in q for q in r['arms'].values()),
              sum('error' in m for m in r['table'].values()),resource.getrusage(0).ru_maxrss,
              flush=True)
    db.close()


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path)
    p.add_argument('recipes',type=Path)
    p.add_argument('models',type=Path)
    p.add_argument('--fold',choices=['dev','test'],default='dev')
    p.add_argument('--part',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--limit',type=int)
    p.add_argument('--strict',action='store_true')
    p.add_argument('--freeze',action='store_true')
    p.add_argument('--lock',type=Path)
    run(p.parse_args())
