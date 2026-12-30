"""Export an independently replayable table, AIG and Verilog intervention."""
from argparse import ArgumentParser
import json
import gzip
from pathlib import Path
from domain import checked, corpus, raw, sha, shannon, evaluate
from rewrite import Grammar
from responses import replay, render, external, apply, invoke
from rewrite import NAMES


def failure(g,plan,example,branch=False,*,static=False):
    t = example['target']
    prefix = {}
    for k,a in plan.items():
        if k==t:
            break
        prefix[k] = a
    care = external(g,prefix,t)
    # A static walk requires equality on all rows, including rows hidden
    # by its consumers. The actual force witnesses still describe the
    # visible outputs. Verify the recorded policy mask separately.
    required = g.m if static else care
    checked(required==example['care'],'care mask changed')
    chosen = tuple(example['choice'])
    baseline = tuple(example['alternative'])
    checked(plan[t]==chosen and chosen!=baseline,'unchanged action')
    choices = []
    for op,cost in zip((baseline,chosen),example['prices'],strict=True):
        produced = invoke(op,*op[1:]) ^ (g.m if apply(g,t,op) else 0)
        diff = produced^t
        checked(not (diff&required),'substitution changes a required row')
        item = dict(operator=(*NAMES,'link')[op[0]],operands=list(map(hex,op[1:])),
                    value=hex(produced),hidden_differences=diff.bit_count(),
                    hand=cost[0],perturbation=cost[2])
        item['admission' if branch else 'policy'] = cost[1]
        choices.append(item)
    x,y = example['prices']
    checked(x[0]+x[2] <= y[0]+y[2] and y[1]+y[2] <= x[1]+x[2], 'price mismatch')
    before,after = [int(q['value'],16) for q in choices]
    delta = before^after
    if 'delta' in example:
        checked(delta==example['delta'] and example['different']==(after!=t and bool(delta)),
                'wire change accounting')
    def first(mask):
        return (mask&-mask).bit_length()-1 if mask else None
    return dict(provisional=hex(t),required=hex(required),
                force_low_errors=hex(t&care),force_high_errors=hex(care&~t),
                low_witness=first(t&care),high_witness=first(care&~t),
                changed_rows=delta.bit_count(),first_change=first(delta),
                before=choices[0],after=choices[1])


def demonstrate(where,arm,origin,slot):
    packed = gzip.decompress((where/'receipts.json.gz').read_bytes())
    summary = json.loads((where/'summary.json').read_bytes())
    checked(sha(packed)==summary['receipts'],'altered receipt')
    archive = json.loads(packed)
    ex,_ = corpus(archive['cfg']['fold'])
    selected = next(e for e in ex if e.name==origin)
    r = next(r for r in archive['rows'] if r['card']==selected.card())
    candidate = r['arms'][arm]['proposals'][slot-1]
    checked('trace' in candidate and 'proof' in candidate,'missing signed program')
    grammar = Grammar(selected.n,selected.out)
    plan = replay(grammar,candidate['trace'],check_every=True)
    g = render(grammar,plan)
    gold = shannon(selected.n,selected.out)
    checked(evaluate(gold)==evaluate(g)==selected.out,'wrong observation')
    checked(sha(g.binary())==candidate['aig'],'circuit changed')
    visible = candidate.get('switch')
    static = archive['cfg']['recipes'][arm].get('method',{}).get('observable')=='off'
    note = dict(origin=selected.card(),outputs=list(map(hex,selected.out)),arm=arm,slot=slot,
                source=r['table'][r['source']['aig']],proposal=r['table'][candidate['aig']],
                actions=candidate['events'],
                intervention=failure(grammar,plan,visible,'questions' in candidate,
                                     static=static) if visible else None)
    if 'questions' in candidate:
        note['questions'] = [{k:v for k,v in q.items() if k!='activation'}
                             for q in candidate['questions']]
    return note,gold,g


def export(d,note,gold,g):
    d.mkdir(parents=True,exist_ok=False)
    ports = {'control':dict(direction='input',bits=list(range(g.n))),
             'outputs':dict(direction='output',bits=list(range(len(g.out))))}
    for label,graph in [('source',gold),('proposal',g)]:
        (d/(label+'.aig')).write_bytes(graph.binary())
        (d/(label+'.v')).write_text(graph.verilog('top',ports,recover=False))
    (d/'evidence.json').write_text(json.dumps(note,indent=2)+'\n')


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('arm')
    p.add_argument('origin')
    p.add_argument('slot',type=int,choices=(1,2,3))
    p.add_argument('destination',type=Path)
    a = p.parse_args()
    report,base,output = demonstrate(a.results,a.arm,a.origin,a.slot)
    export(a.destination,report,base,output)
    print(json.dumps(report,indent=2))
