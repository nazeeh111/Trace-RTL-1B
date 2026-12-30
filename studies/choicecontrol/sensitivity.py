"""Summarize sensitivity to the generator mix and to individual output repeats."""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
from domain import axes, checked, corpus, invariant, sha, shannon
from overlap import build_index, check, manifest


def signatures(e):
    """One signature per visible function, first dropping all unused pins."""
    _,pins = axes(e.n)
    for y in e.out:
        ids = [0]
        count = 0
        for j,pin in enumerate(pins):
            if (y^(y<<(1<<j)))&pin:
                ids.extend([v|(1<<j) for v in ids])
                count += 1
        reduced = sum((y>>w&1)<<k for k,w in enumerate(ids))
        key,_ = invariant(count,[reduced])
        yield key


def gain(r,arm,k):
    def valid(m):
        return m.get('cec') and 0.<m.get('area',0.) and 0.<=m.get('slack',-1.)<=2.
    src = r['table'][r['source']['aig']]
    if not valid(src) or 'error' in arm or arm['charged']>180.:
        return 0.
    base = src['area']
    best = base
    for item in arm['proposals'][:k]:
        if 'error' in item:
            continue
        metric = r['table'][item['aig']]
        if valid(metric):
            best = min(best,metric['area'])
    return 100.*(1.-best/base)


def analyze(where):
    raw = gzip.decompress((where/'receipts.json.gz').read_bytes())
    summary = json.loads((where/'summary.json').read_bytes())
    checked(summary['receipts']==sha(raw),'digest mismatch')
    data = json.loads(raw)
    cfg = data['cfg']
    checked(cfg['fold']=='test','expected the complete transfer comparison')
    index = build_index()
    closure = manifest(index)
    checked(closure==json.loads((where/'overlap.json').read_bytes()),'closure mismatch')
    inputs,_ = corpus(cfg['fold'])
    fit = {q for e in inputs if e.split=='fit' for q in signatures(e)}
    rows = [e for e in inputs if e.split==cfg['fold']]
    rows.sort(key=lambda e:(e.index,e.family))
    families = set()
    counts = Counter(fit_distinct=len(fit))
    diffs = []
    for e,r in zip(rows,data['rows'],strict=True):
        checked(r['card']==e.card(),'source mismatch')
        reused = sum(key in fit for key in signatures(e))
        hit = check(shannon(e.n,e.out),index)
        matches = hit['splits']
        checked(hit['whole'] and hit['counts']['columns']==len(e.out)
                and matches['test']['ordered']==1 and matches['test']['columns']==len(e.out)
                and not matches['fit']['reduced'] and not matches['dev']['reduced'],
                'wrong signed-permutation class')
        fit_hits = matches['fit']['columns']
        dev_hits = matches['dev']['columns']
        checked(fit_hits<=reused,'invariant missed an equivalent output')
        counts.update(visible=len(e.out),potential_repeats=reused,
                      exact_fit_repeats=fit_hits,exact_dev_repeats=dev_hits,
                      no_fit_repeat=not fit_hits,no_fit_or_dev_repeat=not (fit_hits or dev_hits),
                      origins=1,origins_no_match=not reused)
        families.add(e.family)
        diffs.append((e.family,e.n,reused,fit_hits,dev_hits,r))
    groups = {'all':diffs, 'all_outputs_unmatched':[x for x in diffs if not x[2]],
              'possible_repeats':[x for x in diffs if x[2]],
              'no_fit_npn_match':[x for x in diffs if not x[3]],
              'fit_npn_match':[x for x in diffs if x[3]],
              'no_fit_or_dev_npn_match':[x for x in diffs if not (x[3] or x[4])]}
    for n in (5,6,7):
        groups[f'width_{n}'] = [x for x in diffs if x[1]==n]
    for f in sorted(families):
        groups['omit_'+f] = [x for x in diffs if x[0]!=f]
    panel = {}
    names = ('learned','replicate','hand','wide')
    for q,samples in groups.items():
        if not samples:
            continue
        d = {'origins':len(samples), 'families':dict(Counter(x[0] for x in samples))}
        for k in (1,3):
            scores = {name:sum(gain(row,row['arms'][name],k) for *_,row in samples)/len(samples)
                      for name in names}
            if q=='all':
                for label,value in scores.items():
                    expected = summary['panel'][str(k)]['scores'][label]['gain']
                    checked(abs(expected-value)<1.e-9,'population discrepancy')
            d[str(k)] = scores
        panel[q] = d
    return dict(protocol=summary['protocol'],index_sha256=closure['index_sha256'],
                counts=counts,groups=panel)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    text = json.dumps(analyze(args.results),sort_keys=True,indent=2)+'\n'
    if args.out:
        args.out.write_text(text)
    else:
        print(text,end='')
