"""Evaluate terminal submissions, stopped play and measured reversals.

The root used for the four-graph intervention is the Sklansky instance
of the selected cell. Comparisons of optimizers use independent baselines
common across methods. No timing miss earns area savings.
"""
from carry_report import (
    Counter, Path, argparse, best, contest, gzip, interval, json, load, np, raw,
    report, require, sha,
)
from collections import defaultdict
import sqlite3

TAGS = ('delayed','myopic','shuffle','cold','fixed_delayed','fixed_myopic',
        'direct','means','structural','price')
REFS = ('standard','dynamic','lines','roots')


def validate_offers(plan,full=False):
    require(plan['seal']==sha(raw(plan['offers'])) and plan['pledge']==sha(raw(plan['firsts'])),
            'broken seal')
    if full:
        from journeys import paths, classical, certificate
    items = plan['offers']
    n = plan['width']-1
    roots = {m['encoding']:m for m in items['roots']}
    require(set(roots)=={0,1,2} and items['roots'][0]['encoding']==plan['encoding'],
            'designated encoding')
    default = items['roots'][0]['graph']
    for tag in TAGS:
        note = plan['diagnostics'][tag]
        enc = note['encoding']
        z,a,b = items[tag]
        root = roots[enc]
        require(len({v['graph'] for v in (root,a,b,z)})==4 and
                all(v['encoding']==enc for v in (a,b,z)), 'different cell')
        for j,d,e,f in zip(root['jump'],a['jump'],b['jump'],z['jump'],strict=True):
            require(sorted((j,f))==sorted((d,e)),'noncomplementary jump')
        if tag.startswith('fixed_'):
            require(enc==plan['encoding'],'changed fixed cell')
        if tag in plan['firsts']['decisions']:
            intent = plan['firsts']['decisions'][tag]
            play = items['play_'+tag]
            allowed = {default} if intent['hold'] else {a['graph'],z['graph']}
            require(intent['first']==note['first'] and len(play)==1 and
                    play[0]['graph'] in allowed,'first choice changed')
        if full:
            menu = paths(n)
            require(note['first']==enc*len(menu)+note['branch'],'wrong branch')
            move = menu[note['branch']]
            end = move.continuations[note['second']]
            proof = certificate(n,end.offsets)
            require(note['bound']=={k:v for k,v in proof.items() if k!='blocks'} and
                    tuple(note['shift'])==end.offsets, 'serial barrier')
            for v,t in zip((root,a,b,z),(classical(n,'sk'),move.first,end.other,end.final),strict=True):
                require(tuple(v['jump'])==t.jump,'unreachable implementation')


def values(row,kind,tag):
    plan = row['plan']
    enc = plan['diagnostics'][tag]['encoding']
    offer = plan['offers']
    root = next(v for v in offer['roots'] if v['encoding']==enc)
    return [row[kind][v['graph']] for v in [root,*offer[tag]]]


def feasible(items):
    return all('area' in m and m['slack']>=0 for m in items)


def mechanism(rows,kind,boot):
    result = {}
    for tag in TAGS:
        gains = []
        signed = []
        stats = Counter()
        cells = Counter()
        profiles = Counter()
        widths = defaultdict(Counter)
        for row in rows:
            plan = row['plan']
            note = plan['diagnostics'][tag]
            enc = note['encoding']
            cells[enc] += 1
            profiles[tuple(note['shift'])] += 1
            m = values(row,kind,tag)
            ok = feasible(m)
            bound = note['bound']
            require(bound['start']>bound['end'] and
                    (plan['width']==12 or bound['rises']>0),'uncertified transition')
            paid = 0.
            data = Counter(parents=1,all_meet=int(ok),certified=int(bound['rises']>0),
                           changed_cell=int(enc!=plan['encoding']),min_rises=bound['rises'],
                           min_sum_up=bound['sum_up'])
            if feasible(m[:2]):
                paid = 100.*(1.-m[1]['area']/m[0]['area'])
                data.update(endpoints=1,final_win=int(paid>0.))
            gains.append(max(0.,paid))
            signed.append(paid)
            if ok:
                r,z,a,b = [u['area'] for u in m]
                reversal = z<r<min(a,b)
                data.update(uphill=int(r<min(a,b)),verified_reversal=int(reversal),
                            certified_reversal=int(reversal and bound['rises']>0),
                            robust_reversal=int(z<.99*r and 1.01*r<min(a,b)),
                            interaction_pct=100.*(a+b-r-z)/r)
                for control in ('standard','dynamic','lines'):
                    cost = best(row,kind,control,3)
                    data['reversal_beating_'+control] = int(reversal and np.isfinite(cost) and z<cost)
            stats.update(data)
            widths[plan['width']].update(data)
        result[tag] = dict(counts=dict(stats),widths=dict(widths),cells=dict(cells),
                           profiles=[[list(k),v] for k,v in sorted(profiles.items())],
                           gain_pct=interval(np.asarray(gains),boot),
                           signed_pct=interval(np.asarray(signed),boot))
    return result


def comparison(rows,kind,target,opponent,boot):
    """Jointly require both immediate and both terminal graphs on time."""
    stats = Counter()
    early,late = [],[]
    for row in rows:
        p = row['plan']
        t = p['diagnostics'][target]
        c = p['diagnostics'][opponent]
        stats.update(parents=1,same_start=int(t['first']==c['first']),
                     same_cell=int(t['encoding']==c['encoding']),
                     same_final=int(p['offers'][target][0]['graph']==p['offers'][opponent][0]['graph']))
        _,z,a,_ = values(row,kind,target)
        _,q,b,_ = values(row,kind,opponent)
        before = after = 0.
        if feasible((a,b,z,q)):
            before = 100.*(1.-a['area']/b['area'])
            after = 100.*(1.-z['area']/q['area'])
            stats.update(comparable=1,first_better=int(before>0),first_worse=int(before<0),
                         final_better=int(after>0),final_worse=int(after<0),
                         sacrifice_then_win=int(before<0<after),
                         early_win_then_loss=int(before>0>after),
                         robust_sacrifice_then_win=int(before<-1. and after>1.))
        early.append(before)
        late.append(after)
    return dict(counts=dict(stats),immediate_signed_pct=interval(np.asarray(early),boot),
                terminal_signed_pct=interval(np.asarray(late),boot))


def paired_reversals(rows,kind,boot):
    """Independent common-reference gains requiring both adverse edits."""
    entries = {}
    baseline = {}
    for tag in TAGS:
        flags = []
        for row in rows:
            samples = values(row,kind,tag)
            strict = robust = False
            if feasible(samples):
                r,z,a,b = [m['area'] for m in samples]
                strict = z<r<min(a,b)
                robust = z<.99*r and 1.01*r<min(a,b)
            evidence = [100.*strict,100.*robust]
            for ref in ('standard','lines','dynamic'):
                fee = best(row,kind,ref,3)
                amount = 0.
                if strict and np.isfinite(fee):
                    amount = 100.*max(0.,1.-z/fee)
                evidence.append(amount)
            flags.append(evidence)
        baseline[tag] = np.asarray(flags)
    labels = ('strict_reversal_pct','robust_reversal_pct','strict_gain_over_standard_pct',
              'strict_gain_over_lines_pct','strict_gain_over_dynamic_pct')
    for tag,vector in baseline.items():
        target = 'fixed_delayed' if tag.startswith('fixed_') else 'delayed'
        delta = baseline[target]-vector
        entries[tag] = dict(target=target,levels={k:interval(v,boot) for k,v in zip(labels,vector.T)},
                            target_minus_arm_pp={k:interval(v,boot) for k,v in zip(labels,delta.T)})
    return entries


def detail(rows,kind):
    rng = np.random.default_rng(691771)
    boot = rng.integers(0,len(rows),(4096,len(rows)),dtype=np.int32)
    hold = {}
    names = [k for k in rows[0]['plan']['offers'] if k.startswith('play_')]
    for name in names:
        stats = Counter()
        for row in rows:
            items = row['plan']['offers']
            h = items[name][0]['graph']
            submit,first,_ = items[name[5:]]
            require(h in {submit['graph'],first['graph'],items['roots'][0]['graph']},
                    'unrelated stopped rollout')
            stats.update(root=int(items['roots'][0]['graph']==h),partial=int(h==first['graph']),
                         complete=int(h==submit['graph']))
        hold[name] = stats
    stopped = contest(rows,kind,names+['standard','roots','dynamic','lines'],
                      'standard','play_delayed',1,boot)
    trajectories = {key:comparison(rows,kind,first,other,boot)
                    for key,first,other in [('myopic','delayed','myopic'),
                        ('fixed','fixed_delayed','fixed_myopic'),('shuffled','delayed','shuffle'),
                        ('direct','delayed','direct')]}
    return dict(hold=hold,stopped=stopped,trajectories=trajectories,
                reversals=mechanism(rows,kind,boot),
                paired_reversals=paired_reversals(rows,kind,boot))


def exclude_stop(rows):
    return [dict(v,plan=dict(v['plan'],offers={k:r for k,r in v['plan']['offers'].items()
                                             if not k.startswith('play_')})) for v in rows]


def summary(cfg,rows):
    result = report(cfg,exclude_stop(rows),target='delayed',references=REFS)
    result['first_receipts'] = sha(raw([r['plan']['pledge'] for r in rows]))
    for kind in ('metrics','rtl'):
        subset = [v for v in rows if v[kind]]
        if subset:
            extras = detail(subset,kind)
            result[kind]['journeys'] = extras
            print(kind,'delayed vs myopic',extras['trajectories']['myopic'])
            print(kind,'strict reversals',[(k,v['counts'].get('verified_reversal',0))
                                         for k,v in extras['reversals'].items()])
    return result


def compact(item):
    plan = {k:v for k,v in item['plan'].items() if k not in ('cpu','shared','costs')}
    return dict(plan=plan,index=item['index'],nodes=item['symbolic'],metrics=item['metrics'],
                rtl={h:{k:t for k,t in v.items() if k!='cpu'} for h,v in item['rtl'].items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trial',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--partial',action='store_true')
    a = p.parse_args()
    require(not (a.partial and a.out), 'partial reports are console only')
    cfg,rows = load(a.trial,a.partial)
    db = sqlite3.connect(a.trial.resolve().as_uri()+'?mode=ro',uri=True)
    for item in rows:
        record = item['plan']
        validate_offers(record,full=True)
        pledge = db.execute('select item from firsts where idx=?',(item['index'],)).fetchone()
        require(pledge and pledge[0]==raw(record['firsts']), 'different first decision')
    db.close()
    if rows:
        result = summary(cfg,rows)
        if a.out:
            a.out.mkdir(parents=True,exist_ok=True)
            audit = gzip.compress(raw(dict(config=cfg,records=list(map(compact,rows))))+b'\n',mtime=0)
            (a.out/'receipts.json.gz').write_bytes(audit)
            result['audit_sha256'] = sha(audit)
            (a.out/'results.json').write_bytes(raw(result)+b'\n')
