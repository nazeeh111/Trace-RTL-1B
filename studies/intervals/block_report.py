"""Compare joint writers and audit the paired switch experiments.

The nominal bridge uses the same cell assignment as the fixed-cell
study. The three repeated encodings are reported separately. There is no
best-of-nine pool. The three proposals in a bridge are the final circuit
and the two partial switches, all relative to one fixed Sklansky root.
"""
from carry_report import (
    Counter, Path, argparse, interval, load, np, raw, report, require, save,
)
from attribution import attribution
from switch_barrier import barrier, certificate
from block_moves import four, groups


def inspect(row, kind, name, enc):
    plan = row['plan']
    n = plan['width']-1
    offer = plan['offers'][name]
    root = plan['offers']['sk_roots'][enc]
    note = plan['diagnostics'][name]
    offsets = tuple(note['shift'])
    proof = certificate(n,offsets)
    path = four(n,offsets)
    require(raw(note['guarantee'])==raw({k:v for k,v in proof.items() if k!='blocks'}),
            'structural certificate changed')
    require(proof['start']>proof['end'] and (n<15 or proof['rises']>0), 'serial barrier')
    for item,tag in zip([root]+offer,['root','both','left','right'],strict=True):
        require(item['encoding']==enc and item['cell']==root['cell'] and
                tuple(item['jump'])==path[tag].jump, 'unmatched switch')
    result = Counter(parents=1,certified=int(proof['rises']>0),edits=proof['edits'],
                     min_up_steps=proof['rises'],min_total_up=proof['sum_up'],
                     before=proof['start'],after=proof['end'])
    measurements = [row[kind][item['graph']] for item in [root,*offer]]
    before,after = measurements[:2]
    complete = all('area' in m for m in measurements)
    endpoints = all(m.get('slack',-1)>=0 for m in measurements[:2])
    gain = 0.
    if endpoints:
        signed = 100.*(1.-after['area']/before['area'])
        gain = max(0.,signed)
        result.update(endpoints=1,signed_pct=signed,gain_pct=gain,
                      final_win=int(signed>0),final_loss=int(signed<0))
    if complete:
        r,z,a,b = [v['area'] for v in measurements]
        valid = all(m['slack']>=0. for m in measurements)
        structural = proof['rises']>0
        reversal = z<r<min(a,b)
        result.update(complete=1,all_meet=int(valid),raw_reversal=int(reversal),
                      verified_reversal=int(reversal and valid),
                      certified_reversal=int(reversal and valid and structural),
                      robust_reversal=int(z<.99*r and 1.01*r<min(a,b) and valid),
                      partial_up=int(r<min(a,b) and valid),
                      interaction_pct=100.*(a+b-r-z)/r)
        # This is a stricter comparison for the assigned encoding. It
        # prevents a favorable comparison with Sklansky from being read
        # as an advantage over all three unmodified conventional circuits.
        if enc==plan['encoding']:
            alternatives = [row[kind][item['graph']] for item in plan['offers']['standard']]
            reference = min(t['area'] for t in alternatives if t.get('slack',-1)>=0) if valid else None
            result['verified_reversal_better_than_standard'] = int(valid and reversal and z<reference)
    return result, gain


def switches(rows, kind):
    rng = np.random.default_rng(69931)
    boot = rng.integers(0,len(rows),(4096,len(rows)),dtype=np.int32)
    results = {}
    savings = {}
    for which in ('assigned','canonical','mechanical','0','1','2'):
        tally = Counter()
        gains = []
        widths = {}
        for v in rows:
            enc = int(which) if which.isdigit() else v['plan']['encoding']
            name = 'bridge'+str(enc) if which=='assigned' or which.isdigit() else which
            stats,saved = inspect(v,kind,name,enc)
            tally.update(stats)
            widths.setdefault(v['plan']['width'],Counter()).update(stats)
            gains.append(saved)
        savings[which] = np.asarray(gains)
        results[which] = dict(counts=dict(tally),by_width={k:dict(v) for k,v in widths.items()},
             mean_signed_pct=tally['signed_pct']/len(rows),
             mean_gain_pct=interval(savings[which],boot),
             mean_interaction_pct=tally['interaction_pct']/max(1,tally['complete']))
        print(kind,'bridge',which,'certified',tally['certified'],
              'reversals',tally['verified_reversal'],'of',tally['parents'],
              'gain',round(np.mean(gains),4))
    for other in ('canonical','mechanical'):
        results['assigned']['uplift_over_'+other+'_pp'] = interval(
                savings['assigned']-savings[other],boot)
    return results


def summarize(cfg,rows):
    keep = []
    for v in rows:
        # Remove mechanistic interventions from the performance table.
        methods = {k:r for k,r in v['plan']['offers'].items()
                   if not k.startswith('bridge') and k not in ('canonical','mechanical','sk_roots')}
        keep.append(dict(v,plan=dict(v['plan'],offers=methods)))
    data = report(cfg,keep,references=('structural','templates','standard','ripple'))
    data['programs'] = dict(min=min(r['plan']['programs'] for r in rows),
                            max=max(r['plan']['programs'] for r in rows))
    data['resources'].update(reused=sum(r['reused'] for r in rows),
                             reused_rtl=sum(r['reused_rtl'] for r in rows))
    for kind in ('metrics','rtl'):
        available = [r for r in rows if r[kind]]
        if available:
            data[kind]['switches'] = switches(available,kind)
            data[kind]['attribution'] = attribution(available,kind)
    unique = {tuple(note['shift']) for row in rows for note in row['plan']['diagnostics'].values()
              if 'shift' in note}
    sizes = {(b-a,v) for row in rows for note in row['plan']['diagnostics'].values()
             if 'shift' in note for (a,b),v in zip(groups(row['plan']['width']-1),note['shift'])}
    data['serial_certificates'] = [barrier(m,s) for m,s in sorted(sizes)]
    data['distinct_shifts'] = len(unique)
    return data


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trial',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--partial',action='store_true')
    a = p.parse_args()
    require(not (a.partial and a.out),'partial results are console only')
    cfg,rows = load(a.trial,a.partial)
    if rows:
        metrics = summarize(cfg,rows)
        if a.out:
            save(a.out,cfg,rows,metrics)
