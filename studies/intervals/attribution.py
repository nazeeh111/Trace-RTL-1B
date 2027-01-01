"""Separate topology, cell and encoding changes in precommitted choices.

The stratum is determined before implementation, by the first submitted
graph of two methods. The contributions are per-parent gains with all
other strata set to zero. Their sum is the unconditioned paired uplift.
This accounting is descriptive. Selecting a change of encoding need not
be the sole cause of the measured area difference.
"""
from carry_report import Counter, best, interval, np, paired, require


def label(a,b):
    if a['graph']==b['graph']:
        return 'identical'
    if a['encoding']!=b['encoding']:
        return 'encoding'
    if a['cell']!=b['cell']:
        return 'body'
    require(a['jump']!=b['jump'],'same program changed its graph')
    return 'topology_only'


def attribution(rows,kind):
    voters = dict(actor=['mirror','neutral','analytic','shuffled','separate','trace',
                         'catalogue','grid','structural'],
                  portfolio_set=['portfolio_individual','portfolio_unary','portfolio_shuffle',
                                 'portfolio_width','portfolio_global','portfolio_price','structural'])
    rng = np.random.default_rng(690113)
    boot = rng.integers(0,len(rows),(4096,len(rows)),dtype=np.int32)
    charges = {}
    for name in set(voters).union(*(set(arms) for arms in voters.values())):
        charges[name] = np.asarray([best(r,kind,name,1) for r in rows])
    reference = charges['structural']
    gain = {name:paired(value,reference).clip(min=0.) for name,value in charges.items()}
    results = {}
    for target,controls in voters.items():
        x = charges[target]
        tests = {}
        for name in controls:
            y = charges[name]
            strata = []
            same_program = 0
            for r in rows:
                entries = r['plan']['offers']
                a,b = entries[target][0],entries[name][0]
                strata.append(label(a,b))
                same_program += int(a['jump']==b['jump'])
            strata = np.asarray(strata)
            delta = gain[target]-gain[name]
            signed = paired(x,y)
            require(np.all(delta[strata=='identical']==0.),'changed label for identical graph')
            table = {}
            for flag in ('identical','encoding','body','topology_only'):
                mask = strata==flag
                common = np.isfinite(x)&np.isfinite(y)&mask
                table[flag] = dict(n=int(mask.sum()),comparable=int(common.sum()),
                     wins=int((common&(x<y)).sum()),losses=int((common&(x>y)).sum()),
                     recoveries=int((mask&np.isfinite(x)&~np.isfinite(y)).sum()),
                     misses=int((mask&np.isfinite(y)&~np.isfinite(x)).sum()),
                     gain_contribution_pp=interval(delta*mask,boot),
                     signed_contribution_pct=interval(signed*mask,boot))
            require(sum(v['n'] for v in table.values())==len(rows),'missing stratum')
            tests[name] = dict(same_topology=same_program,gain_pp=interval(delta,boot),
                               signed_pct=interval(signed,boot),by_change=table)
        results[target] = tests
    return dict(n=len(rows),reference='structural',k=1,arms=results)
