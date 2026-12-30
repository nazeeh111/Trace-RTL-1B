"""Attribute gaps to a missing winning AIG or an available, unchosen one.

This is a diagnostic on completed synthetic trials. A missing winner is
not proof of a generation bottleneck. A graph equivalent in value can be
present without being measured. The best observed union is an optimistic
reference with a larger measurement budget.
"""
from collections import defaultdict
from statistics import mean


def choices(r,arm):
    if 'nominated' in r:return r['nominated'][arm]
    return [r['selection'][arm]] if r['selection'][arm] else []


def outcome(r,ids):
    m=r['metrics']
    b=m[r['reference']]
    eligible=[h for h in ids if b['slack']>=0 and m[h]['slack']>=0 and m[h]['area']<b['area']]
    if not eligible:return 0.,None
    h=min(eligible,key=lambda h:m[h]['area'])
    return 100.*(1.-m[h]['area']/b['area']),h


def available(r,arm,h):
    if 'panels' not in r:return True
    if 'hybrid' in r['panels']:
        panel='original' if arm.startswith('original_') or arm in ('fixed','per_width') else 'hybrid'
        return h in {g for plan,g in r['panels'][panel]['history']}
    guide,style=arm.split('/')
    panel=r['panels'][guide]['history']
    known={g for plan,g in panel}
    if style=='restricted':known-={g for plan,g in panel[:20]}
    return h in known


def compare(rows,left,right):
    positive=[]
    negative=[]
    omitted=[]
    swap=[]
    by_family=defaultdict(list)
    by_width=defaultdict(list)
    largest=[]
    for r in rows:
        p,q=choices(r,left),choices(r,right)
        x,a=outcome(r,p)
        y,b=outcome(r,q)
        diff=x-y
        by_family[r['family']].append(diff)
        by_width[str(r['width'])].append(diff)
        if diff>1.e-9:positive.append(diff)
        elif diff< -1.e-9:
            negative.append(-diff)
            missed=not available(r,left,b)
            if missed:omitted.append(-diff)
            largest.append(dict(i=r['i'],width=r['width'],family=r['family'],missing=missed,
                    point_loss=-diff,incumbent=a,alternative=b,
                    missed_timing=sum(r['metrics'][h]['slack']<0 for h in p)))
        swap.append((p!=q,set(p)!=set(q),a!=b))
    def group_stats(groups):
        return {k:dict(n=len(v),mean=mean(v),wins=sum(i>1.e-9 for i in v),losses=sum(i< -1.e-9 for i in v))
                for k,v in groups.items()}
    scale=len(rows)
    return dict(positive=sum(positive)/scale,negative=sum(negative)/scale,
             net=(sum(positive)-sum(negative))/scale,wins=len(positive),losses=len(negative),
             missing_winner_loss=sum(omitted)/scale,missing_winners=len(omitted),
             changed_order=sum(z[0] for z in swap),changed_set=sum(z[1] for z in swap),
             changed_winner=sum(z[2] for z in swap),by_family=group_stats(by_family),
             by_width=group_stats(by_width),
             largest_loss=sorted(largest,key=lambda v:-v['point_loss'])[:3])


def forecasts(rows,key):
    errors=defaultdict(list)
    for r in rows:
        guide=key.split('/')[0]
        seeds={h for plan,h in r['panels'][guide]['history'][:20]}
        for h,estimate in zip(choices(r,key),r['rankings'][key],strict=True):
            group='ancestor' if h in seeds else 'descendant'
            v=r['metrics'][h]
            budget=2.-v['slack']
            y=estimate['point']
            errors[group].append((y[0]/v['area']-1.,y[1]/budget-1.,int(v['slack']<0),
                              (estimate['feasible']-float(v['slack']>=0))**2))
    return {group:dict(n=len(vals),area_bias=mean(p for p,q,r,s in vals),area_abs=mean(abs(p) for p,q,r,s in vals),
                 delay_bias=mean(q for p,q,r,s in vals),delay_abs=mean(abs(q) for p,q,r,s in vals),
                 misses=sum(r for p,q,r,s in vals),timing_brier=mean(s for p,q,r,s in vals))
            for group,vals in errors.items()}


def profile(rows,target,others):
    arms=rows[0].get('nominated',rows[0].get('selection'))
    yes=[name for name in arms if not name.startswith('twin/')]
    gains=[outcome(r,choices(r,target))[0] for r in rows]
    union=[outcome(r,{g for name in yes for g in choices(r,name)})[0] for r in rows]
    return dict(n=len(rows),target=target,gain=mean(gains),union=mean(union),
            union_gap=mean(union)-mean(gains),against={arm:compare(rows,target,arm) for arm in others if arm in arms})


def build(main,remap,crossed=None,paired=None,transport=None,hybrid=None):
    methods=['fixed','per_width','joint','aig_adapt','kernel_adapt','linear_adapt','blend_adapt','scramble_adapt']
    record=dict(primary=profile(main,'joint_adapt',methods),rtl=profile(remap,'joint_adapt',methods))
    if crossed:
        record['crossed']=profile(crossed,'joint/joint',
           ['joint/linear','joint/blend','joint/scramble','linear/joint','blend/joint','scramble/joint'])
    if paired:
        record['paired']=profile(paired,'counter',
           ['exchange','hidden','reversed','pair_linear','average','joint','kernel','policy','linear','fixed'])
    if transport:
        record['transport']=profile(transport,'joint/joint',
                ['original/joint','original/linear','original/kernel','original/fixed','joint/kernel',
                 'joint/blend','joint/scramble','kernel/joint','blend/joint','scramble/joint','twin/joint'])
        record['restricted']=profile(transport,'joint/restricted',
                ['joint/joint','original/joint','kernel/restricted','blend/restricted','scramble/restricted',
                 'twin/restricted'])
        record['chosen_forecasts']={k:forecasts(transport,k) for k in
                     ('joint/joint','joint/restricted','kernel/kernel','blend/blend','scramble/scramble')}
    if hybrid:
        record['hybrid']=profile(hybrid,'policy',
            ['basis_first','joint','kernel','linear','cover','blend','original_policy',
             'original_joint_adapt','fixed','per_width'])
        record['hybrid_single']=profile(hybrid,'single',['shuffle'])
    return record


if __name__=='__main__':
    from bundle import Path,argparse,feed,canonical,remap_history
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scratch',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    def read(label):
        path=a.scratch/label
        if path.is_file():return feed(path)['records']
    main=read('summary/evidence.json.gz') or read('evidence.json.gz')
    remap=read('remap.json') if (a.scratch/'manifest.json').is_file() else remap_history(a.scratch)['records']
    record=build(main,remap,read('crossed/crossed.json.gz') or read('crossed.json.gz'),
          read('paired/paired-transfer.json.gz') or read('paired-transfer.json.gz'),
          read('transport/transport.json.gz') or read('transport.json.gz'),
          read('hybrid/hybrid.json.gz') or read('hybrid.json.gz'))
    for study,v in record.items():
        if 'against' not in v:continue
        print(study,v['target'],v['gain'],'union',v['union'])
        for name,r in v['against'].items():
            print(name,round(r['net'],4),r['wins'],r['losses'],'missing winners',r['missing_winners'])
    a.out.write_bytes(canonical(record)+b'\n')

