"""Require a routed win over the strongest timing-valid *mapped* reference too.

Select the synthesis recipe using only mapped area. Never select using
placement or routing results. Every pair shares the die sized from ABC.
"""
from proof import Path,digest,reference,same_impl,write,MAPS,cpu
from physical import route,consistent
import time,math

def winner(references):
    if set(references)!=set(MAPS) or not all(r.get('verified') for r in references.values()):
        raise ValueError('unverified synthesis comparator')
    if not references['abc'].get('valid'):raise ValueError('invalid standard mapping')
    for name,record in references.items():
        if not (math.isfinite(record['area']) and record['area']>0 and math.isfinite(record['slack'])
                and record['valid']==(record['slack']>=0) and record['mapping']==name):
            raise ValueError('inconsistent comparator')
    return min((m for m in MAPS if references[m]['valid']),key=lambda m:references[m]['area'])

def compare(root,source,top,canonical,refs,platform,evidence):
    t=cpu();w=time.monotonic()
    root.mkdir(parents=True,exist_ok=False)
    best=winner(refs)
    original=refs[best]
    if (not evidence.get('accepted') or 'routing_replay' not in evidence or
        not consistent(evidence['routing'],evidence['routing_replay']) or
        not same_impl(refs['abc']['second']['impl'],evidence['independent']['original_impl'])):
        raise ValueError('missing routed ABC comparison')
    actual=evidence['independent']['result_impl']['area']
    if actual>=original['area']:raise ValueError('stronger mapping already available')
    sides=[evidence[k] for k in ('routing','routing_replay')]
    for pair in sides:
        if pair['original']['source']!=digest(source) or pair['original']['top']!=top:
            raise ValueError('inconsistent design')
    result=dict(method=best,verified=False,original=original['area'],candidate=actual)
    if best=='abc':routes=sides
    else:
        mapped=reference(root/'mapping',source,top,canonical,best)
        if (not mapped['valid'] or not same_impl(mapped['second']['impl'],original['second']['impl']) or
                mapped['source']!=original['source'] or mapped['second']['spec']!=original['second']['spec']):
            raise ValueError('strong reference replay changed')
        routes=[]
        for part,pair in zip(('first','second'),sides,strict=True):
            parent=root/'mapping'/part
            row=mapped[part]
            write(parent/'audit.json',dict(verified=mapped['verified'],source=mapped['source'],top=top,
                spec=row['spec'],mapping=best,original_impl=row['impl']))
            routed=route(parent,root/part,Path(platform),'original',side=pair['original']['side'],
                         repair=True,targeted='guarded')
            routes.append(dict(original=routed,candidate=pair['candidate']))
    result.update(first=routes[0],second=routes[1],cpu=round(cpu()-t,6),wall=round(time.monotonic()-w,6))
    if consistent(*routes):
        a,b=routes[1]['original'],routes[1]['candidate']
        result.update(verified=True,saved=1.-b['area']/a['area'])
    write(root/'comparison.json',result)
    return result
