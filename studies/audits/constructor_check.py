"""Recompute development comparisons from the released per-parent evidence."""
from pathlib import Path
from collections import Counter
import argparse
import gzip
import hashlib
import json
import math
import re
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'steering'/'results'
FITS='ac31 acount31 addrcontrol29 addrtest29 allhidden30 alocal31 analog31 anchored29 ashuffle31 asmall31 baselinephase29 blindphase29 blindtra30 codefirst29 codemask29 codemsg29 codepoint29 codepos29 copyhidden30 freetra30 fulltra30 hidden30 localtra30 nocontext30 noedges30 nowtra30 phase29 repeat29 shamtra30 signaltra30 sumcheck30 sumfull30 sumsham30 sumstats30 valtra30 noorder30'.split()


def check(x,msg):
    if not x:raise ValueError(msg)


def load(root,name):
    return json.loads(gzip.decompress((root/(name+'.json.gz')).read_bytes()))


def weights(root,reproduced=None):
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    total=0.
    for name in FITS:
        report=json.loads((root/name/'report.json').read_bytes())
        hashes=report.get('hashes',report)
        check(report['gpu_seconds']==0,'hardware')
        total+=report.get('total_cpu',report['cpu'])
        for stage in ('initial','best','final','int8'):
            f=root/name/(stage+'.safetensors')
            check(hashes[stage]==sha(f),'checksum '+str(f))
            if reproduced:check(sha(reproduced/name/f.name)==sha(f),'reproduction '+str(f))
    for left,right in [('addrtest29','addrcontrol29'),('hidden30','copyhidden30')]:
        for stage in ('initial','best','final','int8'):
            check(sha(root/left/(stage+'.safetensors'))==sha(root/right/(stage+'.safetensors')),
                  'resumed weights')
    return dict(models=len(FITS),training_report_seconds=round(total,4))


def check_barriers(data,parents):
    check([r['record'] for r in data['records']]==parents,'population')
    result={}
    for seed,expected in data['summary'].items():
        totals=Counter()
        for r in data['records']:
            best=[math.inf,math.inf]
            for pair in r['tests']:
                free,limited=pair[seed]
                for j,arm in enumerate((free,limited)):
                    p=arm['path']
                    heights=[a[1] for a in p]
                    rises=sum(a<b for a,b in zip(heights,heights[1:]))
                    check(rises==arm['rises'] and (j==0 or rises==0),'nonmonotonicity')
                    check(all(0<=i<arm['trials'] and sorted(w)==list(range(len(w))) for i,c,w in p)
                          and all(a[0]<b[0] for a,b in zip(p,p[1:])),'assignment path')
                    check(heights[-1]==arm['score'],'wrong terminal price')
                    best[j]=min(best[j],arm['score'])
                x,y=free['score'],limited['score']
                check(free['fixed']==limited['fixed'] and free['trials']==limited['trials'],'budget')
                totals.update(trials=free['trials'],pairs=1,cost=free['fixed'],
                    improvement=free['fixed']-x,restricted=limited['fixed']-y,
                    wins=int(x<y),losses=int(x>y),cross=int(free['rises']>0),
                    crossed_win=int(x<y and free['rises']>0))
            a,b=best
            totals.update(parents=1,first_parent=int(a<b),second_parent=int(b<a),relative=1-a/max(1,b))
        check(dict(totals)==expected,'barrier summary')
        result[seed]=dict(totals)
    return result


def discoveries(data,parents):
    valid={p['hash']:p for p in parents}
    seen=set()
    totals=Counter(population=data['population'])
    for item in data['records']:
        h=item['case']['hash']
        check(h in valid and item['case']==valid[h] and item['score']<item['baseline'],'discovery')
        key=h,item['pivot']
        check(key not in seen,'duplicate')
        seen.add(key)
        def price(arm):
            area,slack,digest=item['observations'][arm]['measured']
            check(area>0 and math.isfinite(slack) and re.fullmatch('[0-9a-f]{64}',digest),'receipt')
            return area if slack>=0 else math.inf
        net=price('network')
        teachers=[price(k) for k in ('affine','axial','direct','teacher')]
        totals.update(selected=1,late=int(not math.isfinite(net)),
                      teacher_win=int(net<price('teacher')),best_win=int(net<min(teachers)))
    totals['parents']=len(set(h for h,k in seen))
    return dict(totals)


def compare(rows,ids,candidate,against):
    check([r['record'] for r in rows]==ids,'mismatched selection set')
    vals=[]
    cpu=[]
    for row in rows:
        def cost(name):
            action=row['arms'][name][0]
            area,slack,key=action['mapped']
            check(area>0 and math.isfinite(slack) and re.fullmatch('[0-9a-f]{64}',key),'observation')
            return area if slack>=0 else math.inf
        ref=cost('axis')
        check(0<ref<math.inf,'infeasible anchor')
        x,y=min(ref,cost(candidate)),min(ref,cost(against))
        vals.append((1-x/ref,1-y/ref,1-x/y,(y-x)/ref))
        cpu.append([row['costs'][name]['seconds'] for name in (candidate,against)])
    arr=np.asarray(vals)
    groups=np.array([r['family'] for r in ids])
    families=np.unique(groups)
    # Descriptive intervals. These development families guided model selection.
    sums=np.array([arr[groups==g].sum(0) for g in families])
    n=np.array([(groups==g).sum() for g in families])
    draw=np.random.default_rng(15577).integers(0,len(n),size=(10000,len(n)))
    means=sums[draw].sum(1)/n[draw].sum(1)[:,None]
    return dict(cases=len(rows),families=len(n),savings=arr[:,:2].mean(0).tolist(),
                difference=arr[:,3].mean(),relative=arr[:,2].mean(),
                mean_interval=np.quantile(means[:,3],[.025,.975]).tolist(),
                wins=int((arr[:,2]>0).sum()),losses=int((arr[:,2]<0).sum()),
                seconds=np.array(cpu).sum(0).tolist())


def report(root,repeat=None):
    pop=load(root,'manifest')
    groups=pop['parts']
    parents=groups['selection']
    check(len(parents)==140 and len(set(x['hash'] for x in parents))==140,'parents')
    records=[x for items in groups.values() for x in items]
    check(len({x['fingerprint'] for x in records})==len(records),'duplicates')
    result=dict(barriers=check_barriers(load(root,'barriers'),parents),
                improvements=discoveries(load(root,'show31'),parents))
    for key,controls in [('relink31',['axis','recode','init','full_shuffle','self']),
                         ('atestfull31',['axis','recode','strong','initial','full_shuffle'])]:
        data=load(root,key)
        result[key]={tag:compare(data['rows'],parents,'full',tag) for tag in controls}
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',action='store_true')
    p.add_argument('--reproduced',type=Path)
    p.add_argument('--write',type=Path)
    a=p.parse_args()
    info=report(ROOT)
    if a.weights or a.reproduced:info.update(weights=weights(ROOT,a.reproduced))
    raw=json.dumps(info,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if a.write:a.write.write_text(raw)
    else:print(raw,end='')

