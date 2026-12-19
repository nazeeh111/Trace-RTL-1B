"""Descriptive resampling over eight widths. No population inference."""
from pathlib import Path
import json,random
r=json.loads(Path('results.json').read_text())
base=['ripple','brent','skip2','skip4','skip8','ks','depth','random','linear']
if 'skip3' in r['summary']:base.append('skip3')
rows=r['designs']
wins=lambda k: sum(x['delta'][k] for x in rows)
strong=max(base,key=wins)
widths=sorted(set(x['n'] for x in rows))
rng=random.Random(135)
def diff(data):
    return sum(x['delta']['neural']-x['delta'][strong] for x in data)/len(data)
def draw():
    return [x for n in rng.choices(widths,k=len(widths)) for x in rows if x['n']==n]
vals=sorted(diff(draw()) for _ in range(10000))
out=dict(strongest_single=strong,mean_difference_pp=diff(rows),width_resample_95_pp=[vals[250],vals[9749]],
         strict_wins_vs_all=sum(x['delta']['neural']>max(x['delta'][k] for k in base) for x in rows),
         all_controls_oracle_pct=sum(max(x['delta'][k] for k in base) for x in rows)/len(rows))
print(out)
Path('comparison.json').write_text(json.dumps(out,indent=2)+'\n')
