"""All-block fallback accounting. Screen bound implementations before remapping."""
from pathlib import Path
import json,statistics
root=Path(__file__).resolve().parent
def load(f):return json.loads((root/(f+'.json')).read_text())
r=load('results')
checks=load('replay')
projects=[['hazard3_alu','hazard3_branchcmp','hazard3_shift_barrel'],['ex','ctrl','id'],['serv_rf_if'],['or1200_reg2mem','or1200_mem2reg']]
for m in ['flow','scalar','17','93','42','q8']:
    gains={}
    for top,rows in r.items():
        c=checks.get(top,{}).get(m,{})
        gains[top]=100*(1-c['candidate']['area']/rows['abc']['area']) if c.get('rtl_accepted') else 0
    print(m,{k:round(x,4) for k,x in gains.items() if x})
    print('block mean',statistics.mean(gains.values()),'project mean',statistics.mean(statistics.mean(gains[t] for t in group) for group in projects))
    print('vs best ABC control',sum(100*(1-checks[top][m]['candidate']['area']/min(v['area'] for k,v in r[top].items() if k in ['abc','twice','fast','map','area'] and v.get('verified'))) for top,x in gains.items() if x)/9)
