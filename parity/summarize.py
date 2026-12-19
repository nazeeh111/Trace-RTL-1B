import json,statistics as st,sys
from pathlib import Path
def summary(sets,base='contain'):
    merged={}
    for s in sets:
        files=list(Path(s).glob('*.json'))
        for f in files:
            row=json.loads(f.read_text())
            if 'error' in row:raise ValueError(row)
            if f.stem in merged:assert merged[f.stem]['original']==row['original']
            merged.setdefault(f.stem,{}).update(row)
    rows=list(merged.values())
    result={}
    for key in rows[0]:
        if key in ['original','seconds','native','overlap']: continue
        if any(key not in r for r in rows):continue
        def cost(r,k):
            return min(r[k].get('area',float('inf')),r['original']['area'])
        compare=[1-cost(r,key)/cost(r,base) for r in rows]
        result[key]=dict(n=len(rows),macro_gain=st.mean(r[key]['gain'] for r in rows),vs_control=st.mean(compare),wins=sum(v>0 for v in compare),
          ties=compare.count(0),losses=sum(v<0 for v in compare),min_slack=min(r[key].get('slack_ns',-1) for r in rows),
          gen_s=sum(r[key].get('gen_s',0) for r in rows),area=sum(cost(r,key) for r in rows))
    return result
if __name__=='__main__':
    for k,v in summary(sys.argv[1:]).items():print(k,*[round(x,5) for x in v.values()])
