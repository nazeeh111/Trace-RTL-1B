"""Regenerate the comparison tables without rerunning EDA."""
from summarize import *
def report():
    controls=['original','contain','agent','greedy','restart2048','teacher','local-11','linear-11','wide-11','full-23','full-37']
    main=['mapped','scaled','search','teacher_eval','arrival']
    s=summary(main)
    rows={}
    for folder in ['transfer','independent_teacher']:
        for f in Path(folder).glob('*.json'):rows.setdefault(f.stem,{}).update(json.loads(f.read_text()))
    def compare(r,method,base):
        if 'area' not in r[method] or 'area' not in r[base]:return 0.
        return 1-min(r[method]['area'],r['original']['area'])/r[base]['area']
    ret={'OpenTitan':s,'primary_comparisons':{k:summary(main,k)['full-11'] for k in controls if k!='original'}}
    for label,selected in [('all',list(rows.values())),('dedup',[r for r in rows.values() if not r['overlap']])]:
        ret[label]={}
        for base in controls+['native']:
            v=[compare(r,'full-11',base) for r in selected]
            ret[label][base]=dict(n=len(v),wins=sum(x>0 for x in v),losses=sum(x<0 for x in v),mean=st.mean(v))
    return ret
if __name__=='__main__':Path('summary.json').write_text(json.dumps(report(),indent=2))
