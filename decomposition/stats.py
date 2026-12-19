from pathlib import Path
import json,statistics,sys
def summary():
    results=json.loads(Path('fresh.json').read_text())
    r=results['rows']
    o={}
    for method in list(r[0])[3:]:
        table=[]
        for row in r:
            base=row['influence']['aig']
            trial=row[method]['aig']
            table.append((base-trial)/base)
        o[method]=dict(total=sum(row[method]['aig'] for row in r),
                       expanded=sum(row[method]['expanded'] for row in r),
                       better=sum(v>0 for v in table),
                       same=sum(v==0 for v in table),
                       worse=sum(v<0 for v in table),
                       mean_gain=statistics.mean(table),
                       accepted_mean_gain=statistics.mean(max(0,v) for v in table))
        if Path('mapped.json').exists():
            banks=[a for a in json.loads(Path('mapped.json').read_text())['rows'] if a['kind']==method]
            if len(banks)==3 and all('area' in a for a in banks):o[method]['mapped']=sum(a['area'] for a in banks)
        print(method,o[method])
    Path('comparison.json').write_text(json.dumps(o,indent=2))
if __name__=='__main__':summary()
