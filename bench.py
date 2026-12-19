import concurrent.futures, resource, sys
from flow import *

# Original MIT synthetic source groups, assigned before width expansion.
groups={'train':('arith-source','distributive','+-',[2,3,4,5]),'test':('mux-source','select-product','?',[2,3,5,6])}
def designs(split):
    repo,family,ops,widths=groups[split]
    return [(n,o) for o in ops for n in widths]

def job(x):
    n,o,k=x
    d=root/f"{n}_{ord(o)}_{k}"
    t=time.monotonic()
    row=dict(width=n,op=o,action=k,sha=digest(candidates(n,o)[0].encode()))
    try:
        m=trial(d,n,o,k)
        row.update(m)
        if m['equivalent']:
            recheck(d,n)
            row['checked']=True
            row['gain']=max(0,1-m['gate']['area']/m['gold']['area'])
        else:
            row['witness']=json.loads((d/'witness.json').read_text())
    except Exception as e:
        row['error']=str(e)
    row['seconds']=time.monotonic()-t
    (d/'result.json').write_text(json.dumps(row))
    return row

if __name__=='__main__':
    split=sys.argv[1]
    root=Path(sys.argv[2])
    root.mkdir()
    start=time.monotonic()
    jobs=[(n,o,k) for n,o in designs(split) for k in (1,2,3)]
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(job,jobs))
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    data=dict(group=groups[split],rows=rows,wall=time.monotonic()-start,child_cpu=r.ru_utime+r.ru_stime,child_peak_kib=r.ru_maxrss)
    Path('results/'+split+'.json').write_text(json.dumps(data,indent=2))
    for row in rows: print(row['width'],row['op'],row['action'],row.get('gain'),row.get('error'))
