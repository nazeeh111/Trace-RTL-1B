"""Validate generated batch Verilog with EQY and an independent simulator."""
from mapped import *
from general import independent

def verify(task):
    n,k=task
    row=dict(n=n,kind=k)
    st=time.monotonic()
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        d=Path(tmp)
        (d/'gold.v').write_text(bank(n,'truth')[1])
        (d/'gate.v').write_text(bank(n,k)[1])
        try:
            nvec=independent(d,'top',[('x','input',n),('y','output',len(fresh(n)))])
            row.update(eqy=True,vectors=nvec)
        except Exception as e:row.update(error=str(e))
        row['seconds']=time.monotonic()-st
    return row
if __name__=='__main__':
    results=[]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for res in pool.map(verify,[(n,k) for n in [6,7,8] for k in ['influence','dag11','dag23','dag37']]):
            results.append(res)
            print(res,flush=True)
            Path('recheck.json').write_text(json.dumps(results,indent=2))
