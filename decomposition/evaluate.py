from dag import *

def fit():
    # Remove additional collision risks from the original tree training cache.
    t=Truth(6); avoid={t.invariant(f) for name,f in fresh(6)}
    ds=np.load('dataset.npz')
    mask=[t.invariant(int(x)) not in avoid for x in ds['tt']]
    np.savez('fresh-dataset.npz',x=ds['x'][mask])
    for mode in ['fresh-','dag-']:
        for seed in [11,23,37]:train(seed,width=48,prefix=mode)

def direct(t,f,model):
    r=Roll(t,model,mode='dag').setup()
    v,V=r.rec(f)
    assert r.g.val(v)==f
    return dict(aig=len(V),expanded=r.expanded),r.g.verilog([v])

def evaluate():
    models={s:load(s,'fresh-') for s in [11,23,37]}
    dag={s:load(s,'dag-') for s in [11,23,37]}
    rows=[]
    for n in (6,7,8):
        t=Truth(n)
        for name,f in fresh(n):
            row=dict(n=n,name=name,tt=hex(f))
            for k in ['support','influence','struct']:
                row[k]=synth(t,[f],k)[0]
            for seed in models:
                row['tree'+str(seed)]=synth(t,[f],'net',models[seed])[0]
                row['dag'+str(seed)]=direct(t,f,dag[seed])[0]
            rows.append(row)
    for n in (6,7,8,None):
        for kind in list(rows[0])[3:]:
            s=[r for r in rows if not n or r['n']==n]
            print(n,kind,[sum(r[kind][m] for r in s) for m in ['aig','expanded']])
    return rows

if __name__=='__main__':
    st=time.monotonic()
    if '--train' in sys.argv:fit()
    tr=time.monotonic()
    rows=evaluate()
    stats=dict(rows=rows,cpu=time.process_time(),train_s=tr-st,eval_s=time.monotonic()-tr,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path('fresh.json').write_text(json.dumps(stats,indent=2))
