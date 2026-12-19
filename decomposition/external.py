"""Extract held-out truth tables at bounded cuts. Never write source material."""
from evaluate import *

def windows(path,n):
    lines=path.read_text().splitlines()
    count,ni,nl,no,na=map(int,lines[0].split()[1:6])
    assert nl==0
    edges={}
    for i in range(1+ni+no,1+ni+no+na):
        a,b,c=map(int,lines[i].split())
        edges[a//2]=(b,c)
    t=Truth(n)
    for root in sorted(edges,reverse=True):
        leaves={root}
        interior=set()
        while len(leaves)<n and max(leaves or {0}) in edges:
            k=max(leaves)
            leaves.remove(k);interior.add(k)
            leaves.update(x//2 for x in edges[k] if x//2!=0)
        if len(leaves)!=n:continue
        inp=sorted(leaves)
        vals={0:0,**dict(zip(inp,t.x))}
        def get(k):
            return vals[k//2]^(t.M if k%2 else 0)
        for k in sorted(interior):
            l,r=edges[k]
            vals[k]=get(l)&get(r)
        tt=vals[root]
        if len(list(t.cofs(tt)))==n:yield root,inp,tt,len(interior)
def main(base):
    base=Path(base)
    roots=json.loads(Path('dag-roots.json').read_text())
    rows=[];stats={}
    seen=set()
    frozen={s:load(s,'dag-') for s in [11,23,37]}
    tree={s:load(s,'fresh-') for s in [11,23,37]}
    st=time.monotonic()
    for n in [7,8]:
        t=Truth(n)
        blocked={t.invariant(int(y,16)) for w,y in roots if w==n}
        for name in ['cc_gray_to_binary','cc_popcount','mor1kx_cache_lru','mor1kx_decode','priority_encoder','riscv_alu','riscv_decoder']:
            path=base/(name+'.aag')
            sha=hashlib.sha256(path.read_bytes()).hexdigest()
            count=Counter()
            for root,leaves,tt,original in windows(path,n):
                count['before']+=1
                fingerprint=t.invariant(tt)
                if fingerprint in blocked:count['blocked']+=1;continue
                if fingerprint in seen:count['duplicate']+=1;continue
                if count['scored']>=25:count['cap']+=1;continue
                count['scored']+=1;seen.add(fingerprint)
                row=dict(n=n,name=name,root=root,leaves=leaves,original=original)
                for k in ['influence','support','struct']:
                    row[k]=synth(t,[tt],k)[0]
                for s in frozen:
                    row['dag'+str(s)]=direct(t,tt,frozen[s])[0]
                    row['tree'+str(s)]=synth(t,[tt],'net',tree[s])[0]
                rows.append(row)
            stats[name+str(n)]=dict(count,sha=sha)
            print(n,name,count,flush=True)
    for m in list(rows[0])[5:]:
        print(m,sum(r[m]['aig'] for r in rows),sum(r[m]['expanded'] for r in rows),sum(min(r[m]['aig'],r['original']) for r in rows))
    print('original',sum(r['original'] for r in rows))
    Path('external.json').write_text(json.dumps(dict(rows=rows,summary=stats,wall_s=time.monotonic()-st,cpu_s=time.process_time()),indent=2))
if __name__=='__main__':main(sys.argv[1])
