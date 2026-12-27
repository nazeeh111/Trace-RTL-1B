"""Frozen one-pass and 32-option state encoding on synthetic transfer families."""
from evaluate_states import (restore,construct,equivalent,remap,reconstruct,load,raw,sha,db_open,
        validate,stamp,cpu,time,Counter,json,zlib,resource,recover,generate,canonical,torch,
        require,Path,argparse,code as evaluation)
from supply import stream,code as supply
import gzip


HERE=Path(__file__).resolve().parent
PART='transfer'
WEIGHTS={'future':'medium42/last','int8':'medium42/int8','init':'medium42/initial',
         'immediate':'medium42now/last','small':'first41future/last',
         'shuffled':'first41shuffled/last','tail':'end42/last'}
SEARCH=['future','int8','init','immediate','small','shuffled']


def code():
    files=sorted(HERE.glob('*.py'))+sorted(HERE.glob('*.cpp'))
    names=[p for p in files if p.stem not in ('release','summary')]
    return sha((evaluation()+supply()).encode()+b''.join(p.read_bytes() for p in names))


def nets(path):
    table={}
    checks={}
    for name,f in WEIGHTS.items():
        data=path/(f+'.safetensors')
        table[name],meta=restore(data)
        checks[name]=sha(data.read_bytes())
    return table,checks


def manifest(book,checks):
    return dict(token='state-encoding-1',book=sha(raw(book)),fold=PART,
                weights=checks,engine=code(),measure=stamp(),seed=439,
                search=SEARCH,slots=32,primary=['future','analytic'])


def receipt(row,models):
    t=cpu()
    start=time.monotonic()
    c=reconstruct(row)
    origin=canonical(c)
    h=sha(origin.binary())
    pool={h:origin}
    decisions={}
    def retain(k,r):
        g,x=r
        pool[x['result']['hash']]=g
        decisions[k]=x
    retain('ratio',stream(c,'ratio',None,1.,1.5))
    retain('analytic',stream(c,'analytic',None,.4,1.5))
    for name,net in models.items():
        if name=='tail':retain(name,stream(c,'tail',net,1.,.72))
        else:retain(name,stream(c,'logits',net,.4,1.5))
    seed=439+int(row['digest'][:16],16)
    retain('analytic32',generate(c,'analytic',limit=32,seed=seed))
    retain('random32',generate(c,'random',limit=32,seed=seed))
    for k in SEARCH:retain(k+'32',generate(c,'actor',net=models[k],limit=32,seed=seed))
    seal=sha(raw({k:x['result'] for k,x in decisions.items()}))
    record=dict(digest=row['digest'],origin=h,decisions=decisions,sealed=seal,
                candidates=len(pool),construct=cpu()-t)
    try:record['bdd']=equivalent(c,pool.values())
    except ValueError as e:
        if str(e) not in ('decision node cap','operation cap'):raise
        record['failure']=str(e)
    else:
        q=cpu()
        record['metrics'],record['constant_outputs']=remap(c,pool)
        record['measurement']=cpu()-q
    return dict(record,cpu=cpu()-t,wall=time.monotonic()-start)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    book=load(a.book)
    table,hashes=nets(a.weights)
    spec=manifest(book,hashes)
    freeze=HERE/'transfer.json'
    if a.register:
        with freeze.open('xb') as f:f.write(raw(spec))
        print('frozen',sha(raw(spec)))
        return
    require(freeze.read_bytes()==raw(spec),'mismatched transfer configuration')
    d=db_open(a.out,spec)
    stats=Counter()
    for i,row in enumerate(book['parts'][PART]):
        if i%a.lanes!=a.lane:continue
        key=(row['digest'],PART,i)
        hit=d.execute('select item from attempts where parent=? and fold=? and idx=?',key).fetchone()
        if hit:
            r=json.loads(zlib.decompress(hit[0]))
            require(r['digest']==row['digest'],'wrong parent')
            if a.replay:recover(r,reconstruct(row))
        else:
            require(not a.replay,'incomplete transfer')
            r=receipt(row,table)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(r),3)))
        stats.update(n=1,graphs=r['candidates'],cpu=r['cpu'],wall=r['wall'],failure=int('failure' in r),
                     errors=sum('error' in x for x in r.get('metrics',{}).values()))
        if stats['n'] in (1,2) or stats['n']%10==0:print(i,dict(stats),flush=True)
    print('complete',dict(stats),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--book',type=Path,default=HERE/'results/manifest.json.gz')
    p.add_argument('--weights',type=Path,default=HERE/'results')
    p.add_argument('--register',action='store_true')
    p.add_argument('--replay',action='store_true')
    p.add_argument('--lane',type=int,default=0)
    p.add_argument('--lanes',type=int,default=1)
    run(p.parse_args())
