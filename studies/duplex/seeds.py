"""Extract an inventory of unrestricted cells from training designs only."""
from twoport import (Path,compile_seed,inverse,read,restore,context,runner,validate,raw,json,
       require,cpu,Counter,sha,db_open,fetch,Program,zlib,gc,shell,code as parent,STUDIES,
       invert,dataclass,lru_cache,time,np,torch,outcome,stamp,arm,all_codes)


def code():return sha(Path(__file__).read_bytes()+parent().encode())


def challenge(t):
    # The initial state and terminal readout can be chosen by the
    # external controller. Coherent inversion is free at this boundary.
    if not t.transition:
        require(t.emit==17*(t.emit&15) and not t.flag,'stateless output')
        return t.emit,0
    u=invert(t)
    return min((t.emit,t.transition),(u.emit,u.transition))


def extract(row,brain,lib,a):
    h=cpu()
    values,ctx,starts,records=context(row,brain,lib,a.seed,a.budget)
    y={}
    for j,(b,d) in enumerate(starts[:a.cap]):
        r,pins=compile_seed(b,values,a.untie)
        if r.pins>a.max_pins:continue
        i=inverse(b,r,pins,values)
        if r.state() not in y:y[r.state()]=dict(program=r.state(),rank=j,settings=pins)
    return dict(digest=row['digest'],family=row['family'],entries=list(y.values()),
                demands=sorted(set(map(challenge,values))),cpu=cpu()-h)


def run(a):
    before=cpu()
    book,brain,lib=runner(a)
    cfg=dict(code=code(),book=sha(raw(book)),params=[a.seed,a.budget,a.cap,a.untie,a.max_pins],
             teacher=('common' if a.fixed else brain.meta))
    db=db_open(a.out,cfg)
    print('start',sha(raw(cfg)),cpu()-before,flush=True)
    d=Counter()
    spec=set()
    cells=set()
    for i in range(a.start,a.end,a.step):
        row=book['parts']['train'][i]
        key=row['digest'],'train',i
        v=fetch(db,key)
        if v is None:
            v=extract(row,brain,lib,a)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),6)))
        require(v['digest']==row['digest'],'source')
        d.update(parents=1,cpu=v['cpu'],emitted=len(v['entries']),empty=not v['entries'])
        spec.update(map(tuple,v['demands']))
        for y in v['entries']:cells.add(Program.parse(y['program']))
        if i<2 or i%32==31:
            print(i,len(cells),len(spec),dict(d),flush=True)
            gc.collect()
    print('done',len(cells),sorted(spec),dict(d))


if __name__=='__main__':
    p=shell(__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--untie',action='store_true')
    p.add_argument('--max-pins',type=int,default=10)
    p.set_defaults(cap=6)
    run(p.parse_args())

