"""Recover hidden wire functions and exact sensitivity from V4 teaching paths.

Keep the original V4 separation by input source and relation. A label
is the truth table of an internal signal consumed by a later gate. Another
label consists of the rows on which inverting just that wire, replaying
the remaining gates and examining the joint output refutes the program.
No output-independent don't-care assumption enters the search.
"""
from witness import (Path,STUDY,sha,raw,check,task,np,cpu,resource,Counter,defaultdict,
    freeze,read,Problem,Solution,argparse,json,open_source,pool,payload_hash,origin,
    peer,invariant,contract,overlap,digest_db,portable,sqlite3,zlib)
from teaching import frontier,suffix
from specification import signal,parts,step,signed
from proposals import solution
import witness


def code():
    return sha(Path(__file__).read_bytes()+witness.code().encode())


def hidden(p,w,audit=False):
    w.verify(p)
    m=p.mask
    n=len(p.inputs)
    uses={v for a,b,k in w.gates for v in (a,b)}
    log=[]
    table=list(p.inputs)
    for g in w.gates:table.append(step(*g,table,m))
    seen={0,*[signed(x,m) for x in p.inputs]}
    for i in range(n,len(table)):
        if i not in uses:continue
        x=table[:i]+[table[i]^m]
        for g in w.gates[i-n+1:]:x.append(step(*g,x,m))
        a,b=[signal(r,x,m) for r in w.roots]
        fails=sum(v&~u for v,u in zip(parts(a,b,m),p.allowed,strict=True))
        if audit:
            # Independent scalar replay checks every counterexample bit.
            for row in range(m.bit_length()):
                if not (m>>row)&1:continue
                v=[(x>>row)&1 for x in p.inputs]
                for l,r,k in w.gates:
                    h=v[l]^v[r] if k==4 else int(v[l]==(1-(k%2)) and v[r]==(1-(k//2)))
                    v.append(h^int(len(v)==i))
                j=sum(((v[z//2] if z>=0 else 0)^(z%2))<<b for b,z in enumerate(w.roots))
                check(((p.allowed[j]^fails)>>row&1)==1,'inconsistent inversion rows')
        value=signed(table[i],m)
        if value in seen:continue
        log.append((value,fails))
        seen.add(value)
    return sorted(log)


def eligible(db,end):
    # Same global fit/validation exclusion as the fitted experts. Expert
    # assignment depends only on the question, so a state can occur
    # in one stripe only. Preserve the original first-occurrence filter.
    parents,tags=overlap(db,1024)
    selected=defaultdict(dict)
    total=Counter()
    known=set()
    for role in ('fit','dev'):
        for i,h,b in db.execute('select i,digest,body from records where i<? order by i,part,n',(end,)):
            if (i//8%5==4)!=(role=='dev'):continue
            check(sha(b)==h,'changed lesson')
            for _,row in json.loads(zlib.decompress(b)):
                key,tag,sig=row[-3:]
                if role=='dev' and (key in parents or tag in tags):continue
                if sig in known:continue
                known.add(sig)
                check(sha(raw(row[0][:2]))==sig,'state ID')
                selected[i][sig]=(key,tag,row[0][3])
                total[role]+=1
    if end==1024:check(total==Counter(fit=90209,dev=10831),'wrong partition '+str(total))
    return selected


def recover(r,more,selection,audit):
    i=r['i']
    check(i==more['i'] and payload_hash(r)==more['source'],'broken pairing')
    found=set()
    tally=Counter()
    tally.update(states=len(selection))
    rows=[]
    for row,ext in zip(r['rows'],more['groups'],strict=True):
        key=sha(raw(row['profile'][:2]))
        check(key==ext['key'],'changed root')
        p,offers=pool(row,r,ext,more)
        by=defaultdict(dict)
        qs={}
        for w,(kind,j,area,slack) in offers.items():
            for t,q,_,_ in frontier(p,w):
                sig=sha(raw([q.inputs,q.allowed]))
                if sig not in selection or key!=selection[sig][0]:continue
                found.add(sig)
                if sig not in qs:
                    v,_=contract(q,q.inputs,False)
                    check(v and invariant(len(q.inputs),v.allowed)==selection[sig][1],'relation signature')
                    qs[sig]=q
                tail=suffix(p,w,t,q)
                check(0<=slack<=2 and area>=0 and tail.verify(q)==tail,'target solution')
                # Price refers to the original physical implementation of
                # this continuation in its parent, including the prefix.
                signals=hidden(q,tail,audit and i==0)
                record=(portable(tail),signals,area,slack,kind,j,t)
                if tail not in by[sig] or area<by[sig][tail][2]:by[sig][tail]=record
        for sig,programs in by.items():
            q=qs[sig]
            items=list(programs.values())
            initial=selection[sig][2]
            if not any(v[1] for v in items):tally['no_hidden']+=1;continue
            check(q.mask==(1<<q.mask.bit_length())-1 and q.mask.bit_length()<=256,'non-contiguous domain')
            tally.update(used=1,roots=int(initial==0),candidates=len(items),
                         priced=int(len({v[2] for v in items})>1),multiples=int(len(items)>1))
            tally['rows'+str(q.mask.bit_length())]+=1
            for _,sigset,*_ in items:
                tally['max'+str(len(sigset))]+=1
                for x,y in sigset:
                    tally.update(wires=1,sensitive=y.bit_count(),bits=q.mask.bit_length(),
                                 inactive=int(not y),critical=int(y==q.mask))
                    check(x>0 and x==signed(x,q.mask) and y&~q.mask==0,'phase or sensitivity')
            rows.append([sig,key,initial,q.inputs,q.allowed,items])
    check(found==set(selection),'missing state')
    return dict(rows=sorted(rows),tally=dict(tally))

def initialize(path,cfg):
    db=sqlite3.connect(path)
    with db:
        db.executescript('''create table if not exists config(i integer primary key,body blob);
        create table if not exists batches(i integer primary key,digest text,body blob);''')
        db.execute('insert or ignore into config values(0,?)',(raw(cfg),))
        check(db.execute('select body from config where i=0').fetchone()[0]==raw(cfg),'different run')
    return db


def obtain(db,i):
    pair=db.execute('select digest,body from batches where i=?',(i,)).fetchone()
    if pair is None:return None
    h,b=pair
    check(h==sha(b),'broken record')
    return json.loads(zlib.decompress(b))


def insert(db,i,data):
    b=zlib.compress(raw(data),3)
    with db:db.execute('insert into batches values(?,?,?)',(i,sha(b),b))


def digest(db):
    h=db.execute('select body from config where i=0').fetchone()[0]
    return sha(h+raw(db.execute('select i,digest from batches order by i').fetchall()))


def run(a):
    freeze()
    start=cpu()
    d=a.root/'outcomes'
    source,orig=open_source(d/'out79.sqlite')
    added,addon=open_source(d/'peer83.sqlite')
    lessons,head=open_source(d/'lessons83.sqlite')
    check(orig['version']==origin() and addon['code']==peer() and
          head['prior']==sha(raw(orig)) and head['teacher']==sha(raw(addon)),
          'different source evidence')
    cohort=digest_db(lessons,1024)
    check(json.loads((STUDY/'outcomes/results/full87/job.json').read_bytes())['corpus']==cohort,
          'wrong teacher')
    allowed=eligible(lessons,a.stop)
    print('states',sum(map(len,allowed.values())),round(cpu()-start,4),resource.getrusage(0).ru_maxrss,flush=True)
    cfg=dict(teacher=cohort,source=code(),stop=a.stop,audit=a.audit)
    db=initialize(a.output,cfg)
    totals={k:Counter() for k in ('fit','dev')}
    for i in range(0,a.stop,8):
        record=obtain(db,i)
        if record is None:
            data=recover(read(source,i),read(added,i),allowed[i],a.audit)
            insert(db,i,data)
            record=obtain(db,i)
        check(record['tally']['states']==len(allowed[i]) and len(record['rows'])==record['tally']['used'],
              'bad recovery')
        k='dev' if i//8%5==4 else 'fit'
        totals[k].update(record['tally'])
        if i%32==0:
            print(i,{k:c['used'] for k,c in totals.items()},round(cpu()-start,4),
                  resource.getrusage(0).ru_maxrss,flush=True)
    for k,c in totals.items():print(k,dict(c))
    print('labels',digest(db),round(cpu()-start,4),resource.getrusage(0).ru_maxrss,flush=True)
    for handle in (db,source,added,lessons):handle.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--audit',action='store_true')
    ap.add_argument('--stop',type=int,default=1024)
    a=ap.parse_args()
    check(0<a.stop<=1024 and a.stop%8==0,'range')
    run(a)
