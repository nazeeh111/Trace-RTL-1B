"""Turn measured RTL variants into aligned program supervision.

Constructive gate-level counterfactuals on shared divisors. The source trace
and candidate gates are inputs. Neither an area label nor the better circuit's
wires are available at inference. Equivalence classes are merged only by
structural identity or an incremental SAT proof under free primary inputs.
"""
from pathlib import Path
import os,sys,random,hashlib,json,math,zlib,sqlite3,time,resource,argparse
from collections import Counter,defaultdict
from pysat.solvers import Solver
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT/'recover'))
from logic import truth,lit

def sha(b):return hashlib.sha256(b).hexdigest()
B=256
M=(1<<B)-1
N=12

def inputs(n):
    # Reuse the same observation bank for a given port arity. It is not a
    # unique circuit ID. The final four inputs enumerate all command codes.
    rng=random.Random(356728)
    rows=[rng.getrandbits(B-2)<<2|1 for _ in range(n)]
    for i in range(4):rows[n-4+i]=M//((1<<(1<<i))+1)<<(1<<i)
    return rows

class Arena:
    def __init__(self,n):
        self.solver=Solver(name='g4')
        self.solver.add_clause([-1])
        self.count=Counter()
        self.n=n
        self.prev=[None,0]+inputs(n)
        self.groups=defaultdict(list)
        for i in range(1,len(self.prev)):
            self.groups[self.prev[i]].append(i)
            self.groups[M^self.prev[i]].append(-i)
        self.hash={}
    def close(self):self.solver.delete()
    def equal(self,i,j):
        for p in [[i,-j],[-i,j]]:
            self.count['calls']+=1
            self.solver.conf_budget(1200)
            result=self.solver.solve_limited(assumptions=p)
            if result is None:self.count['unknown']+=1
            if result is not False:return False
        self.count['merges']+=1
        return True
    def gate(self,defs,a,b,xor=False):
        phase=1
        if xor:
            if (a<0)^(b<0):phase=-1
            a,b=abs(a),abs(b)
            if a==b:return phase
            if min(a,b)==1:return phase*max(a,b)
        else:
            if a==1 or b==1 or a==-b:return 1
            if a==-1 or a==b:return b
            if b==-1:return a
        a,b=sorted([a,b])
        k=a,b,xor
        if k not in self.hash:
            x,y=lit(self.prev,a,M),lit(self.prev,b,M)
            v=x^y if xor else x&y
            node=len(self.prev)
            self.prev.append(v)
            for clause in truth('xor' if xor else 'and',(a,b),node):
                self.solver.add_clause(clause)
            # Equal simulation words are only a *proposal* to the solver.
            same=next((i for i in self.groups[v][:4] if self.equal(i,node)),None)
            if same is None:
                same=node
                self.groups[v].append(node)
                self.groups[v^M].append(-node)
            self.hash[k]=same
        r=self.hash[k]
        if abs(r)>self.n+1:
            defs.setdefault(abs(r),(a,b,xor,int(r<0)))
        return r*phase

    def read(self,pre):
        pi,po,body=pre
        if len(pi)!=self.n or len(set(pi))!=self.n:raise ValueError('ordered input convention')
        nodes={y:(op,edges) for op,*edges,y in body}
        table={'0':1,'1':-1,**{k:i+2 for i,k in enumerate(pi)}}
        defs={}
        def AND(a,b):return self.gate(defs,a,b)
        def build(k):
            if k in table:return table[k]
            op,args=nodes[k]
            x=[build(i) for i in args]
            if op=='$_AND_':v=AND(x[0],x[1])
            elif op=='$_OR_':v=-AND(-x[0],-x[1])
            elif op=='$_NOT_':v=-x[0]
            elif op=='$_XOR_':v=self.gate(defs,x[0],x[1],True)
            elif op=='$_MUX_':
                a,b,s=x
                v=-AND(-AND(a,-s),-AND(b,s))
            else:raise ValueError(op)
            table[k]=v
            return v
        outputs=list(map(build,po))
        return defs,outputs

class Wide(Exception):pass
def extract(defs,root,shared,limit):
    used={};leaves=set()
    def visit(k):
        i=abs(k)
        if i==1:return
        if i!=root and i in shared:
            leaves.add(i)
            if len(leaves)>N:raise Wide
            return
        if i in used:return
        if len(used)>=limit or i not in defs:raise Wide
        a,b,x,phase=defs[i]
        used[i]=None
        visit(a);visit(b)
        used[i]=a,b,x,phase
    visit(root)
    return leaves,used

def program(used,leaves,root):
    wires={k:(i,0) for i,k in enumerate(leaves)}
    actions=[];valid=set()
    active=set()
    def prep(lit):
        k=abs(lit)
        if k not in wires:
            if k in active:raise Wide
            active.add(k)
            a,b,x,flip=used[k]
            i,sign=prep(a);j,inv=prep(b)
            if i==j:raise Wide
            if i>j:i,j,sign,inv=j,i,inv,sign
            op=4 if x else sign+2*inv
            if x:flip^=sign^inv
            if j<N:valid.add((i*N+j)*5+op)
            wires[k]=(N+len(actions),flip)
            actions.append((i,j,op))
            active.remove(k)
        num,invert=wires[k]
        return num,invert^int(lit<0)
    idx,inv=prep(root)
    return actions,idx,inv,sorted(valid)

def check(leaves,goal,prog):
    actions,idx,inv,valid=prog
    values=leaves.copy()
    for i,j,k in actions:
        a,b=values[i],values[j]
        z=a^b if k==4 else (a^(M if k&1 else 0))&(b^(M if k&2 else 0))
        values.append(z)
    if (values[idx]^(M if inv else 0))!=goal or not valid:raise AssertionError('program extraction')

def as_bytes(x):return x.to_bytes(B//8,'little')
def examples(pool,origin,dest,case,source,better,cnt):
    left,outputs=origin
    right,improved=dest
    primary=set(range(2,pool.n+2))
    common=(set(left)&set(right))|primary
    order=sorted(set(left)&set(right))
    rng=random.Random(589+case['seed']*991+source['v']*19+better['v'])
    rng.shuffle(order)
    sinks=set(map(abs,outputs))
    order.sort(key=lambda r:r not in sinks)
    for root in order:
        if left[root]==right[root]:continue
        cnt['alternative']+=1
        try:
            a,pa=extract(left,root,common,24)
            b,pb=extract(right,root,common,18)
            mandatory=sorted(a|b)
            if len(mandatory)>N or not 2<=len(pb)<=12:continue
            goal=pool.prev[root]
            seen={0,M,goal,goal^M}
            if min(goal.bit_count(),B-goal.bit_count())<2:continue
            for t in mandatory:
                col=pool.prev[t]
                if col in seen:raise Wide
                seen.update([col,col^M])
            # The semantic key does not contain pad columns, sample order or variant IDs.
            semantic=sha(b''.join(map(as_bytes,[min(goal,M^goal)]+sorted(min(pool.prev[t],M^pool.prev[t]) for t in mandatory))))
            extra=sorted(primary-set(mandatory));rng.shuffle(extra)
            leaves=mandatory.copy()
            for t in extra:
                if len(leaves)>=N:break
                col=pool.prev[t]
                if col in seen:continue
                leaves.append(t);seen.update([col,col^M])
            if len(leaves)!=N:continue
            rng.shuffle(leaves)
            va,vb=program(pa,leaves,root),program(pb,leaves,root)
            if va[3]==vb[3]:continue
            vals=[pool.prev[t] for t in leaves]
            check(vals,goal,va);check(vals,goal,vb)
            output=root in sinks
            meta=dict(seed=case['seed'],split=case['split'],kind=case['kind'],identity=semantic,src=source['digest'],
                      dst=better['digest'],site=[root,leaves],n=len(mandatory),output=output,source=va,better=vb,
                      gain=1-better['area']/source['area'])
            yield meta,b''.join(map(as_bytes,vals+[goal]))
        except Wide:continue

def align(case,eligible,cnt):
    records=[s for s in case['scores'] if s['digest'] in eligible and s['area']>0]
    # The primary teacher uses only complete, nonnegative STA labels.
    good=[s for s in records if s['slack'] is not None and s['slack']>=0.]
    if len(records)<2 or not good:return
    best=min(good,key=lambda s:(s['area'],-s['slack'],s['digest']))
    pairs=[s for s in records if s['slack'] is not None and s['area']>best['area']*1.002]
    if not pairs:return
    pool=Arena(len(best['pre'][0]))
    try:
        target=pool.read(best['pre'])
        for src in sorted(pairs,key=lambda s:-s['area']):
            sg=pool.read(src['pre'])
            cnt['pairs']+=1
            if sg[1]!=target[1]:cnt['unmerged_endpoints']+=1
            yield from examples(pool,sg,target,case,src,best,cnt)
    finally:
        cnt.update(pool.count);pool.close()

def read_db(path,query,*args):
    c=sqlite3.connect(f'file:{path}?mode=ro',uri=True)
    data=c.execute(query,args).fetchall()
    c.close()
    return data

def run(args):
    start=time.monotonic();t=time.process_time()
    rows=read_db(args.labels,'select record from cases where seed<? order by seed',args.stop)
    keys={k[0] for k in read_db(args.context,'select digest from records where seed<?',args.stop)}
    if not read_db(args.context,'select 1 from records where seed>=? limit 1',args.stop):
        raise ValueError('incomplete context snapshot, choose a smaller stop')
    cnt=Counter()
    db=sqlite3.connect(args.out)
    db.executescript('''create table if not exists samples(id text primary key, seed int, kind text, split text, n int, length int, data blob, info text);
create table if not exists progress(seed int primary key, code text, count text);''')
    done=set();code=sha(Path(__file__).read_bytes())
    for i,c,summary in db.execute('select seed,code,count from progress'):
        if c!=code:raise ValueError('extractor has changed')
        done.add(i);cnt.update(json.loads(summary))
    for (raw,) in rows:
        case=json.loads(zlib.decompress(raw))
        if case['seed'] in done:continue
        stat=Counter();n=0
        with db:
            for meta,packed in align(case,keys,stat):
                q=db.execute('insert or ignore into samples values (?,?,?,?,?,?,?,?)',
                             (meta['identity'],meta['seed'],meta['kind'],meta['split'],meta['n'],len(meta['better'][0]),packed,
                              json.dumps(meta,separators=(',',':'))))
                if q.rowcount:n+=1
                else:stat['duplicate']+=1
            stat['rows']=n
            db.execute('insert into progress values (?,?,?)',(case['seed'],code,json.dumps(stat)))
        cnt.update(stat)
        if case['seed']%100==99:print('root',case['seed'],dict(cnt),'cpu',round(time.process_time()-t,3),flush=True)
    print('final',dict(cnt),'cpu',time.process_time()-t,'wall',time.monotonic()-start,'peak_kib',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(db.execute('select kind,count(*),count(distinct seed),round(avg(n),2),round(avg(length),2) from samples group by kind').fetchall())
    db.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['labels','context','out']:p.add_argument(k,type=Path)
    p.add_argument('--stop',type=int,default=300)
    run(p.parse_args())
