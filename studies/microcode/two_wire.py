"""Generate two-wire questions, decode, recheck, compare, and checkpoint.

The old arithmetic constructor, a sparse Transformer and stripped controls
all obey the same parent, program, widths, timing contract and proof.
No mapping result enters the gate writer or the structural decision.
"""
from hidden import (Task,Relation,arm,build,train,queries,torch,recover,read,library,
        sha,raw,Path,cpu,sys,json,Counter,time,resource,argparse,require,code as compiler)
from lab import (base,cells,random,reference,restore,db_open,fetch,zlib,outcome,stamp)
import subprocess
from contextlib import contextmanager


def code():return sha(Path(__file__).read_bytes()+compiler().encode())


@contextmanager
def client(name,beam=3,limit=7,extra=0):
    cmd=[sys.executable,str(Path(__file__).resolve().with_name('pair_server.py')),name,
         '--beam',str(beam),'--limit',str(limit),'--extra',str(extra)]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stdin=subprocess.PIPE) as p:
        def readone():
            line=p.stdout.readline()
            require(line,'worker terminated')
            return json.loads(line)
        greeting=readone()
        def solve(tasks):
            if not tasks:return dict(out={},cpu=0.,stats={})
            require(len(tasks)<=512,'task limit')
            p.stdin.write(raw(tasks)+b'\n')
            p.stdin.flush()
            answer=readone()
            require(set(answer['out'])==set(tasks),'different questions')
            return answer
        try:yield greeting,solve
        finally:
            p.stdin.close()
            p.wait()
        require(p.returncode==0,'failed to close decoder')


def prepare(task,width,net,a):
    forms={}
    questions={}
    for name in a.arms:
        s=build(task,width,name,net if name not in ('catalogue','static','root') else None)
        holes=list(queries(s,styles=a.styles,maximum=a.maxpins,middle=a.middle))
        forms[name]=s,holes
        questions.update({q.id:q.task for q in holes})
    return forms,questions


def rewrite(forms,search):
    # No implementation metric enters the search. Every proposal goes
    # through the independent complete function check in Hole.bind().
    offers={}
    info={}
    for name,(s,holes) in forms.items():
        offers[name]=s.block
        info[name]=dict(path=s.path,seal=sha(raw([s.block.cols,s.block.witness])),queries=len(holes))
        for j,q in enumerate(holes):
            ans=search[q.id]
            for k,program in enumerate(ans['candidates']):
                b=q.bind(program)
                h=name+'.'+str(j)+'.'+str(k)
                offers[h]=b
                info[h]=dict(query=q.id,offer=k,style=q.style,fixed=q.hole.fixed,steps=len(q.hole.steps),
                       inputs=len(q.signals),seal=sha(raw([b.cols,b.witness])))
    return offers,info


def group(r,lib,net,a):
    w=r['width']
    task=Task(Relation(restore(r),arm(r)),lib)
    return prepare(task,w,net,a)


def compile_all(r,forms,decoded,a):
    w=r['width']
    tree=base(w-1,'bk')
    style=cells(tree,'mux',random.Random(23))
    proposals,info=rewrite(forms,decoded)
    graphs={}
    verified=set()
    u,ys=reference(restore(r),w)
    for name,b in proposals.items():
        g=b.graph(w,tree,style)
        h=sha(g.binary())
        if h not in graphs:
            require(u.load(g)==ys,'incomplete proof')
            graphs[h]=g
        info[name].update(graph=h,score=g.score())
    keep={}
    for name in a.arms:
        keys=[k for k in info if k==name or k.startswith(name+'.')]
        best=min(keys,key=lambda k:info[k]['score'])
        keep[name]=best
    return dict(steps=info,best=keep,proof=dict(nodes=len(u.nodes),checked=len(graphs))),graphs


def settings(a,b,hello):
    return dict(engine=code(),book=sha(raw(b)),policy=hello['cfg'],reader=sha(a.policy.read_bytes()),
          arms=a.arms,styles=a.styles,limit=a.maxpins,middle=a.middle,measure=a.map,
          technology=stamp() if a.map else None,chunk=a.chunk)


def collect(a):
    torch.set_num_threads(1)
    b=read(a.book)
    lib=library()
    net=recover(a.policy)[0]
    with client(a.name,a.beam,a.limit,a.extra) as (hello,solve):
        cfg=settings(a,b,hello)
        d=db_open(a.out,cfg)
        print(sha(raw(cfg)),round(hello['setup'],3),flush=True)
        count=Counter()
        for i in range(a.start,a.end,a.chunk):
            stop=min(i+a.chunk,a.end)
            rows=b['parts']['train'][i:stop]
            require(len(rows)==stop-i,'missing rows')
            key=sha(raw([r['digest'] for r in rows])),'train',i
            sample=fetch(d,key)
            if not sample:
                t=cpu()
                wall=time.monotonic()
                jobs={}
                table={}
                for j,r in enumerate(rows,i):
                    forms,questions=group(r,lib,net,a)
                    jobs[j]=forms
                    table.update(questions)
                result=solve(table)
                verdicts=[]
                pool={}
                for j,r in enumerate(rows,i):
                    q,g=compile_all(r,jobs[j],result['out'],a)
                    verdicts.append(dict(q,idx=j,parent=r['digest']))
                    for k,v in q['best'].items():
                        for name in (k,v):
                            h=q['steps'][name]['graph']
                            pool[h]=g[h]
                metrics=outcome(pool) if a.map else {}
                sample=dict(rows=verdicts,decoder=result,metrics=metrics,cpu=cpu()-t,
                            wall=time.monotonic()-wall)
                with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(sample),5)))
            dec=sample['decoder']
            count.update(n=len(rows),questions=len(dec['out']),solved=dec['stats'].get('solved',0),
                    visits=sum(dec.get('experts',{}).values()),cpu=sample['cpu']+dec['cpu'],decode=dec['cpu'])
            for v in sample['rows']:
                steps=v['steps']
                for name,other in v['best'].items():
                    a0,a1=[steps[x]['score'][0] for x in (name,other)]
                    count[name]+=100*(1-a1/a0)
                    count[name+'.win']+=int(a1<a0)
            if i-a.start<3*a.chunk or (i-a.start)//a.chunk%8==7:
                print(i,{k:round(v,3) for k,v in count.items()},flush=True)
        print('total',dict(count),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('book','policy','out'):p.add_argument(key,type=Path)
    p.add_argument('name')
    p.add_argument('--arms',nargs='+',default=['static','catalogue','mapping'])
    p.add_argument('--styles',nargs='+',default=['reuse','factor'])
    p.add_argument('--middle',action='store_true')
    p.add_argument('--map',action='store_true')
    for k,v in dict(beam=3,limit=7,extra=0,start=0,end=128,maxpins=8,chunk=4).items():
        p.add_argument('--'+k,type=int,default=v)
    collect(p.parse_args())
