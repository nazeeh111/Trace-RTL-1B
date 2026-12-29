"""Development-only full processor screen for coded carry programs."""
from algebra import (CODES,LABELS,contract,gate_seeds,GATES,sha,raw,require,np,cpu,time,
     resource,Path,library,argparse,json,random,base,code as circuits)
from processor_shift import (movement_cases,combine,verify,rtl,sources,measure,
             write,recover,cells,code as processor)


def code():return sha(Path(__file__).read_bytes()+(circuits()+processor()).encode())


def whole(s,b,tree,motion):
    require(not s.side,'plain bus required')
    w=len(s.primary.word.c.result)
    net=base(w-1,tree)
    policy=cells(net,'mux',random.Random(270))
    shift=dict(movement_cases(w.bit_length()-1))[motion]
    return combine(s,b,net,policy,None,shift)


def reconstruct(s,action,lib):
    words=tuple(t.rule for t in s.modes)
    task=contract(words,action['style'],action['encoding'],lib)
    path=action['events']
    y,_=task.run([path])
    require(int(y[0,0])==action['price'],'new price')
    b=task.lower(path,y[0])
    require(sha(raw([b.cols,b.witness]))==action['seal'],'witness')
    g=whole(s,b,action['tree'],action['motion'])
    require(sha(g.binary())==action['graph'],'graph')
    return g


def make(s,lib,styles,labels,trees,motions,limit,take):
    w=len(s.primary.word.c.result)
    words=tuple(t.rule for t in s.modes)
    tasks=[()]+[(i,) for i in range(len(GATES))]
    for style in styles:
        for label in labels:
            k=LABELS.index(label)
            task=contract(words,style,k,lib)
            options=gate_seeds(task,tasks,w,limit)
            order=sorted(range(len(options)),key=lambda i:options[i][1]['proxy'])
            for i in order[:take]:
                b,q=options[i]
                seal=sha(raw([b.cols,b.witness]))
                for tree in trees:
                    for motion in motions:
                        g=whole(s,b,tree,motion)
                        tag='.'.join((style,label,str(i),tree,motion))
                        yield tag,g,dict(q,seal=seal,style=style,tree=tree,motion=motion)


def run(a):
    lib=library()
    done=set()
    for name,src in sources(a):
        previous=json.loads((a.root/(name+'.json')).read_bytes())['cfg']
        require(sha(src)==previous['source'],'source')
        done.add(name)
        s=recover(src,previous['main'],previous['other'])
        t=cpu()
        wall=time.monotonic()
        out=a.out/(name+'.json')
        out.parent.mkdir(parents=True,exist_ok=True)
        cfg=dict(engine=code(),source=previous['source'],main=previous['main'],other=previous['other'],
             styles=a.styles,labels=a.labels,trees=a.trees,motions=a.motions,limit=a.limit,take=a.take,
             map=a.map)
        rec=dict(config=cfg,actions={},metrics={})
        if out.exists():
            current=json.loads(out.read_bytes())
            require(cfg==current['config'],'changed run')
            rec['metrics']=current['metrics']
        pool={}
        for tag,g,q in make(s,lib,a.styles,a.labels,a.trees,a.motions,a.limit,a.take):
            h=sha(g.binary())
            if h not in pool:
                proof=verify(s,g)
                pool[h]=(proof,rtl(s,g))
            proof,text=pool[h]
            q.update(graph=h,proof=proof,text=sha(text),score=g.score())
            rec['actions'][tag]=q
        rec['seal']=sha(raw(rec['actions']))
        write(out,rec)
        for tag,q in rec['actions'].items():
            h=q['graph']
            b=pool[h][1]
            if a.map and h not in rec['metrics']:
                rec['metrics'][h]=measure(b,s.top)
                write(out,rec)
            x=rec['metrics'].get(h,{})
            print(name,tag,q['events'],h[:8],q['score'],x.get('area'),x.get('slack'),round(cpu()-t,3),flush=True)
        rec.update(cpu=cpu()-t,wall=time.monotonic()-wall,peak=resource.getrusage(0).ru_maxrss)
        write(out,rec)
    require(done==set(a.only),'source missing')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','root','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--trees',nargs='+',default=['bk','linear'])
    p.add_argument('--motions',nargs='+',default=['high3','reverse'])
    p.add_argument('--labels',nargs='+',choices=LABELS,default=['suppress','generate','select'])
    p.add_argument('--styles',nargs='+',default=['steady'])
    p.add_argument('--limit',type=int,default=6)
    p.add_argument('--take',type=int,default=1)
    p.add_argument('--map',action='store_true')
    run(p.parse_args())
