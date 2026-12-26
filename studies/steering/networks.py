"""Learned and algorithmic proposal families for the same extraction engine.

Each family offers the same number of word and site decisions. The
baseline sees the same extracted tables and control encodings. A larger
intermediate network can still supply a useful internal function.
"""
from routing import Path,np,sha,raw,emit,verify,check
from oracle import trace
from slices import choose,fingerprint,load
from routing import Graph
from alternatives import build,risk,summary,version as compiler
from planning import search,restore as planner,version as planning
from transport import restore as switch
from relink import predict,construct,version as relink
from exemption import offer,restore as repair,version as corrections
from chooser import file_sha,torch
from collections import Counter
import time

HERE=Path(__file__).resolve().parent
SHARED=(('together','wire'),('support','dense'),('support','explicit'),('economy','spatial'))
EXTRA=('lift','trajectory','links','latent')
MODEL={'trajectory':('rollcost29',planner),'links':('fulltra30',switch),'latent':('analog31',repair)}
MODES=('analytic','trained','shuffled','initial','monotone','trajectory','links','latent')


def code():
    return sha(Path(__file__).read_bytes()+(fingerprint()+compiler()+planning()+relink()+
               corrections()).encode()+(HERE/'word_program.py').read_bytes())


class Generator:
    def __init__(self,mode,root=HERE/'results'):
        check(mode in MODES,'unknown generator')
        self.net={}
        self.info=dict(mode=mode,code=code(),weights={})
        self.shuffled=mode=='shuffled'
        for key,(folder,read) in MODEL.items():
            if mode=='analytic' or mode in MODEL and mode!=key:continue
            path=root/folder/('initial.safetensors' if mode=='initial' else 'int8.safetensors')
            net,info=read(path)
            self.net[key]=net
            self.info['weights'][key]=dict(hash=file_sha(path),precision=info['precision'])

    def complete(self,t):
        proposals={}
        graphs={}
        details={}
        def add(label,g,event):
            h=sha(g.binary())
            profile=summary(g)
            proposals[label]=g
            graphs[h]=g
            details[label]=dict(graph=h,cost=risk(profile),size=profile['size'],**event)
        for label,row,g in build(t,methods=SHARED):
            if g is None:g=graphs[row['graph']]
            add(label,g,dict(expanded=row['expanded']))
        (v,plan)=min(trace(t.data)[0])
        add('lift',verify(t,emit(t,plan)),dict(price=v))
        programs,count=search(t,self.net.get('trajectory'),shuffled=self.shuffled,
                              monotone=self.info['mode']=='monotone')
        r=programs[0]
        add('trajectory',verify(t,emit(t,r['plan'])),dict(increases=r['increases'],steps=count['programs']))
        # Solve the entire residual subproblem after each proposed switch.
        if t.selectors>1:
            wiring=predict(self.net.get('links','reuse'),t,self.shuffled)
            candidates=[]
            for pivot,p in enumerate(wiring):
                g,note=construct(t,pivot,p)
                candidates.append((risk(summary(g)),g,note))
            cost,g,steps=min(candidates,key=lambda q:q[0])
            add('links',g,dict(decoder=steps['decoder'],pivots=len(wiring)))
        else:add('links',proposals['lift'],dict(pivots=0))
        # Force even a large hidden+repair network to be considered by the
        # common merger. A local increase need not mean global rejection.
        trials,tried=offer(t,self.net.get('latent','strong'),self.shuffled,force=True)
        g,record=trials[0]
        note=record['plan']
        add('latent',g,dict(mask=note['mode'],count=tried,repairs=note.get('disagreements',0)))
        return proposals,details

    def generate(self,graph):
        start=time.process_time()
        candidates,work=choose(graph)
        labels=[a+'-'+b for a,b in SHARED]+list(EXTRA)
        choices={name:[] for name in labels}
        stats=dict(cuts=work,seen=len(candidates),regions=[],offers=[],cap=0)
        regions=[]
        for r in candidates:
            t=r.table
            # Bound both the case table and the number of solver states.
            bound=(1<<t.selectors)*t.width
            if t.inputs>480 or bound>8192 or stats['cap']+bound>12288:continue
            stats['cap']+=bound
            proposals,details=self.complete(t)
            for tag in labels:choices[tag].append(proposals[tag])
            regions.append(r)
            stats['regions'].append(dict(selectors=t.selectors,lanes=t.width,removed=len(r.removed),
                                         actions=details))
        stats['selected']=len(regions)
        words=[]
        known={sha(graph.binary())}
        if regions:
            for tag in labels:
                # Replay every local solution before inserting gates.
                cand=integrate(graph,regions,choices[tag])
                mark=sha(cand.binary())
                accepted=mark not in known and 0<cand.score()[0]<=min(30000,3*graph.score()[0])
                stats['offers'].append(dict(label=tag,graph=mark,size=cand.score(),inserted=accepted))
                if not accepted:continue
                words.append(('word-'+tag,cand))
                known.add(mark)
        stats.update(unique=len(words),seconds=time.process_time()-start)
        return words,stats


def integrate(graph,regions,candidates):
    """Handle new cross-lane uses without assuming a common topological cut.

    A guessed table entry can introduce a leaf originating later than its
    original consumer. Build an immutable source cone for such a reference
    rather than making a cycle in the substituted graph. Unused copies are
    pruned. All retained copies are included in the priced circuit.
    """
    dst=Graph(graph.n)
    source=list(range(0,2*graph.n+1,2))
    changed=source.copy()
    def edge(values,lit):return values[lit>>1]^(lit&1)
    for a,b in graph.gates[graph.n+1:]:
        source.append(dst.AND(edge(source,a),edge(source,b)))
    results={}
    for reg,alt in zip(regions,candidates,strict=True):
        verify(reg.table,alt)
        cache={0:0}
        for out,j in zip(alt.out,reg.roots,strict=True):
            check(graph.n<j<len(source) and j not in results,'invalid region')
            results[j]=(reg,alt,cache,out)
    def construct(reg,alt,cache,lit):
        i=lit>>1
        if i not in cache:
            if i<=reg.table.inputs:
                pos=reg.leaves[i-1]
                val=changed[pos] if pos<len(changed) else source[pos]
            elif i<=alt.n:val=source[reg.controls[i-reg.table.inputs-1]]
            else:
                a,b=alt.gates[i]
                val=dst.AND(construct(reg,alt,cache,a),construct(reg,alt,cache,b))
            cache[i]=val
        return cache[i]^(lit&1)
    for j,(a,b) in enumerate(graph.gates[graph.n+1:],graph.n+1):
        val=construct(*results[j]) if j in results else dst.AND(edge(changed,a),edge(changed,b))
        changed.append(val)
    dst.out=[edge(changed,v) for v in graph.out]
    return dst.prune()
