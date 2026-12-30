"""Generate bit edits under the same 60-AIG budget as a fixed panel.

Twenty seed programs cover more than one arithmetic/readout architecture.
Five mutation rounds of eight children are guided by complete candidate
graph estimates. Only the final three submissions can request real maps.
For pure logic instructions, a pulse can invert an entire readout table.
For the factored program, per-bit output cofactors can be precomputed
where the carry is late. These mutations are exact by construction and
must still pass the independent whole-word check on submission.
"""
from variants import (Alternative,package,parse,sequence,Choice,Form,Basis,attach,
    tree_of,install,CAP,Path,sha,raw,require,code as fixed)
from ballot import Jurors,feature,np,torch,code as voting
from dataclasses import replace
import random


def code():return sha(Path(__file__).read_bytes()+(fixed()+voting()).encode())


def seeds(site):
    schemes=list(sequence('hybrid'))
    yield from schemes[:3]
    yield 'static','bk'
    for axis in (0,1):
        for k in (1,2):
            for tree in ('linear','early'):
                yield Choice(axis=axis,algebra=k),tree
        yield Form(axis=axis,algebra=1+axis),'early'
        yield Basis(axis=axis,algebra=1,order=0),'linear'
        yield Basis(axis=axis,algebra=2,order=0),'early'
        yield Basis(axis=axis,algebra=2,order=1,pulse=2),'bk'


def random_focus(x,forecast,rng):
    """Alternate area, tail-risk and opportunity tournaments."""
    mean,sd=forecast.mean,forecast.std
    gain,_=forecast.improvement([],False)
    risky=np.maximum(np.exp(mean[:,1]+sd[:,1])-2.,0)
    medium=np.maximum(np.exp(mean[:,1])-2.,0)
    scores=(mean[:,0]+.3*risky,mean[:,0]+.6*medium,-gain,mean[:,0])
    ranking=[]
    for k in range(8):
        allow=list(range(len(x.keys)))
        if k in (1,4):
            allow=[i for i,p in enumerate(x.plans) if isinstance(parse(p['cell']),Basis)]
        if k==5:
            allow=[i for i,p in enumerate(x.plans) if isinstance(parse(p['cell']),Choice)]
        allow.sort(key=lambda i:(scores[k%4][i],i))
        if k<4:ranking.append(allow[0])
        elif k==7:ranking.append(rng.choice(allow))
        else:ranking.append(rng.choice(allow[:min(6,len(allow))]))
    return ranking


def swap_value(rng,current,choices):
    return rng.choice([i for i in choices if i!=current])


def toggle(mask,site,rng):
    permitted=[i for i,t in enumerate(site.values) if not t.transition and not t.flag]
    if not permitted:return mask
    pivot=rng.choice(permitted)
    flips={pivot}
    if len(permitted)>1 and rng.randrange(2):
        axis=rng.randrange((len(site.values)-1).bit_length())
        flips.update(j for j in permitted if j>>axis&1==pivot>>axis&1)
    return mask^sum(1<<j for j in flips)


def mutate(parent,site,rng,round_id,number):
    q=parse(parent['cell'])
    tree=parent['tree']
    if isinstance(q,str):
        q=Choice(axis=number%2,algebra=max(1,number%3))
    if rng.randrange(5)==0:
        fields={k:getattr(q,k) for k in ('axis','neg','algebra','equal','last','drive')}
        q=rng.choice((Basis,Choice,Form))(**fields)
    mask=parent.get('flips',0) if isinstance(q,Choice) and not site.taps else 0
    feed=parent.get('feed') if isinstance(q,Basis) and site.d else None
    net=parent.get('network') if feed else None
    values=dict(axis=range(2),neg=range(2),algebra=range(3),drive=range(2),last=range(3))
    if any(t.flag for t in site.values):values['equal']=range(2)
    special=['tree','tree']
    if isinstance(q,Choice):
        values.update(decoder=range(4),polarity=range(2))
        if not site.taps:
            values['phasecode']=range(6)
            special+=['flips']*4
    elif isinstance(q,Form):
        values.update(implementation=range(4),logic=range(4),origin=range(4))
    else:
        values.update(order=range(8),pulse=range(3),combine=range(2))
        special+=['pulse_table']*4
        if site.d:special+=['feed']*3
    choices=list(values)+special
    for k in range(1+int(round_id==0 or rng.randrange(4)==0)):
        name=rng.choice(choices)
        if k==0 and isinstance(q,Basis) and number in (1,4):name='pulse_table'
        if name=='tree':
            tree=swap_value(rng,tree,('bk','early','published','linear'))
        elif name=='flips':
            mask=toggle(mask,site,rng)
        elif name=='feed':
            feed=swap_value(rng,feed,(None,'term','before','after','late'))
            net=rng.choice((None,None,'reverse0','reverse1','rotate1.2'))
        elif name=='pulse_table':
            tail=rng.choice((1,2,3,max(1,site.w//4),max(1,site.w//2)))
            if isinstance(q.pulse,int):table=[q.pulse]*site.w
            else:table=list(q.pulse)
            if rng.randrange(3):
                table[-tail:]=[2]*tail
                if len(set(table))==1:table[:site.w-tail]=[0]*(site.w-tail)
            else:
                j=rng.randrange(site.w)
                table[j]=swap_value(rng,table[j],range(3))
            q=replace(q,pulse=tuple(table))
        else:
            q=replace(q,**{name:swap_value(rng,getattr(q,name),values[name])})
    item=package(q,tree)
    if feed:item['feed']=feed
    if feed and net:item['network']=net
    if mask:item['flips']=mask
    return item


class Evolution(Alternative):
    def __init__(self,site,lib,*,auxiliary='keep',move='forward'):
        super().__init__(site,lib,'hybrid',auxiliary=auxiliary,move=move)
        self.features={}
        self.generation=[]

    def emit(self,recipe,**kw):
        if not recipe.get('flips'):return super().emit(recipe,**kw)
        q=parse(recipe['cell'])
        mask=recipe['flips']
        require(isinstance(q,Choice) and not self.site.taps,'incompatible phase mutation')
        block=self.block(q)
        demands=list(block.demands)
        for i,t in enumerate(block.values):
            if not(mask>>i&1):continue
            d=demands[i]
            require(not t.transition and not d.enable and d.shares and not t.flag,'constrained phase')
            inv=tuple(z^3 for z in d.display)
            demands[i]=replace(d,carry=inv,display=inv,reverse=1^d.reverse)
        block=replace(block,demands=tuple(demands))
        g=attach(self.site,block,tree_of(self.w,recipe['tree']),move=self.move,**kw)
        return install(g,self.aux,self.auxiliary)

    def insert(self,plan,ancestor):
        g=self.emit(plan)
        h=sha(g.binary())
        if h not in self.graph:
            self.graph[h]=g
            self.plan[h]=plan
            self.features[h]=feature(g)
        if self.queries<3:self.prior.append(h)
        self.history.append((plan,h))
        self.generation.append(ancestor)
        self.queries+=1
        return h

    def observe(self,models):
        keys=list(self.graph)
        return Jurors(models,np.stack([self.features[h] for h in keys]),keys,self.plan,self.prior)

    def evolve(self,guide,models,seed=29611):
        rng=random.Random(seed)
        for q,t in seeds(self.site):
            plan=package(q,t)
            if self.site.d and isinstance(q,Basis) and q.pulse!=2:
                plan['feed']='term' if q.axis==0 else 'after'
            self.insert(plan,None)
        require(self.queries==20,'seed budget')
        group={guide:models[guide]} if guide in models else {}
        for generation in range(5):
            panel=self.observe(group)
            ranking=random_focus(panel,panel.pred[guide],rng)
            for number,parent in enumerate(ranking):
                plan=mutate(panel.plans[parent],self.site,rng,generation,number)
                self.insert(plan,panel.keys[parent])
        require(self.queries==CAP and len(self.generation)==CAP,'search budget')
        return self

