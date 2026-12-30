"""An expanded family of ALU implementations with a common, bounded budget.

The original panel is preserved for calibration and for experiments
without signed rows. A different 60-member panel can substitute some
of the cofactor choices with row-based implementations. Input adapters
and any fully independent A+B replacement are shared by all controls
for a given panel.
"""
from signed_rows import (Form,Signed,Choice,Dual,Field,Site,attach,tree_of,
    verify_all,companion,install,Path,sha,raw,require,product,reference,code as signed)
from cohort import CAP,recipes,code as base_code
from response_basis import Basis,Factored,code as factoring
from motion import create as inject,code as injection
from dataclasses import astuple


def code():return sha(Path(__file__).read_bytes()+(signed()+base_code()+factoring()+injection()).encode())


def sequence(family):
    if family=='original':
        yield from recipes()
        return
    cases=list(recipes())
    yield from cases[:20]
    if family=='expanded':
        yield from cases[20:32]
        yield from cases[-4:]
        for i,(axis,k,tree) in enumerate(product((0,1),(1,2),('linear','early','bk'))):
            for origin in (1,2):
                yield Form(axis=axis,algebra=k,origin=origin,last=i%3,
                          implementation=(0,1,3)[(i+origin)%3]),tree
    elif family=='travel':
        for axis,k,tree in product((0,1),(1,2),('linear','early')):
            yield Choice(axis=axis,algebra=k),tree
        for j,(axis,k,tree) in enumerate(product((0,1),(1,2),('linear','early','bk','published'))):
            for rank in (0,1):
                yield Basis(axis=axis,neg=(j//4)%2,algebra=k,order=rank,last=j%3,pulse=j%3),tree
    elif family=='hybrid':
        for k,(axis,algebra) in enumerate(product((0,1),(1,2))):
            for tree in ('linear','early','published'):
                yield Choice(axis=axis,algebra=algebra),tree
        for k,(axis,algebra) in enumerate(product((0,1),(1,2))):
            yield Form(axis=axis,algebra=algebra,origin=1+k%2,implementation=k%2),'early'
        for j,(axis,k,tree) in enumerate(product((0,1),(1,2),('linear','early','bk'))):
            for rank in (0,1):
                yield Basis(axis=axis,neg=rank*(j%2),algebra=k,order=rank,
                            last=j%3,pulse=rank*(1+j%2),combine=(j+rank)%2),tree
    elif family=='basis':
        for j,(axis,neg,k,tree) in enumerate(product((0,1),(0,1),(1,2),('linear','early','bk','published'))):
            yield Basis(axis=axis,neg=neg,algebra=k,last=j%3,
                        order=(j//3)%2,pulse=j%3,combine=j%2),tree
        for j,(axis,k,tree) in enumerate(product((0,1),(1,2),('linear','early'))):
            yield Basis(axis=axis,algebra=k,order=2+j%2,pulse=0),tree
    elif family=='signed':
        for j,(axis,neg,k,tree) in enumerate(product((0,1),(0,1),(1,2),('linear','early','bk','published'))):
            q=Form(axis=axis,neg=neg,algebra=k,origin=1+(j//3)%2,last=j%3,
                   implementation=(0,1,3)[j%3],logic=j%2)
            yield q,tree
        for j,(axis,k,tree) in enumerate(product((0,1),(1,2),('linear','early'))):
            yield Form(axis=axis,algebra=k,origin=1+j%2,implementation=0),tree
    else:raise ValueError('unknown panel')


def parse(cell):
    if isinstance(cell,str):return cell
    if cell[-1]=='signed':return Form(*cell[:-1])
    if cell[-1]=='basis':return Basis(*cell[:-1])
    return Choice(*cell)


def package(q,t):
    suffix={Form:('signed',),Basis:('basis',)}.get(type(q),())
    cell=q if isinstance(q,str) else astuple(q)+suffix
    return dict(cell=cell,tree=t)


class Alternative(Field):
    def __init__(self,site,lib,family='expanded',*,auxiliary='keep',move='forward'):
        super().__init__(site,lib)
        self.family=family
        self.aux=companion(site) if site.rec and auxiliary!='keep' else None
        self.auxiliary=auxiliary
        self.move=move

    def block(self,name):
        if isinstance(name,Form):
            return Signed.construct(self.site.values,name)
        if isinstance(name,Basis):
            return Factored.construct(self.site.values,name)
        return super().block(name)

    def emit(self,recipe,**kw):
        q=parse(recipe['cell'])
        if 'feed' in recipe:
            g=inject(self.site,q,recipe['tree'],recipe['feed'],recipe.get('network'))
        else:
            g=attach(self.site,self.block(q),tree_of(self.w,recipe['tree']),move=self.move,**kw)
        return install(g,self.aux,self.auxiliary)

    def explore(self):
        for q,t in sequence(self.family):
            plan=package(q,t)
            if self.family=='travel' and isinstance(q,Basis):
                require(self.site.d,'travel panel requires shifts')
                j=self.queries-28
                plan['feed']=('term','after','term','before','term','late','term','after')[j%8]
                if j%4==3:plan['network']='reverse0'
            g=self.emit(plan)
            h=sha(g.binary())
            self.graph[h]=g
            self.plan.setdefault(h,plan)
            if self.queries<3:self.prior.append(h)
            self.history.append((plan,h))
            self.queries+=1
        require(self.queries==CAP and len(self.prior)==3,'submission budget')
        return self

    def check(self,keys):
        if not self.site.rec:
            yield from super().check(keys)
            return
        for h in keys:
            g=self.emit(self.plan[h])
            require(sha(g.binary())==h,'changed reconstruction')
            yield h,verify_all(self.site,g,self.aux)

