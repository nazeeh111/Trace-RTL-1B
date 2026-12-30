"""Memoize repeated observations in a single decision's neighborhood."""
from math import log1p
from responses import Observer, BASE, SIZE, PORT, PRICE, XOR, apply, influence
from domain import checked


class FastObserver(Observer):
    def prepare(self,pending,t):
        super().prepare(pending,t)
        self.headers = {}
        self.summaries = {}
        self.inputs = {}
        self.local = {}
        self.head = None

    def bits(self,h):
        if h not in self.summaries:
            self.summaries[h] = sum(1<<i for i in self.g.support(h))
        return self.summaries[h]

    def branch(self,pending,v):
        if v not in self.inputs:
            h = self.g.norm(v)
            prior = pending.get(h,())
            act = any(phase==int(h!=v) for kind,phase,slot in prior)
            pin = self.g.leaves.get(h,0)
            desc = (*self.structural(h),log1p(self.costs.nonlinear(h))*.25,
                    log1p(self.availability.get(h,0))*.5,int(h!=v),int(bool(prior)),
                    log1p(len(prior))*.5,int(act),int(bool(pin) and (pin^int(h!=v))&1))
            known = int(bool(prior) or h in self.g.leaves)
            self.inputs[v] = (desc,self.bits(h),known)
        return self.inputs[v]

    def base(self,pending,t,a):
        g = self.g
        op,u,v,s = a
        key = op,apply(g,t,a)
        if key not in self.headers:
            uses = pending[t]
            same = sum(phase==key[1] for kind,phase,slot in uses)
            header = (*[int(op==i) for i in range(5)],
                      PRICE[op]*.4,len(g.support(t))/7.,int(t in g.goals),
                      log1p(len(uses))*.5,int(not same),int(same==len(uses)),
                      same/len(uses),
                      *[sum(kind==i for kind,p,x in uses)/len(uses)
                        for i in [*range(5),PORT]])
            self.headers[key] = header
        row1,m,k = self.branch(pending,u)
        row2,n,l = self.branch(pending,v)
        widths = [m.bit_count(),n.bit_count()]
        if op<=XOR:
            row3 = (0,)*11
            present = 0
        else:
            row3,bits,present = self.branch(pending,s)
            widths.append(bits.bit_count())
        return (*self.headers[key],*row1,*row2,*row3,(k+l+present)/3.,
                min(widths)/7.,max(widths)/7.,(m&n).bit_count()/7.)

    def failed(self,v,c,pending,source):
        key = self.g.norm(v),c
        if key not in self.local:
            self.local[key] = super().failed(v,c,pending,source)
        return self.local[key]

    def observation(self,pending,t,a,care):
        if self.head is None:
            self.head = self.failed(t,care,pending,t)
        u,v,s = influence(self.g.m,a)
        row = (*self.base(pending,t,a),*self.head,
               *self.failed(a[1],u&care,pending,t),
               *self.failed(a[2],v&care,pending,t),
               *self.failed(a[3],s&care,pending,t))
        checked(len(row)==SIZE,'observation width')
        return row
