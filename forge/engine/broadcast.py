"""Split unresolved lane operations along shared internal control signals."""
from collections import Counter
from fusion import Fusion,Macro,cofactors

class Broadcast(Fusion):
    split=True
    def save(self,a,b,z):
        # Re-materializing a datapath after a guarded scalar replacement
        # can change structural IDs without changing a visible output.
        if len(a)>=5 and len(set(a))>=4 and len(set(b))>=4:
            g=self.g
            p=tuple(g.XOR(x,y) for x,y in zip(a,b))
            self.history[tuple(z)]=(tuple(a),tuple(b),tuple(g.cancel(x,y) for x,y in zip(p,z)))

    def shared(self):
        usage=Counter()
        for i in self.order:
            v=self.conn[i]
            for key in ('A','B','S'):
                for bit,count in Counter(v.get(key,())).items():
                    if bit in self.values:
                        usage[self.values[bit]&~1]+=count
        return [k for k,n in sorted(usage.items(),key=lambda x:(-x[1],x[0])) if n>=4 and k>=2][:16]

    def extract_mode(self,bases,modes):
        g=self.g
        if not self.split:return Macro(g,bases,modes,self.templates)
        result=[]
        terms=self.shared()
        for pair,ys,s in cofactors(g,bases,modes):
            if pair is not None or not g.signal(s):
                result.append((ys,s))
                continue
            if not any(y>1 for y in ys):
                result.append((ys,s))
                continue
            # A latent control is only a hypothesis. Any incomplete
            # truth-table observation is checked by the outer SAT loop.
            options=[]
            for c in terms:
                a=g.signal(s)&g.signal(c)
                b=g.signal(s)&~g.signal(c)
                if min(a.bit_count(),b.bit_count())<3:continue
                rows=[(ys,g.AND(s,c)),(ys,g.AND(s,c^1))]
                table=[r for r,*_ in cofactors(g,bases,rows)]
                if None not in table:
                    quality=sum((p|q).bit_count() for p,q in table)
                    options.append(((-quality,g.level[c>>1],c),rows))
            if options:
                result.extend(min(options)[1])
                g.hist['submodes']+=1
            else:result.append((ys,s))
        return Macro(g,bases,result,self.templates)
