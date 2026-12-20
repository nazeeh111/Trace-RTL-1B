"""Exercise the public score calculation without needing external RTL."""
from measure import stats,accepted,pick,impl
from copy import deepcopy
import unittest

def row(repo,adv,area,missing=False):
    def side(g):
        q=dict(gain=g,area=area*(1.-g) if area else None,slack=.3 if area else None)
        return dict(first=q,best=q,statuses={})
    base=side(0.)
    return dict(design=dict(repository=repo),supported=area is not None,eligible=area is not None,
                arms=dict(trace=side(adv),fixed=None if missing else base,abc=base,best3=base,best8=base))

class Metrics(unittest.TestCase):
    def test_clusters(self):
        records=[row('A',.25,80),row('A',.5,40),row('B',0.,100),row('B',0.,None)]
        a=stats(records,['trace','fixed'])
        self.assertEqual(a['eligible'],3)
        m=a['methods']['trace']['best']
        self.assertEqual(m['mean'],.1875)
        self.assertAlmostEqual(m['weighted'],40/220)
        self.assertEqual(m['interval'],[0.,.375])
        self.assertEqual(m['leave_one_out'],dict(A=0.,B=.375))
        d=a['contrasts']['trace vs fixed']['best']
        self.assertEqual((d['wins'],d['ties'],d['fallback_pairs']),(2,1,1))
        records[0]['arms']['fixed']=None
        m=stats(records,['trace','fixed'])['contrasts']['trace vs fixed']['best']
        self.assertEqual(m['missing'],1)
        self.assertAlmostEqual(m['mean'],.5/3)
    def test_proofs(self):
        old=dict(area=100.,slack=.5,sha='abc',constants={},met=True,cec=True)
        new=dict(old,area=50.,sha='def')
        base=dict(valid=True,source='original',top='f',first=dict(spec='original',interface=[]),
                  second=dict(impl=old),area=100.)
        result=dict(source='original',candidate='rewrite',top='f',verified=True,eligible=True,
            all_outputs_defined=True,sat=True,mapping='abc',spec='original',interface=[],
            original_impl=old,result_impl=new)
        replay=dict(result,eqy=True,simulation=dict(count=16))
        receipt=dict(accepted=True,verified=True,eligible=True,source='original',candidate='rewrite',
                 evidence=dict(check=result,independent=replay,accepted=True),area=50.,slack=.5,saved=.5)
        p=dict(status='checked',candidate='rewrite',source='original',verification=receipt,accepted=True,index=1)
        self.assertEqual(accepted(p,base),16)
        for change in (dict(sat=False),dict(eqy=False),dict(simulation=dict(count=0)),
                       dict(all_outputs_defined=False),dict(candidate='another'),
                       dict(result_impl=dict(new,slack=-1.,met=False)),dict(result_impl=dict(new,sha='aaa'))):
            other=deepcopy(p)
            other['verification']['evidence']['independent'].update(change)
            self.assertRaises(ValueError,accepted,other,base)
        item=dict(sha256='original')
        self.assertEqual(pick(base,item,[p,dict(p,index=2)])['selected'],1)
        self.assertEqual(pick({},item,[])['result'],'original')
        self.assertRaises(ValueError,impl,dict(new,area=float('inf')))

if __name__=='__main__':unittest.main()
