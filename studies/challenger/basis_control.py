"""A deliberately simple, post-hoc processor control.

Use the first orientation, first carry polarity and first solved Boolean
basis for each of three topologies on the hybrid 60-slot panel. Selected
after observing Amber development results. No trained model, real timing
report, source name or design-specific case distinction is used to rank
solutions on subsequent designs.
"""
from alu_choices import Constructor,Path,sha,raw,require,Site,library,processor,torch,json,argparse


SLOTS=(36,38,40)


class BasisFirst(Constructor):
    def __init__(self,*,auxiliary='keep'):
        super().__init__('hardware',panel='hybrid',auxiliary=auxiliary)
        self.policy='basis_first'

    def plan(self,f):
        require(f.site.rec and f.family=='hybrid','requires recovered processor and hybrid panel')
        result=[]
        for j,k in enumerate(SLOTS):
            plan,h=f.history[k]
            expected=(0,0,1,0,0,j,0,0,j%2,'basis')
            require(plan['cell']==expected and plan['tree']==('linear','early','bk')[j],
                    'unexpected constructor order')
            result.append(h)
        return result,None

    def submit(self,*args,**kwargs):
        items=super().submit(*args,**kwargs)
        control=sha(Path(__file__).read_bytes())
        for slot,(_,entry) in zip(SLOTS,items,strict=True):
            entry['choices'].update(control_sha256=control,control_slot=slot)
        return items


def replay(a):
    """Reuse existing measured RTL only if all three submitted hashes agree."""
    torch.set_num_threads(1)
    source=a.source.read_bytes()
    evidence=json.loads(a.receipt.read_bytes())
    require(sha(source)==evidence['source'] and evidence['settings']['family']=='hybrid','wrong screen')
    rec,taps,proof=processor(source)
    items=BasisFirst(auxiliary=evidence['settings']['auxiliary']).submit(
            Site.recovered(rec,taps),library(),normalizations=proof.get('rewrites',0))
    submitted=[]
    for text,entry in items:
        require(text and entry['choices']['seal']==evidence['panel'] and entry['stats']['proof'],
                'candidate verification')
        h=entry['candidate']
        v=evidence['calls'][h]
        require(sha(text)==v['rtl']==entry['rtl'],'different implementation')
        submitted.append(h)
    timely=[h for h in submitted if evidence['calls'][h]['slack']>=0]
    winner=min(timely,key=lambda h:evidence['calls'][h]['area'],default=None)
    report=dict(source=evidence['source'],panel=evidence['panel'],choices=submitted,winner=winner,
               slots=SLOTS,implementation=sha(Path(__file__).read_bytes()),post_hoc=True)
    a.out.write_bytes(raw(report)+b'\n')
    print('basis_first',winner,[evidence['calls'][h]['area'] for h in submitted],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','receipt','out'):p.add_argument(k,type=Path)
    replay(p.parse_args())

