"""Check public inference against archived choices on the same frozen inputs.

The optional processor test requires the local source matching the
development receipt. This command never maps a proposal. It uses only
each policy's recorded preceding reports to replay its own decisions.
"""
from alu_choices import (propose,synthetic,torch,library,require,sha,raw,json,cpu,
    Path,argparse,processor)
from cohort import parents
import gzip


def replay(policy,ids,calls,generate):
    received=[]
    def reply(text,trace):
        h=trace['candidate']
        require(len(received)<3 and ids[len(received)]==h,'unrecorded adaptive submission')
        received.append(h)
        call=calls[h]
        return dict(area=call['area'],slack=call['slack'])
    adaptive=policy.endswith('_adapt')
    t=cpu()
    proposals=generate(policy,reply if adaptive else None)
    require(len(proposals)==len(ids)==3,'budget')
    require([trace['candidate'] for _,trace in proposals]==ids,'changed proposals')
    if adaptive:require(received==ids,'missing callback')
    for j,(text,v) in enumerate(proposals):
        require(text and v['rtl']==sha(text) and v['stats']['proof'] and v['stats']['queries']==60,
               'missing graph proof')
        require(v['choices']['slot']==j+1 and v['choices']['policy']==policy,
                'missing decision trace')
        if 'rtl' in calls[ids[j]]:require(calls[ids[j]]['rtl']==sha(text),'RTL changed')
    print(policy,'ok',ids[0][:12],round(cpu()-t,3),flush=True)
    return dict(hashes=ids,proofs=len(proposals),weights=proposals[0][1]['choices']['weights'])


def test(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lib=library()
    common=dict(weights=a.weights,fixed=a.fixed)
    info={}
    if a.bank:
        require(a.ledger,'provide the corresponding ledger')
        i,row=min(parents(a.bank,'transfer'),key=lambda it:it[1]['digest'])
        doc=json.loads(gzip.decompress(a.ledger.read_bytes()))
        item,=[r for r in doc['datasets']['transfer']['records'] if r['i']==i]
        require(item['parent']==row['digest'],'changed synthetic input')
        def generate(policy,callback):
            return synthetic(row,lib,policy=policy,report=callback,**common)
        methods={}
        for policy in ('policy','policy_adapt','cover','prior','hardware','small','blend_adapt','linear','linear_adapt',
                       'joint_adapt','scramble_adapt','aig_adapt','kernel_adapt','fixed','per_width'):
            methods[policy]=replay(policy,item['nominated'][policy],item['metrics'],generate)
        info['synthetic']=dict(parent=row['digest'],methods=methods)
    if a.source:
        require(a.receipt,'provide the corresponding development receipt')
        text=a.source.read_bytes()
        record=json.loads(a.receipt.read_bytes())
        require(record['source']==sha(text),'wrong processor input')
        rec,taps,proof=processor(text)
        def generate(policy,callback):
            return propose(rec,taps,proof,lib,policy=policy,report=callback,
                    panel=record['settings']['family'],auxiliary=record['settings']['auxiliary'],**common)
        methods={}
        for policy in ('policy','policy_adapt','cover','prior','hardware','blend_adapt','linear','linear_adapt','joint_adapt',
                       'scramble_adapt','aig_adapt','kernel_adapt'):
            methods[policy]=replay(policy,record['methods'][policy]['choices'],record['calls'],generate)
        info['processor']=dict(parent=sha(text),methods=methods)
    require(info,'specify synthetic and/or development input')
    print('interface',sha(raw(info)),flush=True)
    if a.out:a.out.write_bytes(raw(info)+b'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('bank','ledger','source','receipt','weights','fixed','out'):
        p.add_argument('--'+k,type=Path,required=k=='weights')
    test(p.parse_args())

