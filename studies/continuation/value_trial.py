"""Run the counterfactual decoder inside the same audited beam engine."""
from counterpolicy import Path,check,torch,np,sha,Counter,construct,restore,code as policy_code
from prior_bank import C,load,file_sha,runtime
import trajectories
from unittest.mock import patch

ARMS=('learn','quantized','shuffle','disable','swap','uniform','analytic','heuristic','point')


def code():
    return sha(Path(__file__).read_bytes()+(runtime.code()+policy_code()).encode())


class Advisor:
    def __init__(self,mode,sparse,compact,corrector):
        self.name=mode
        self.model=sparse.model
        self.compact=compact
        self.corrector=corrector
        self.stats=Counter()

    @torch.inference_mode()
    def score(self,batch):
        size=len(batch)
        n=len(batch[0][0])
        self.stats.update(frontiers=size,batches=1,wide=(n>8)*size)
        z,h,legal=self.compact.score(batch)
        state=C.observe(batch)
        trunk=self.model.offline(state,n).log_softmax(1).numpy()
        prior=self.model.logits(state,n).log_softmax(1).numpy()
        if self.name=='point':prior=trunk
        if self.name=='uniform':trunk=prior=z
        values=np.stack([z,trunk,prior,prior],2)
        lookup=np.concatenate([values,h],2)
        features,ids=construct(batch,lookup,self.compact.model)
        x=torch.from_numpy(features.astype(np.float32))
        active=torch.from_numpy(ids>=0)
        if self.name=='swap':
            # Keep the action set fixed. Rotate the six channels that
            # depend on expert scores among that state's legal actions.
            cols=torch.tensor([2,5,8,11,16,17])
            for i,row in enumerate(x):
                ids0=torch.where(active[i])[0]
                if len(ids0)>1:
                    row[ids0[:,None],cols]=row[ids0.roll(1)[:,None],cols]
        q=self.corrector(x,active)[0].numpy()
        if self.name=='heuristic':
            # Same look-ahead and proposal slate, compact predicted
            # length plus a small parity surcharge and a prior tie-break.
            from afterstate import PRE
            q=-features[:,:,PRE+16].astype(np.float32)-.6*features[:,:,18+72+9]+.05*features[:,:,9]
        elif self.name=='analytic':
            q=features[:,:,9].astype(np.float32)
        # Keep all legal actions accessible. On saturation of the gate
        # budget the ordinary beam mask can force an unlisted candidate.
        joint=z[:,:,None]+h
        base=joint.copy().reshape(size,-1)
        changed=0
        for i,row in enumerate(ids):
            slots=row>=0
            indices=row[slots]
            if not len(indices):continue
            check(legal[i].reshape(-1)[indices].all(),'invalid score')
            score=q[i,slots]
            changed+=int(score.argmax()!=0)
            base[i]-=base[i].max()+40.
            base[i,indices]=score-score.max()
        self.stats.update(interventions=int(active.sum()),changed=changed)
        check(np.isfinite(base).all(),'confidence')
        return np.zeros_like(z),base.reshape(joint.shape),legal


def build(spec):
    if not spec.startswith('after-'):return runtime.build(spec)
    mode,base,index,compact,net=spec[6:].split('@')
    check(mode in ARMS,'unknown mode')
    kind=dict(shuffle='permuted',disable='disabled',quantized='quantized').get(mode,'conditional')
    first,origin=runtime.build(kind+'@'+base+'@'+index)
    aux,meta=load('joint',Path(compact))
    corrector,header=restore(Path(net))
    corpus=header['meta']['config']['corpus']
    bank=corpus['bank']
    check(meta==corpus['network'] and bank['base']['base']==origin['base'] and
          bank['base']['index']==origin['index'],'different fitted priors')
    return Advisor(mode,first,aux,corrector),dict(policy='after',mode=mode,code=code(),
        primary=origin,auxiliary=meta,weight=file_sha(Path(net)),precision=header['precision'])


if __name__=='__main__':
    with patch.object(trajectories.base,'build',build):trajectories.main()

