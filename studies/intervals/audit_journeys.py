"""Recompute stopped and active scores, optionally re-prove every graph.

With --policy, regenerate every first decision before its terminal graph
and replay the second decisions using only portable inference weights.
No measurements enter that replay.
"""
from audit_results import (
    Path, argparse, gzip, json, raw, read, require, sha, substrate, verify_weights,
)
from journey_report import REFS, detail, exclude_stop, validate_offers
import sqlite3


def run(a):
    verify_weights(a.directory)
    path = a.directory/'journeys'
    result = read(path/'results.json')
    archive = (path/'receipts.json.gz').read_bytes()
    require(sha(archive)==result['audit_sha256'],'altered results')
    payload = json.loads(gzip.decompress(archive))
    cfg,rows = payload['config'],payload['records']
    book = json.loads(gzip.decompress(a.book.read_bytes()))
    require(cfg==result['settings'] and cfg['fold']=='train' and cfg['book']==sha(raw(book))
            and cfg['start']==3712 and cfg['end']==3800 and cfg['cap']==3
            and cfg['proposal_seconds']==180 and cfg['rtl_every']==19
            and cfg['protocol']==sha((a.directory/'TRIAL_PLAN.md').read_bytes()),
            'different study')
    require([v['index'] for v in rows]==list(range(3712,3800)), 'incomplete records')
    require(result['receipts']==sha(raw([v['plan']['seal'] for v in rows])) and
            result['first_receipts']==sha(raw([v['plan']['pledge'] for v in rows])),
            'altered commitments')
    if a.proof or a.policy:
        from journey_trial import (
            code, lab, library, models, plan, reconstruct, stamp, torch, validate,
        )
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        lib = library()
        require(code()==cfg['engine'] and stamp()==cfg['technology'],'different experiment')
    if a.policy:
        players,tables,price,weights = models(a.directory/'models',cfg['book'])
        require(weights==cfg['weights'],'changed policy')
        db = sqlite3.connect(':memory:')
        db.execute('create table firsts (idx integer primary key, item blob)')
    count = rtl = 0
    for v in rows:
        rec = v['plan']
        idx = v['index']
        row = book['parts']['train'][idx]
        require(v['nodes']>0 and rec['parent']==row['digest'] and rec['width']==row['width'],
                'foreign parent')
        validate_offers(rec,full=a.proof or a.policy)
        addresses = set()
        for arm in rec['offers'].values():
            ids = {t['graph'] for t in arm}
            require(1<=len(arm)<=3 and len(ids)==len(arm),'proposal cap')
            addresses.update(ids)
        check_rtl = (idx-cfg['start'])%cfg['rtl_every']==0
        require(set(v['metrics'])==addresses and set(v['rtl'])==(addresses if check_rtl else set()),
                'missing measurements')
        require(all(t.get('cec') or 'error' in t for t in v['rtl'].values()),
                'missing mapped equivalence')
        count += len(addresses)
        rtl += len(v['rtl'])
        if a.policy:
            derived = plan(row,lib,players,tables,price,db,idx)
            require(rec['pledge']==derived['pledge'] and rec['seal']==derived['seal'],
                    'different decisions on replay')
        if a.proof:
            values,pool = reconstruct(row,lib,rec)
            require(set(pool)==addresses and validate(values,row['width'],pool)>0,'BDD replay')
            for h,item in v['rtl'].items():
                if item.get('cec'):
                    require(sha(lab.verilog(pool[h]))==item['candidate'] and
                            sha(lab.verilog(pool[rec['anchor']]))==item['spec'],'changed Verilog')
    for kind in ('metrics','rtl'):
        active = [v for v in rows if v[kind]]
        expected = substrate(exclude_stop(active),kind,'delayed',REFS)
        expected['journeys'] = detail(active,kind)
        require(raw(expected)==raw(result[kind]), 'incorrect paired score')
    print(len(rows),'parents',count,'graphs',rtl,'emitted',
          'policies replayed' if a.policy else '', 'BDD checked' if a.proof else '')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--book',type=Path,default=Path('studies/microcode/banks52.json.gz'))
    p.add_argument('--proof',action='store_true')
    p.add_argument('--policy',action='store_true')
    run(p.parse_args())
