"""Check the published counterexamples to greedy synthesis and model files.

This performs identity checks, reconstruction and arithmetic only. The
fresh solver and router commands are in the accompanying instructions.
"""
from witness import (CHOICES,equal,check,config,examples,propose,load,verilog,
            MAPS,sha,raw,require,Path,json,square,contrasts,specification)
from other_maps import valid,side
from types import SimpleNamespace
import argparse

DIR=Path(__file__).resolve().parent
DATA=DIR/'results'


def read(path):return json.loads(path.read_bytes())


def mapped(q):
    require(q['met'] and q['cec'] and q['area']>0 and 0.<=q['slack']<=2.,'bad mapping')


def vertices(book,part,idx,r):
    row=book['parts'][part][idx]
    w=r['witness']
    require((w['part'],w['index'],w['parent'])==(part,idx,row),'wrong case')
    require(w['version']==sha((DIR/'witness.py').read_bytes()),'proof script version')
    a=SimpleNamespace(first=32,second=512)
    require(w['intervention']==specification(book,a),'protocol divergence')
    c=config(row,audit=True)
    data,record=examples(c)
    arms,graphs,paths=propose(c,data,a.first,a.second)
    require(record==w['steps'] and paths['selected']==w['selected'],'different chart')
    h=sha(verilog(c.g))
    require(row['hash']==sha(c.g.binary()) and set(CHOICES)==set(w['designs']),'incomplete square')
    values=dict(mapped=[],routed=[],vias=[],wires=[])
    obs={}
    for name,v in zip(CHOICES,w['values']['direct'],strict=True):
        item=w['designs'][name]
        key=arms[name]['digest']
        graph=graphs[key]
        text=verilog(graph)
        require(arms[name]==item['program'] and key==sha(graph.binary()),'program changed')
        proof=item['proof']
        require(proof['verified'] and proof['eqy'] and proof['sat'] and proof['all_outputs_defined']
            and proof['simulation']['count']==4096 and proof['spec']==proof['source']==h
            and proof['candidate']==sha(text) and not proof.get('error'),'incomplete proof')
        mapped(proof['result_impl'])
        require(len(item['layouts'])==2,'missing repeat')
        equal(*item['layouts'])
        for q in item['layouts']:
            check(q,graph,text)
            require(q['source']==row['hash'] and q['spec']==h and q['side']==side(c.g),'input')
            for k in ('area','slack','sha','cec','met'):
                require(q['result_impl'][k]==proof['result_impl'][k],'mapping mismatch')
        q=item['layouts'][0]
        values['mapped'].append(q['result_impl']['area'])
        values['routed'].append(q['physical']['area'])
        values['vias'].append(q['vias'])
        values['wires'].append(q['wire_um'])
        # Direct ABC estimates have no independent repeat here. Check
        # their hashes and arithmetic separately from the Yosys flow.
        obs[key]=dict(area=v,slack=0.)
    s=square(dict(arms=arms,measurements=obs),'rise')
    require(s['distinct']==4 and s==w['before'],'inconsistent square')
    values.update(direct=s['mapped'],estimate=s['proxy'])
    require(values==w['values'] and {k:contrasts(v) for k,v in values.items()}==w['comparison'],'deltas')
    sig=sha(raw([w['technology'],row,sha((DIR/'other_maps.py').read_bytes())]))
    require(set(w['original'])==set(MAPS)==set(r['original']),'incomplete comparison')
    areas=[]
    for name in MAPS:
        saved=w['original'][name]
        mapped(saved)
        pair=[]
        for i,d in enumerate(r['original'][name]):
            q=d['record']
            require(d==dict(protocol=sig,style=name,trial=i,record=q,digest=sha(raw(q))),'reference key')
            mapped(q['mapping'])
            for k in ('area','slack','met','constants'):
                require(q['mapping'][k]==saved[k],'reference disagreement')
            p=q['physical']
            require(p['spec']==h and p['source']==row['hash'] and p['mapped']==q['mapping']['sha']
                and p['side']==side(c.g),'reference identity')
            pair.append(p)
        require(len(pair)==2 and valid(pair),'reference repeat')
        areas.append(pair[0]['area'])
    print(part,idx,'original min',min(areas),'routed',values['routed'],'strict',
          w['comparison']['routed']['strict'])
    return values,min(areas)


def networks(folder):
    from potential import restore as potential,torch
    from negotiation import restore
    torch.set_num_threads(1)
    count=0
    base=None
    for sub in sorted(folder.iterdir()):
        if not sub.is_dir():continue
        summary=read(sub/'scores.json')
        cfg=summary['cfg']
        require(len(summary['logs'])==cfg['epochs'],'truncated run')
        if 'immediate_base' in cfg:
            require(cfg['immediate_base']==sha((folder/'joint/best.safetensors').read_bytes()),'warm start')
        for key,item in summary['checkpoints'].items():
            path=sub/(key+'.safetensors')
            require(sha(path.read_bytes())==item['sha256'],'network checksum')
            fn=potential if 'measure' in cfg else restore
            model,info=fn(path)
            require((info['precision']=='int8')==(key=='int8'),'precision')
            if key!='int8':
                require(sum(x.numel() for x in model.parameters())==cfg['parameters'],'size')
            count+=1
    print('restored',count,'networks')
    require(count>0,'no weights')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DATA)
    p.add_argument('--weights',action='store_true')
    p.add_argument('--only',choices=('train','selection'),nargs='+',default=['train','selection'])
    a=p.parse_args()
    book=load(a.root/'parents.json.gz')
    require(sha(raw(book))=='25c21806f2991afd7de3f4d0fd97908ecf6d8b132fd1d9500499b2aea6fc7d98','book')
    for part in a.only:
        train=part=='train'
        vals,ref=vertices(book,part,153 if train else 99,read(a.root/(part+'.json')))
        require(contrasts(vals['routed'])['strict']==train and (vals['routed'][3]<ref)==train,'directions')
    if a.weights:networks(DIR/'weights')


if __name__=='__main__':main()
