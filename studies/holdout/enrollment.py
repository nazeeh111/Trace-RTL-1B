"""Seal only verified, locally reproduced processor boundaries.

Run after cohort.py. Inputs remain in the external reconstruction
directory. Repeat the ordered proof from the original translation for
each accepted case, without consulting an implementation score.
"""
from cohort import (argparse,read,raw,save,sha,Path,HERE,ROSTER_SHA,ROSTER,acquire,
    request,source_controls,configuration,require,evidence,unconditional,code)
import math


def validate(folder,where):
    folder=folder.resolve()
    require(not folder.is_relative_to(HERE.parents[1]),'private reconstruction only')
    sources,units=configuration(where)
    acquire(folder,sources,False)
    refs=read(folder/'cases.json')
    table=read(folder/'eligibility.json')
    denied=read(folder/'exclusions.json')
    require(denied['roster']==ROSTER_SHA and denied['subjects']==len(ROSTER)==len(table)==42
            and denied['selected']==len(refs),'wrong cohort')
    costs=read(folder/'costs.json')
    positions={x['id']:x for x in refs}
    require(len(positions)==len(refs),'duplicate id')
    accepted=[]
    for name,entry,cost in zip(ROSTER,table,costs,strict=True):
        key=name['id']
        repo=name['project']
        home=folder/'screen'/key
        receipt=read(home/'report.json')
        identity=request(name,sources,units)
        require(receipt['stamp']==entry['stamp']==identity and cost['id']==key,'identity')
        require(all(math.isfinite(v) and v>=0 for k,v in cost.items() if k!='id'),'cost')
        for k,v in receipt['result'].items():require(entry[k]==v,'altered qualification')
        if 'reason' in entry:
            require(entry['reason'] and key not in positions,'unaccounted exclusion')
            if 'proof' in entry:
                require((entry['reason']=='overlap' and entry['matches'])
                        or entry['reason'].startswith('ordered boundary: '),'exclusion class')
            continue
        cfg=units[key]
        info=sources[repo]
        source_controls(folder/'raw'/repo,info,name,cfg)
        proof=entry['proof']
        case=positions[key]
        source,logs=evidence(home,entry)
        require(logs==entry['checks'] and case['file']=='inputs/'+key+'.v'
             and case['benchmark'] is True and source==(folder/case['file']).read_bytes(),'evidence')
        require(all(case[k]==proof[k] for k in ('top','sha256','input_bits','output_bits','aig_and'))
            and case['source_sha256']==info['files'][name['file']]
            and case['repository']==repo and case['group']==name['category']
            and case['family']==cfg.get('family',repo),'source metadata')
        require(unconditional(home,name,cfg,info)==entry['boundary'],'unconditional proof mismatch')
        accepted.append(case)
        print('checked',key,case['sha256'],flush=True)
    require(accepted==refs,'case order')


def receipt(folder,where):
    validate(folder,where)
    paths={'sources':where,'units':where,'previous':HERE,
           'eligibility':folder,'exclusions':folder,'cases':folder}
    out=dict(roster=ROSTER_SHA,plan=sha((HERE/'frozen.json').read_bytes()),frontend=code())
    for name,root in paths.items():out[name]=sha((root/(name+'.json')).read_bytes())
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--manifests',default=HERE,type=Path)
    p.add_argument('--write',action='store_true',help='create public hash receipts, never overwrite')
    a=p.parse_args()
    target=HERE/'enrollment.json'
    body=receipt(a.folder,a.manifests)
    if a.write:
        for root,names in ((a.manifests,['sources','units']),(a.folder,['cases','eligibility','exclusions'])):
            for k in names:
                f=k+'.json'
                save(HERE/f,read(root/f))
                require(sha((HERE/f).read_bytes())==body[k],'noncanonical JSON')
        save(target,body)
    require(read(target)==body,'not the enrolled cohort')
    print('enrollment',sha(target.read_bytes()))
