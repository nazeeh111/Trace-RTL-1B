"""Recount parameters, supervision and actual V2 to V3 tensor changes."""
from pathlib import Path
import argparse,gzip,json,math
import fetch_v3 as bundle
from adapt import (check,load,weights,BASE,INDEX,part_name,expand,torch,snapshot,
    file_sha,code,Counter,sizes,raw,shared_code,load_parent)


def records(path):
    books=[json.loads((path/('e%02d.json'%i)).read_bytes()) for i in range(38)]
    return gzip.compress(raw(books),compresslevel=9,mtime=0)


def validate(folder,parts,previous,ledger):
    torch.set_num_threads(1)
    doc=json.loads((folder/'coverage.json').read_bytes())
    logs=json.loads(gzip.decompress(ledger))
    training=json.loads((folder/'metrics.json').read_bytes())
    model,meta=load(folder/'base.safetensors')
    init,first=load(folder/'initial.safetensors')
    packed,q=load(folder/'bytes.safetensors')
    check(file_sha(folder/'bytes.safetensors')=='3af9feee3be10ba4b28be85d460bba1a797ab95a945cdb1f4afa4983f46ded71'
          and file_sha(folder/'initial.safetensors')=='6236ab48cf0c589f8772a4962bfe0ac7e1e011c84a75844eca35700476c1310a',
          'changed export')
    check(q['precision']=='int8' and q['training']==meta['training'] and
          meta['training']['recipe']==training['config']==first['training'] and
          training['config']['code']==shared_code() and doc['config']['code']==code(),'training recipe')
    check(len(logs)==38 and len(training['history'])==6,'incomplete history')
    def score(t):
        z=t['valid']
        return z['hits']/z['states']+.2*z['early']/z['first']
    best=max(training['history'],key=score)
    check(best['epoch']==meta['training']['epoch']==5 and score(best)==training['best'],'model selection')
    ancestor=load_parent()
    anchor=snapshot(ancestor)
    check(sizes(model,1216)==bundle.PARAMS,'parameter count')
    for m in (model,init):
        check(all(torch.equal(anchor[k],v) for k,v in snapshot(m).items()),'expert basis changed')
    manifest=bundle.index(folder)
    counts=Counter()
    before=Counter()
    after=Counter()
    prior=bundle.header(INDEX)
    check(file_sha(INDEX)==bundle.PARENT and file_sha(BASE/'base.safetensors')==prior['base'],'parent')
    for i,book in enumerate(logs):
        name=part_name(i)
        check(book['sha']==manifest[name] and book['config']==doc['config'] and
              book['lo']==32*i and book['hi']==32*(i+1) and len(book['experts'])==32,'partition')
        if parts:
            check(file_sha(parts/name)==book['sha'] and file_sha(previous/name)==prior['shards'][i]['sha'],
                'corrupt file')
            old,new=(weights(p/name)[1] for p in (previous,parts))
            check(old.keys()==new.keys(),'unexpected tensors')
        for j,expert in enumerate(book['experts']):
            learned=bool(expert['rows'])
            epochs=expert['epochs']
            check(expert['expert']==i*32+j and len(epochs)==3*int(learned)
               and (expert['changed']>0)==learned and all(ep['states']==expert['rows'] for ep in epochs),
               'unaccounted expert')
            if parts:
                def decode(table):
                    return expand({k:v[j] for k,v in table.items()},anchor)
                a,b=decode(old),decode(new)
                check(0<sum(v.numel() for v in b.values())==bundle.PARAMS['per_expert'],'width')
                check(sum(int((a[k]!=v).sum()) for k,v in b.items())==expert['changed'],
                    'different update')
                if not learned:check(all(torch.equal(v[j],new[k][j]) for k,v in old.items()),'inheritance')
            before.update(expert['before'])
            after.update(expert['after'])
            counts.update(rows=expert['rows'],trained=int(learned),inherited=int(not learned),
                changed=expert['changed'],updates=sum(e['steps'] for e in epochs))
        counts.update(cpu=book['cpu'],wall=book['wall'])
    check(counts==doc['counts'] and before==doc['before'] and after==doc['after'],'totals')
    cpu=sum(r[k]['cpu'] for r in training['history'] for k in ('fit','valid'))
    print('ledger',dict(counts),'shared_cpu',round(cpu,2),'peak_kib',max(b['peak'] for b in logs))
    print('validation',before['hits'],after['hits'],after['states'])
    if parts:print('all 1,216 expert tensors compared with V2')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export',type=Path,help='directory with training receipts')
    p.add_argument('--parts',type=Path)
    p.add_argument('--previous',type=Path,default=BASE/'policy')
    p.add_argument('--folder',type=Path,default=bundle.ROOT)
    args=p.parse_args()
    target=args.folder/'ledger.json.gz'
    data=records(args.export) if args.export else target.read_bytes()
    validate(args.folder,args.parts,args.previous,data)
    if args.export:
        with target.open('xb') as f:f.write(data)
