"""Independently audit preferable processor nominations after a broad screen.

Each distinct timely winner strictly smaller than the designated starting
winner receives a direct source proof. Retain the aliases and failed proofs.
No processor or implementation files are copied into the output archive.
This is an exploratory development check, separate from the policy budget.
"""
from processor_study import (Path,json,raw,require,sha,argparse,torch,library,select,write,
     code as compiler)
from cpu_receipt import subset
from remap_controls import bridge,audit
from longcheck import allowance
import tempfile


def check(a):
    torch.set_num_threads(1)
    panel=json.loads(a.screen.read_bytes())
    require(panel['identity']['instrument']=='rtl' and panel['identity']['engine']==compiler(),
           'wrong development screen')
    before=panel['winners'][a.beyond]
    threshold=panel['measured'][before]['area']
    cfg=dict(compiler=compiler(),source=panel['identity']['source'],panel=panel['identity']['panel'],
            threshold=threshold,beyond=a.beyond,timeout=a.timeout,version=sha(Path(__file__).read_bytes()))
    aliases={}
    for k,h in panel['winners'].items():
        if not h or panel['measured'][h]['area']>=threshold:continue
        aliases.setdefault(h,[]).append(k)
    require(aliases,'no smaller winners')
    doc=dict(config=cfg,trials={})
    if a.out.exists():
        doc=json.loads(a.out.read_bytes())
        require(doc['config']==cfg,'other audit')
    lib=library()
    for h,names in sorted(aliases.items(),key=lambda item:panel['measured'][item[0]]['area']):
        src,s,rtl,actual,ref,_=select(a.source,a.screen,names[0],lib)
        require(actual==h and sha(src)==cfg['source'],'other source')
        if h not in doc['trials']:
            with tempfile.TemporaryDirectory(prefix='source-') as path:
                with allowance(a.timeout),bridge.using():
                    result=audit.audit(Path(path)/'audit',src,rtl,s.top,canonical=True)
            proof=subset(result,('source','candidate','spec','top','verified','sat','eqy','canonical',
                 'eligible','all_outputs_defined','mapping','cpu','wall'))
            for k in ('original_impl','result_impl'):
                if k in result:proof[k]=subset(result[k],('area','slack','sha','met','cec'))
            if 'simulation' in result:
                proof['simulation']=subset(result['simulation'],('count','seed','digest','exhaustive'))
            doc['trials'][h]=dict(aliases=names,proof=proof)
            write(a.out,doc)
        trial=doc['trials'][h]
        q=trial['proof']
        require(trial['aliases']==names and q.get('verified') and q['sat'] and q['eqy'] and
                q['all_outputs_defined'] and q['simulation']['count']>=4096 and
                q['candidate']==sha(rtl) and q['source']==sha(src) and
                q['original_impl']['cec'] and q['result_impl']['cec'] and
                all(q['result_impl'][k]==ref[k] for k in ('area','slack','sha')),'control proof failed')
        print(h[:12],names,ref['area'],ref['slack'],q['cpu'],flush=True)
    require(set(doc['trials'])==set(aliases),'missing or extra control')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','screen','out'):p.add_argument(k,type=Path)
    p.add_argument('--beyond',default='linear_adapt')
    p.add_argument('--timeout',type=int,default=2400)
    check(p.parse_args())

