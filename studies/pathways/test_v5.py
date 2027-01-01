"""Audit all V5 update ledgers and prove emitted Verilog with a separate miter."""
from v5 import (INDEX,BASE,PARENT,UPDATE,Writer,Path,raw,sha,check,json,cpu,
                resource,argparse,example)
from contrast import trainer,load_stripe,summary
from collections import Counter
import subprocess,tempfile


def receipts(folder):
    def read(name):return json.loads((folder/(name+'.json')).read_bytes())
    index=read('index')
    report=read('coverage')
    check(sha((folder/'index.json').read_bytes())==INDEX==report['index'] and
          index['job']==report['job']==sha(raw(read('job'))) and
          index['settings']==read('job') and index['settings']['code']==trainer(),
          'wrong trial')
    books=[]
    for i,row in enumerate(index['shards']):
        book,_=load_stripe(folder,i,index['job'])
        check(row==dict(part=i,experts=book['experts'],sha=book['sha']),'stripe mismatch')
        check(sum(x['rows'] for x in book['records'])==book['counts']['fit'],'missing source')
        books.append(book)
    stats=summary(books)
    c=stats['counts']
    p=index['parameters']
    check(p['shared']+p['per_expert']*p['experts']==p['total']==1000525006 and
          p['active']==p['shared']+p['per_expert']==1309006 and
          p['experts']==32*len(books)==c['adapted']+c['inherited'] and
          report==dict(index=INDEX,job=index['job'],peak_kib=max(b['peak'] for b in books),**stats)
          and c['changed']==index['updated'] and stats['training']['states']==c['fit']*
          index['settings']['epochs'],'ledger disagrees with update')
    print('parameters',p['total'],p['active'],'experts updated',c['adapted'],'states',c['fit'],c['dev'])


def miter(candidate):
    check(sha(candidate['rtl'].encode())==candidate['sha256'] and
          candidate['checked_assignments']==16,'incorrect receipt')
    top="""module compare(input [3:0] a, output error);
        wire [1:0] gold = {1'b0,a[0]} + {1'b0,(a[1]^a[3])} + {1'b0,a[2]};
        wire [1:0] result;
        proposal dut(a,result);
        assign error = (result != gold);
    endmodule
    """
    script=('read_verilog pair.v; hierarchy -check -top compare; proc; flatten; '
            'check -assert; opt_clean; sat -set-def-inputs -prove error 0 -verify')
    with tempfile.TemporaryDirectory() as name:
        (Path(name)/'pair.v').write_text(candidate['rtl']+top)
        proof=subprocess.run(['yosys','-Q','-T','-p',script],cwd=name,timeout=120,
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True).stdout
        check(proof.count(b'no model found: SUCCESS!')==1,'inconclusive Yosys proof')
    return candidate['sha256']


def run(a):
    t=cpu()
    receipts(a.update)
    if a.ledger:return
    writer=Writer(a.parts,a.parent,a.update,a.cache)
    packet=writer.propose(*example(),forks_only=True)
    check(packet['accepted'] is False and 0<len(packet['candidates'])<=3 and
          all(x['fork'] for x in packet['candidates']),'no verified alternative')
    verified=[miter(c) for c in packet['candidates']]
    repeated=writer.propose(*example(),forks_only=True)
    check(repeated['candidates']==packet['candidates'] and packet['trace']==repeated['trace'],
          'unstable proposal')
    # A negative control must be rejected by the independent proof.
    bad=dict(packet['candidates'][0])
    import re
    text,n=re.subn(r'assign y\[0\] = ([^;]+);',r'assign y[0] = ~(\1);',bad['rtl'])
    check(n==1,'bad control point')
    bad.update(rtl=text,sha256=sha(text.encode()))
    try:miter(bad)
    except subprocess.CalledProcessError as e:
        check(b'proof did fail' in e.stdout or b'model found: FAIL' in e.stdout,
              'negative control failed for another reason')
    else:raise ArithmeticError('accepted wrong result')
    print('independently verified',len(verified),'negative control rejected',sha(raw(verified)))
    print('cpu seconds',cpu()-t,'peak KiB',resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=int,default=64)
    p.add_argument('--parts',type=Path,default=BASE/'policy')
    p.add_argument('--parent',type=Path,default=PARENT)
    p.add_argument('--update',type=Path,default=UPDATE)
    p.add_argument('--ledger',action='store_true')
    run(p.parse_args())
