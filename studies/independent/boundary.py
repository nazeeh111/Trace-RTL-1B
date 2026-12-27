"""Verify ordered-case semantics across translation, export and proof.

Check the source after removing synthesis hints on both sides. A mismatch
or missing evidence prevents delivery even if the downstream solver passes.
"""
from rebuild_panel import (ROOT,Path,require,save,read,raw,sha,acquire,checked,name,
                           ROSTER,re,sys,time,tempfile,cpu,argparse,yosys)
from qualification import prove,screen

HINT=re.compile(rb'\(\*\s*full_case\s*,\s*parallel_case\s*\*\)')
COMMENT=re.compile(rb'//\s*synopsys\s+parallel_case[ \t]*(?=\r?\n)')
DANGER=re.compile(rb'(?i)\b(parallel_case|full_case|translate_off|translate_on|assume|restrict)\b')


def strip(data):
    text,a=HINT.subn(b'',data)
    text,b=COMMENT.subn(b'',text)
    require(not DANGER.search(text),'unhandled assumption or directive')
    return text,a,b


def examine(home,stage,item,case,cfg,info):
    top=case['top']
    proof=read(home/'report.json')['result']['proof']
    is_sv=proof['engine']=='sv2v'
    unit='fixed.v' if is_sv else checked(item['file'])
    original=(home/unit).read_bytes()
    require(sha(original)==proof['translation'] and
            (is_sv or sha(original)==case['source_sha256']),'source binding')
    raw_shell=(home/'shell.v').read_bytes()
    require(sha(raw_shell)==case['sha256'],'shell binding')
    origin,h,c=strip(original)
    shell,x,y=strip(raw_shell)
    require(not x and shell==COMMENT.sub(b'',raw_shell),'different downstream spec')
    path=stage/unit
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(origin)
    include=[]
    if not is_sv:
        include=cfg.get('include',[])
        for f in cfg.get('support',[]):
            data=(home/checked(f)).read_bytes()
            require(sha(data)==info['files'][f] and strip(data)[0]==data,'dependency mismatch')
            target=stage/f
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(data)
    (stage/'shell.v').write_bytes(shell)
    paths=' '.join('-I'+checked(p) for p in include)
    begin=f'''read_verilog -noautowire {paths} {unit}
hierarchy -check -top {top}
proc -norom
flatten
check -assert
'''
    yosys(stage,'ordered',begin+'write_json origin.json\n')
    pins=screen(read(stage/'origin.json')['modules'][top])
    require(pins==proof['interface'],'ordering or port drift')
    prove(stage,top,begin,pins)
    return dict(ordered=sha(origin),spec=sha(shell),removed_source=h+c,removed_shell=y,
                interface=sha(raw(pins)),defined=True,unconditional=True,
                evidence={s:sha((stage/(s+'.txt')).read_bytes()) for s in ('ordered','defined','miter')})


def audit(root,include=None):
    cases=read(root/'cases.json')
    info=read(ROOT/'sources.json')
    acquire(root,info,False)
    cfg=read(ROOT/'units.json')
    rows={name(i,r):r for i,r in enumerate(ROSTER)}
    dest=root/'ordered'
    dest.mkdir(exist_ok=True)
    if include:require(set(include)<={r['id'] for r in cases},'unknown input')
    results=[]
    for case in cases:
        key=case['id']
        if include and key not in include:continue
        home=root/'screen'/key
        record=dest/(key+'.json')
        stamp=sha(raw([case,cfg[key],sha(Path(__file__).read_bytes()),sha((ROOT/'qualification.py').read_bytes())]))
        if not record.exists():
            start=cpu()
            tic=time.monotonic()
            row=dict(id=key,stamp=stamp,valid=False)
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                try:
                    ev=examine(home,Path(tmp),rows[key],case,cfg[key],info[case['repository']])
                    row.update(valid=True,proof=ev)
                except ValueError as err:
                    row.update(reason=str(err))
            row.update(cpu=cpu()-start,wall=time.monotonic()-tic)
            save(record,row)
        r=read(record)
        require(r['stamp']==stamp and r['id']==key,'changed audit')
        results.append(r)
        print(key,r['valid'],r.get('reason','ordered proof'),round(r['cpu'],3),flush=True)
    if not include:save(root/'ordered.json',results)
    print('passed',sum(x['valid'] for x in results),'of',len(results))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--only',nargs='+')
    a=p.parse_args()
    audit(a.root.resolve(),a.only)
