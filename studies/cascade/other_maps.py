"""Test the original synthetic circuit under all eight mapping recipes."""
from witness import (environment,FIELDS,config,load,sha,raw,json,cpu,time,tempfile,
                     verilog,require,write,Path,MAPS,argparse,implement)
from audit import (setup,check_syntax,frontend,aig,all_defined,check_protected)
from physical import route
from routes import side


def valid(rows):
    return all(r.get('verified') and r.get('cec') and r.get('meets') and not r.get('error')
        and r.get('violations')==r.get('electrical_violations')==0 and
        r.get('input')=='original' and r['area']>0 and 0<=r['slack']<=2. for r in rows
        ) and all(rows[0][k]==rows[1][k] for k in FIELDS)


def repeat(original,platform,style,expected):
    spec=verilog(original)
    tick=cpu()
    start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='original-') as temp:
        src=Path(temp)/'original'
        setup(src)
        for label in ['spec','original']:(src/(label+'.v')).write_bytes(spec)
        check_syntax(spec)
        ports=frontend(src,'spec','top')
        check_protected(src,'spec','top',ports)
        all_defined(src,'spec','top',ports)
        aig(src,'spec','top')
        mapped=implement(src,'original','top',style)
        require(mapped['cec'] and all(mapped[k]==expected[k] for k in
                     ('area','slack','met','constants')),'mapping disagreement')
        info=dict(verified=True,top='top',spec=sha(spec),source=sha(original.binary()),
                  mapping=style,original_impl=mapped)
        write(src/'audit.json',info)
        r=route(src,Path(temp)/'route',platform,name='original',side=side(original),
                repair=True,targeted='guarded')
        if r.get('error'):r['error']=r['error'].replace(temp,'<scratch>')[:140]
    return dict(cpu=cpu()-tick,wall=time.monotonic()-start,physical=r,mapping=mapped)


def check(a):
    w=json.loads(a.witness.read_bytes())
    row=load(a.book)['parts'][w['part']][w['index']]
    require(w['technology']==environment(a.platform) and row==w['parent'],'unexpected instance')
    g=config(row).g
    sig=sha(raw([w['technology'],row,sha(Path(__file__).read_bytes())]))
    a.out.mkdir(exist_ok=True,parents=True)
    summary={}
    for style in sorted(MAPS,key=lambda k:(w['original'][k]['area'],k)):
        pair=[]
        for i in range(2):
            path=a.out/(style+'-'+str(i)+'.json')
            if not path.exists():
                data=repeat(g,a.platform,style,w['original'][style])
                write(path,dict(protocol=sig,style=style,trial=i,record=data,digest=sha(raw(data))))
            row_=json.loads(path.read_bytes())
            q=row_['record']
            require(row_==dict(protocol=sig,style=style,trial=i,record=q,digest=sha(raw(q))),'receipt')
            r=q['physical']
            require(r['spec']==sha(verilog(g)) and r['source']==row['hash'] and r['side']==side(g)
                    and r['mapped']==q['mapping']['sha'],'comparison')
            pair.append(r)
            print(style,i,r.get('area'),r.get('slack'),r.get('error'),round(q['cpu'],2),flush=True)
        summary[style]=dict(valid=valid(pair),area=pair[0].get('area'),
                            slack=pair[0].get('slack'),input=w['original'][style]['area'])
    require(set(summary)==set(MAPS),'incomplete references')
    write(a.out/'summary.json',summary)
    print('all_verified',all(v['valid'] for v in summary.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','witness','platform','out'):p.add_argument(k,type=Path)
    check(p.parse_args())

