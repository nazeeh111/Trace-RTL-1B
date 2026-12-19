from evaluate import *
import hashlib
FILES={'make_tracks.tcl':'8f8fbff8d8e0dfd232307058f6766973742e36f8f27bd1c717ea001e142cba99',
       'setRC.tcl':'521df813bf4da9d7400df33e3f680c9a328cc720830dbfca1188083741503fa5',
       'rcx_patterns.rules':'2f65fafbe2c704b378563c53a680b93cef080c2799997019d43df7d1e5a563e9'}
def route(d,rtl,contract,inputs):
    top,n,masks=contract
    pre=measure(d,rtl,contract)
    for f,h in FILES.items():
        b=(inputs/f).read_bytes()
        if digest(b)!=h:raise ValueError('different platform')
        (d/f).write_bytes(b)
    s=(ROOT/'sta.tcl').read_text().replace('TOP',top)
    (d/'route.tcl').write_text(s.split('check_setup')[0]+(ROOT/'route.tcl').read_text())
    t=time.monotonic()
    with (d/'routing.log').open('w') as fp:
        subprocess.run(['openroad','-no_init','-threads','1','-exit','route.tcl'],cwd=d,stdout=fp,stderr=subprocess.STDOUT,timeout=240,check=True)
    log=(d/'routing.log').read_text()
    if re.findall(r'Number of violations = (\d+)',log)[-1]!='0' or (d/'drc.rpt').stat().st_size!=0:
        raise ValueError('DRT violations')
    post=s.replace('mapped.v','routed.v').replace('check_setup','read_spef routed.spef\ncheck_setup')
    sta=run(d,'post',['openroad','-no_init','-threads','1','-exit','post.tcl'],post)
    if 'Warning' in sta or 'WARNING' in sta or 'slack (MET)' not in sta:raise ValueError('invalid timing')
    slack=float(re.findall(r'worst slack(?: max)?\s+(-?[\d.]+)',sta)[-1])
    if not 0<=slack<=2:raise ValueError('nonfinite timing')
    ys=(ROOT/'map.ys').read_text().split('design -reset')[1].replace('TOP',top).replace('mapped.v','routed.v').replace('after.json','routed.json')
    run(d,'postcheck',['yosys','-s','post.ys'],ys)
    proof=prove(d/'routed.json',top,n,masks)
    return dict(pre=pre,slack_ns=slack,area=int(re.search(r'Design area (\d+) u',log)[1]),
                violations=0,post_forms=proof,seconds=time.monotonic()-t,
                extraction=re.findall('Extract [^\n]+',log)[-1])
def job_route(key):
    file,method=key
    text=file.read_text()
    contract=parse(text)
    d=root/file.stem
    with (d/(method+'.json')).open('w') as f:
        try:
            rtl=text if method in ('native','original') else generate(text,method)[0]
            if method=='native':rtl=(file.parent.parent/'native'/file.name).read_text()
            record=route(d/method,rtl,contract,inputs)
        except Exception as e:record=dict(error=str(e))
        json.dump(record,f,indent=2)
        print(file.stem,method,record.get('area'),record.get('slack_ns'),record.get('error'),flush=True)
if __name__=='__main__':
    src,inputs,root=map(Path,sys.argv[1:4])
    jobs=[]
    for stem in sys.argv[4:]:
        setup(root/stem)
        jobs.extend((src/(stem+'.sv'),m) for m in (['native','contain','restart2048','agent','full-11'] if stem.startswith('a2o_') else ['original','contain','full-11']))
    with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(job_route,jobs))
