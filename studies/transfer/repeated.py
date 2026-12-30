"""Route both independent netlists with native OpenROAD electrical repair.

The execution identity includes this sizing policy. Reuse requires the
same original subdesign, mapping, floorplan, signoff reference and repeat
index. A second execution cannot reuse the first execution's receipt.
"""
from pathlib import Path
from unittest.mock import patch
import tempfile
from contest import panel
from route_panel import require,read,h,write,hashed,route,clean,FILES


def routed_pair(out,execution,platform,side,dirs,name,tag,implementation,source,top,spec,*,run=route):
    seq=[];new_cpu=0.
    require(len(dirs)==2 and dirs[0]!=dirs[1],'independent replay folders')
    for j,src in enumerate(dirs):
        check=read(src/'audit.json')
        kind='original_impl' if name=='original' else 'result_impl'
        require(check['verified'] and check['source']==source and check['top']==top and check['spec']==spec
                and check[kind]['sha']==implementation and h(src/(name+'_mapped.v'))==implementation
                and h(src/'spec.v')==spec,'different routing input')
        key=hashed([execution,source,top,spec,implementation,name,side,tag,j,FILES])
        p=out/'implementations'/(key+'.json')
        if p.exists():
            memo=read(p)
            require(memo['key']==key and memo['digest']==hashed(memo['data']),'receipt mismatch')
            item=memo['data']
        else:
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                item=clean(run(src,Path(tmp)/'layout',platform,name,side=side,repair=True,targeted=False))
            new_cpu+=item['cpu']
            p.parent.mkdir(exist_ok=True)
            write(p,dict(key=key,digest=hashed(item),data=item))
        require(item['top']==top and item['source']==source and item['spec']==spec and item['input']==name
                and item['mapped']==implementation and item['side']==side and item['density']==.4 and
                item['targeted'] is False and item['repair'],'incorrect route request')
        seq.append(dict(key=key,record=item))
        print('route',top,name,tag[:10],j+1,item['verified'],item.get('area'),item.get('slack'),
              item.get('error',''),item['cpu'],flush=True)
    return seq,new_cpu

def layouts(a,plans):
    with patch.object(panel.layout,'routed_pair',routed_pair):
        return panel.route(a,plans)
