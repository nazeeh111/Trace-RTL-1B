"""Constant-only endpoint exception for the pinned CPU challenge."""
import json,re
from flow import run

def constants(d,name,top):
    run(d,name+'ports',['yosys','-s',name+'ports.ys'],f"""read_liberty -lib -ignore_miss_func cells.lib
read_verilog {name}_mapped.v
hierarchy -check -top {top}
check -assert
write_json {name}_ports.json
""")
    pins=json.loads((d/f'{name}_ports.json').read_text())['modules'][top]['ports']
    result={}
    for port,s in pins.items():
        if s['direction']!='output':continue
        for i,bit in enumerate(s['bits']):
            if bit in ('0','1'):
                if s.get('upto') or s.get('offset'):raise ValueError('indexing')
                result[port+(f'[{i}]' if len(s['bits'])>1 else '')]=bit
    return result

def inspect(d,name,top,r):
    report=(d/(name+'sta.log')).read_text()
    mapped=(d/(name+'.log')).read_text()
    r['area']=float(re.findall(r"Chip area for module .*?: ([\d.]+)",mapped)[-1])
    r['slack_ns']=float(re.findall(r'worst slack(?: max)?\s+(-?[\d.]+)',report)[-1])
    warn=re.findall(r'Warning: There (?:is|are) (\d+) unconstrained endpoints?\.\n((?:  \S+\n)+)',report)
    if (len(warn)!=1 or report.lower().count('warning')!=1 or 'error' in report.lower()
        or 'Area for cell type' in mapped or 'slack (MET)' not in report or not 0<=r['slack_ns']<=2
        or not 0<r['area']<float('inf')):raise ValueError('timing or mapping')
    pins=constants(d,name,top)
    count,listed=warn[0]
    if len(pins)!=int(count) or set(listed.split())!=set(pins) or pins!=constants(d,'abc',top):
        raise ValueError('unresolved endpoint')
    r['constant_outputs']=pins
