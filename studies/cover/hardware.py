"""Emit the same program two ways. Never conflate these area metrics.

1. Continuous assignment RTL can be independently synthesized with ABC.
2. A directly instantiated structural netlist exposes the actual cell choices.
"""
from actions import Path, re, json, check, cost, areas, UNIT, digest, LIB_HASH
from functools import lru_cache
import os

IDENT=r'[A-Za-z_][A-Za-z_0-9]*'


def interface(mod):
    ports=[]
    for name,entry in mod['ports'].items():
        check(re.fullmatch(IDENT,name) and entry['direction'] in ('input','output'),'bad port')
        ports.append((name,entry['direction'],len(entry['bits']),entry.get('signed',0),
                      entry.get('offset',0),entry.get('upto',0)))
    return ports


def layout(ports):
    decl=[]
    flat={'input':[],'output':[]}
    used=set()
    for name,direction,n,signed,low,up in ports:
        check(re.fullmatch(IDENT,name) and name not in used and direction in flat,'port')
        used.add(name)
        check(1<=n<=65536 and signed in (0,1) and up in (0,1),'range')
        a,b=low+n-1,low
        if up:a,b=b,a
        scalar=n==1 and not low and not up
        span='' if scalar else f'[{a}:{b}] '
        decl.append(f'{direction} wire '+('signed ' if signed else '')+span+name)
        for i in range(n):
            k=b-i if up else b+i
            flat[direction].append(name if scalar else f'{name}[{k}]')
    return decl,flat


@lru_cache(None)
def library():
    path=Path(os.environ['LIB'])
    check(digest(path)==LIB_HASH,'unregistered liberty')
    out={}
    for raw in path.read_text().split('  cell (')[1:]:
        gate=raw.split(')')[0]
        if not re.fullmatch(r'(?:BUF|INV|N?(?:AND|OR)[234]|X(?:N)?OR2|MUX2|[AO][AO]I[1-4]+)_X[0-9]+',gate):
            continue
        pins={'input':[],'output':[]}
        for chunk in raw.split('\tpin (')[1:]:
            pin=chunk.split(')')[0]
            direction=re.search(r'\bdirection\s*:\s*(input|output)\s*;',chunk)[1]
            pins[direction].append(pin)
        names=tuple(sorted(pins['input']))
        func=re.findall(r'\bfunction\s*:\s*"([^"]+)"',raw)
        check(len(pins['output'])==len(func)==1 and names and re.fullmatch(r'[A-Z0-9 !()&|^]+',func[0]),'cell')
        check(set(re.findall(IDENT,func[0]))==set(names),'function')
        out[gate]=names,pins['output'][0],func[0].replace('!','~')
    return out


def extract(mod,ports):
    check(interface(mod)==ports,'mapping changed interface')
    bits={d:[b for p in mod['ports'].values() if p['direction']==d for b in p['bits']]
          for d in ['input','output']}
    gates=[]
    for entry in mod['cells'].values():
        name=entry['type']
        names,y,_=library()[name]
        wires=entry['connections']
        check(set(wires)==set(names+(y,)) and all(len(w)==1 for w in wires.values()),'pin list')
        check(all(entry['port_directions'][k]=='input' for k in names) and
              entry['port_directions'][y]=='output','pin direction')
        gates.append([name,*[wires[k][0] for k in names+(y,)]])
    check(len(set(bits['input']))==len(bits['input']) and
          all(type(x)==int for x in bits['input']),'aliased inputs')
    return [bits['input'],bits['output'],gates]


def render(net,ports,top):
    check(re.fullmatch(IDENT,top),'invalid top')
    decl,flat=layout(ports)
    ins,outs,rows=net
    check(len(ins)==len(set(ins))==len(flat['input']) and len(outs)==len(flat['output']),'port size')
    header=f'module {top}(\n  '+',\n  '.join(decl)+'\n);'
    prefix='trace_cell_'
    while any(name.startswith(prefix) for name,*_ in ports) or top.startswith(prefix):prefix+='x'
    values={'0':"1'b0",'1':"1'b1",**dict(zip(ins,flat['input']))}
    wires=[header]
    behavioral=[]
    structural=[]
    total=0
    for i,(gate,*pins,dest) in enumerate(rows):
        names,output,expr=library()[gate]
        check(len(names)==len(pins) and type(dest)==int and dest not in values,'net definition')
        renames={p:values[v] for p,v in zip(names,pins)}
        name=prefix+str(i)
        wires.append('wire '+name+';')
        values[dest]=name
        equation=re.sub(IDENT,lambda m:renames[m[0]],expr)
        behavioral.append('assign '+name+' = '+equation+';')
        arg=[f'.{k}({v})' for k,v in renames.items()]+[f'.{output}({name})']
        structural.append(gate+' '+prefix+'u'+str(i)+' ('+', '.join(arg)+');')
        total+=cost(gate)
    assigns=[f'assign {y} = {values[x]};' for x,y in zip(outs,flat['output'])]
    def emit(body):
        data='\n'.join(wires+body+assigns+['endmodule','']).encode()
        check(len(data)<=1_000_000,'output size')
        return data
    return emit(behavioral),emit(structural),total


if __name__=='__main__':
    from actions import Network,examples,sys
    ports=[('a','input',5,1,2,1),('b','output',2,0,0,0)]
    assert layout(ports)[1]['input']==['a[6]','a[5]','a[4]','a[3]','a[2]']
    for (seed,_),_,_,net in list(examples(sys.argv[1],'train',stop=5)):
        s=Network(net)
        ports=[('in_data','input',len(s.input),0,0,0),('out_data','output',len(s.output),0,0,0)]
        score,_,r=s.walk(s.seed,True)
        a,b,k=render(r,ports,'top')
        check(k==score,'area')
        print(seed,len(a),len(b),k,len(library()))
